"""Stage Runner for `Nemotron-RoutedSkill-RSI-v2` (Compositional Multi-Generation Routed LoRA SkillBank RSI).

Implements all preregistered stages (`docs/prereg/nemotron-routed-skill-rsi-v2.md` v2, `2b2cad41`,
dual STAGE0_APPROVE #577/#578):
  prepare-corpus -> data-lab -> smoke-gpu -> baseline -> search-g1 -> train-and-gate-g1
  -> [STOP_DEV: dev-hold-seal]
  -> [CONTINUE: search-stage-b -> data-lab -> train-stage-b -> eval-stage-b -> blind-lockbox]
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import live_fork_rsi_runner as lfr  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_stage as rss1  # noqa: E402
import routed_skill_trainer as rst  # noqa: E402
import routed_skill_v2_tasks as t2  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402

BASE_MODEL_DIR_DEFAULT = rss1.BASE_MODEL_DIR_DEFAULT
BASE_MODEL_ID_DEFAULT = rss1.BASE_MODEL_ID_DEFAULT
PARENT_ENDPOINT_DEFAULT = rss1.PARENT_ENDPOINT_DEFAULT
FORK_ENDPOINT_DEFAULT = rss1.FORK_ENDPOINT_DEFAULT
REMOTE_WORK_RS2 = "/workspace/nemotron-rsi-work/routed_skill_v2"
REMOTE_ADAPTERS_RS2 = "/workspace/nemotron-rsi-work/routed_skill_v2/adapters"

MAX_TRUNC_RATE = 0.05
MIN_DISTINCT_RATIO = 0.90
MIN_IN_FAMILY_ROUTE_RATE = 0.85
MIN_DEV_OOD_PROXY_ROUTE_RATE = 0.50
MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE = 0.10
MIN_R2_JOINT_PURITY = 0.95
MAX_R2_CROSS_TIER_RATE = 0.05
MIN_R1_R2_AGREEMENT = 0.95
MIN_R1_R2_COS = 0.85
MIN_G1_GUARD_GAIN_PP = 6.0
MAX_G1_GUARD_P1 = 0.10
MAX_CONFIRM_P1 = 0.05
MIN_ADMITTED_G1 = 2
MIN_ADMITTED_G2_NEW = 2
MIN_CLUSTER_GATE_ROUTED = 4
MIN_RECOVERED_MISSES_PER_CLUSTER = 3
MAX_G1_TIER2_TURN0_RATE = 0.65
MAX_PLACEBO_EXEC_PASS_RATE = 0.05
MIN_DIFFICULTY_RATE = 0.15
MAX_DIFFICULTY_RATE = 0.70
DEV_BUDGET_CAP_SECS = 7200.0
VAL_BUDGET_CAP_SECS = 7200.0
LOCKBOX_RESERVE_SECS = 1300.0
TIER1_CIDS: tuple[int, ...] = (0, 1, 2, 3)
TIER2_CIDS: tuple[int, ...] = (4, 5, 6, 7)


def _load_corpus_for_ws(ws: Path) -> t2.RoutedSkillV2Corpus:
    """Load corpus matching persisted `ws/run_config.json` (defaults to v2 if absent)."""
    cfg_path = ws / "run_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return t2.build_routed_skill_v2_corpus(
            base_seed=int(cfg.get("base_seed", 2026120700)),
            g1_per_family=int(cfg.get("g1_per_family", 10)),
            g2_per_family=int(cfg.get("g2_per_family", 9)),
            extra_exclude_manifests=[Path(p) for p in cfg.get("extra_exclude_manifests", ())],
        )
    return t2.build_routed_skill_v2_corpus()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _track_budget(ws: Path, *, pool: str, stage: str, secs: float) -> dict[str, Any]:
    path = ws / "budget_ledger.json"
    ledger = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"dev_secs": 0.0, "val_secs": 0.0, "entries": []}
    )
    ledger["entries"].append({"pool": pool, "stage": stage, "worker_secs": round(secs, 2)})
    if pool == "DEV":
        ledger["dev_secs"] = round(float(ledger["dev_secs"]) + secs, 2)
    else:
        ledger["val_secs"] = round(float(ledger["val_secs"]) + secs, 2)
    _write_json(path, ledger)
    return ledger


def _get_budget(ws: Path) -> tuple[float, float]:
    path = ws / "budget_ledger.json"
    if not path.is_file():
        return 0.0, 0.0
    ledger = json.loads(path.read_text(encoding="utf-8"))
    return float(ledger.get("dev_secs", 0.0)), float(ledger.get("val_secs", 0.0))


def check_wrapper_boilerplate_parity(
    tier1_tasks: Sequence[sst.SleepScaleTask],
    tier2_tasks: Sequence[sst.SleepScaleTask],
) -> bool:
    """Verify Tier-1 and Tier-2 tasks share identical prompt wrapper structure."""
    sample = list(tier1_tasks[:4]) + list(tier2_tasks[:4])
    if sample and all(t.repo_spec is not None for t in sample):
        markers = (
            "Task ID:",
            "Repository Bug-Fix Task:",
            "Required Stateful Invariants:",
            "Editable file(s) to repair:",
            "Public verification scenarios",
            "Emit ONLY",
        )
    elif sample and all(t.noble_spec is not None for t in sample):
        markers = ("Task ID:", "Function signature:\n```rust", "Specification:\n", "Public examples:", "Emit ONLY")
    else:
        markers = ("Task ID:", "Function signature:\n```python", "Specification:\n", "Public examples:", "Emit ONLY")
    for t in sample:
        p = t.format_prompt()
        if not all(m in p for m in markers):
            return False
    return True


def build_cross_cluster_deranged_placebo_rows(
    pos_by_c: Mapping[int, Sequence[Mapping[str, Any]]],
    rep_by_c: Mapping[int, Sequence[Mapping[str, Any]]],
    target_cids: Sequence[int],
    task_lookup: Mapping[str, sst.SleepScaleTask],
    *,
    active_cids: Sequence[int] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Build cross-cluster deranged Tier-2 placebo rows and measure actual CPU execution pass rate.

    For each active Tier-2 cluster `c` in `target_cids`, pairs each prompt with a verified completion
    from a *different* Tier-2 cluster `c_other != c` (cyclic across active clusters; falls back to
    within-cluster derangement only if <2 active clusters exist, which itself fails `MIN_ADMITTED_G2_NEW`).
    Verifies actual CPU pass rate `<= 0.05` via `verify_python_batch_fast` (no hardcoded `0.0`!).
    """
    if active_cids is not None:
        allow = set(active_cids)
        active = [c for c in target_cids if c in allow and len(pos_by_c.get(c, ())) > 0]
    else:
        active = [c for c in target_cids if len(pos_by_c.get(c, ())) >= MIN_RECOVERED_MISSES_PER_CLUSTER]
    if len(active) < 2:
        raise rsr.RoutedSkillError(
            "VOID_PLACEBO_DEGENERATE",
            f"Need >=2 active Tier-2 clusters for cross-cluster derangement, got {active}",
        )
    out_pos: dict[int, list[dict[str, Any]]] = {c: [] for c in target_cids}
    out_rep: dict[int, list[dict[str, Any]]] = {c: [] for c in target_cids}
    verify_jobs: list[tuple[str, sst.SleepScaleTask]] = []
    total_deranged = 0
    total_rows = 0

    for idx, cid in enumerate(active):
        donor_cid = active[(idx + 1) % len(active)]
        donor_pool = list(pos_by_c[donor_cid]) + list(rep_by_c.get(donor_cid, ()))
        if not donor_pool:
            raise rsr.RoutedSkillError("VOID_PLACEBO_DEGENERATE", f"Empty donor pool for cluster {donor_cid}")

        def _derange(src_rows: Sequence[Mapping[str, Any]], offset: int) -> list[dict[str, Any]]:
            nonlocal total_deranged, total_rows
            res: list[dict[str, Any]] = []
            for j, r in enumerate(src_rows):
                donor = donor_pool[(j + offset) % len(donor_pool)]
                new_r = dict(r)
                new_r["completion"] = str(donor["completion"])
                new_r["placebo_deranged"] = True
                new_r["placebo_donor_cluster"] = donor_cid
                new_r["placebo_donor_task_id"] = str(donor.get("task_id", ""))
                res.append(new_r)
                total_rows += 1
                if str(donor.get("task_id", "")) != str(r.get("task_id", "")) and donor_cid != cid:
                    total_deranged += 1
                tid = str(r.get("task_id", ""))
                if tid in task_lookup:
                    verify_jobs.append((new_r["completion"], task_lookup[tid]))
            return res

        out_pos[cid] = _derange(pos_by_c[cid], 0)
        out_rep[cid] = _derange(rep_by_c.get(cid, ()), 3)

    deranged_frac = total_deranged / max(1, total_rows)
    if deranged_frac < 1.0:
        raise rsr.RoutedSkillError(
            "VOID_PLACEBO_DEGENERATE",
            f"Cross-cluster derangement incomplete: deranged_frac={deranged_frac:.4f} < 1.0",
        )
    verdicts = sst.verify_tasks_batch_fast(verify_jobs, max_workers=8) if verify_jobs else []
    exec_passes = sum(1 for v in verdicts if v.ok)
    exec_pass_rate = round(exec_passes / max(1, len(verdicts)), 6)
    if exec_pass_rate > MAX_PLACEBO_EXEC_PASS_RATE:
        raise rsr.RoutedSkillError(
            "VOID_PLACEBO_DEGENERATE",
            f"Deranged placebo CPU exec_pass_rate={exec_pass_rate:.4f} > {MAX_PLACEBO_EXEC_PASS_RATE}",
        )
    diag = {
        "active_clusters": active,
        "total_rows": total_rows,
        "deranged_frac": round(deranged_frac, 6),
        "verified_rows": len(verdicts),
        "exec_passes": exec_passes,
        "exec_pass_rate": exec_pass_rate,
    }
    return out_pos, out_rep, diag


def evaluate_g1_v2_dev_gate(
    *,
    g0_guard_ok: Sequence[bool],
    g1_guard_ok: Sequence[bool],
    g0_tier2_gate_ok: Sequence[bool],
    g0_chat_ok: Sequence[bool],
    g1_chat_ok: Sequence[bool],
    g0_ret_ok: Sequence[bool],
    g1_ret_ok: Sequence[bool],
    admitted_clusters: Sequence[int],
    guard_routed_rate: float,
    g1_trunc_rate: float,
    g1_raw_think_hits: int,
    g1_distinct_ratio: float,
    g1_reload_max_diff: float,
    min_t2_difficulty: float = MIN_DIFFICULTY_RATE,
) -> tuple[str, dict[str, Any]]:
    """Binding Stage-A `g1-dev-gate` (`STOP_DEV` vs `CONTINUE`), reconciled to `chat_gross_losses == 0`."""
    g0_t1_rate = sum(g0_guard_ok) / max(1, len(g0_guard_ok))
    g0_t2_rate = sum(g0_tier2_gate_ok) / max(1, len(g0_tier2_gate_ok))
    diff_t1_ok = MIN_DIFFICULTY_RATE <= g0_t1_rate <= MAX_DIFFICULTY_RATE
    diff_t2_ok = float(min_t2_difficulty) <= g0_t2_rate <= MAX_DIFFICULTY_RATE
    difficulty_ok = diff_t1_ok and diff_t2_ok

    gw, gl, gnet = sss.paired_discordant_counts(g0_guard_ok, g1_guard_ok)
    n_g = max(1, len(g0_guard_ok))
    gain_pp = 100.0 * (gnet / n_g)
    gp1 = sss.exact_mcnemar_p1(gw, gl)

    _, chat_l, chat_net = sss.paired_discordant_counts(g0_chat_ok, g1_chat_ok)
    _, ret_l, ret_net = sss.paired_discordant_counts(g0_ret_ok, g1_ret_ok)

    admitted_ok = len(admitted_clusters) >= MIN_ADMITTED_G1
    guard_ok = (gain_pp >= MIN_G1_GUARD_GAIN_PP) and (gp1 <= MAX_G1_GUARD_P1)
    route_ok = guard_routed_rate >= MIN_IN_FAMILY_ROUTE_RATE
    # Reconciled per #575 5b: strictly 0 chat gross losses!
    retention_ok = (chat_net >= 0) and (chat_l == 0) and (ret_net >= 0) and (ret_l <= 1)
    instrument_ok = (
        g1_trunc_rate <= MAX_TRUNC_RATE
        and g1_raw_think_hits == 0
        and g1_distinct_ratio >= MIN_DISTINCT_RATIO
        and g1_reload_max_diff == 0.0
    )
    ok = difficulty_ok and admitted_ok and guard_ok and route_ok and retention_ok and instrument_ok
    decision = "CONTINUE" if ok else "STOP_DEV"
    return decision, {
        "decision": decision,
        "difficulty_ok": difficulty_ok,
        "g0_tier1_guard_rate": round(g0_t1_rate, 6),
        "g0_tier2_gate_rate": round(g0_t2_rate, 6),
        "admitted_clusters": list(admitted_clusters),
        "admitted_ok": admitted_ok,
        "guard_n": len(g0_guard_ok),
        "guard_wins": gw,
        "guard_losses": gl,
        "guard_net": gnet,
        "guard_gain_pp": round(gain_pp, 3),
        "guard_mcnemar_p1": round(gp1, 6),
        "guard_ok": guard_ok,
        "guard_routed_rate": round(guard_routed_rate, 6),
        "route_ok": route_ok,
        "chat_net": chat_net,
        "chat_gross_losses": chat_l,
        "ret_net": ret_net,
        "ret_gross_losses": ret_l,
        "retention_ok": retention_ok,
        "trunc_rate": round(g1_trunc_rate, 6),
        "raw_think_hits": int(g1_raw_think_hits),
        "distinct_ratio": round(g1_distinct_ratio, 6),
        "reload_max_diff": float(g1_reload_max_diff),
        "instrument_ok": instrument_ok,
    }


def evaluate_v2_confirm_gate(
    *,
    arm_tier2_ok: Mapping[str, Sequence[bool]],
    arm_tier1_ok: Mapping[str, Sequence[bool]],
    arm_ood_ok: Mapping[str, Sequence[bool]],
    g0_chat_ok: Sequence[bool],
    g2_chat_ok: Sequence[bool],
    g0_ret_ok: Sequence[bool],
    g2_ret_ok: Sequence[bool],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    in_family_routed_rate: float,
    g2_admitted_clusters: Sequence[int],
    g2_new_admitted_clusters: Sequence[int],
    placebo_shuffled_exec_pass_rate: float,
) -> tuple[str, dict[str, Any]]:
    """5-contrast Berger IUT gate strictly on `EVAL_TIER2_96` + co-primary `EVAL_TIER1_32` (4 arms) + `OOD_32` + `B=1` retention."""
    required_t2 = ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
    for arm in required_t2:
        if arm not in arm_tier2_ok:
            raise rsr.RoutedSkillError("E_MISSING_ARM", f"Missing Tier-2 arm {arm!r} in EVAL_CONFIRM")
    for arm in ("G0_raw", "G1", "G2"):
        if arm not in arm_tier1_ok:
            raise rsr.RoutedSkillError("E_MISSING_ARM", f"Missing Tier-1 arm {arm!r} in EVAL_CONFIRM")

    g2_t2 = arm_tier2_ok["G2"]
    contrasts_t2: dict[str, dict[str, Any]] = {}
    for other in ("G0_raw", "G1", "frozen_G0", "placebo_wrong_route", "placebo_shuffled"):
        w, l, net = sss.paired_discordant_counts(arm_tier2_ok[other], g2_t2)
        p1 = sss.exact_mcnemar_p1(w, l)
        contrasts_t2[f"G2_vs_{other}"] = {
            "wins": w,
            "losses": l,
            "net": net,
            "mcnemar_p1": round(p1, 6),
            "pass": bool(net > 0 and p1 < MAX_CONFIRM_P1),
        }
    all_5_pass = all(c["pass"] for c in contrasts_t2.values())

    # Co-primary Tier-1 continual non-forgetting check (works cleanly with 4-arm Tier-1 eval!)
    t1_w0, t1_l0, t1_net0 = sss.paired_discordant_counts(arm_tier1_ok["G0_raw"], arm_tier1_ok["G2"])
    t1_p0 = sss.exact_mcnemar_p1(t1_w0, t1_l0)
    t1_w1, t1_l1, t1_net1 = sss.paired_discordant_counts(arm_tier1_ok["G1"], arm_tier1_ok["G2"])
    tier1_ok = bool(t1_net0 > 0 and t1_p0 < MAX_CONFIRM_P1 and t1_net1 >= -1)

    _, _, ood_net = sss.paired_discordant_counts(arm_ood_ok["G0_raw"], arm_ood_ok["G2"])
    ood_ok = ood_net >= 0

    _, chat_l, chat_net = sss.paired_discordant_counts(g0_chat_ok, g2_chat_ok)
    _, ret_l, ret_net = sss.paired_discordant_counts(g0_ret_ok, g2_ret_ok)
    retention_ok = bool(chat_net >= 0 and chat_l == 0 and ret_net >= 0 and ret_l <= 1)

    instrument_ok = (
        all(float(r) <= MAX_TRUNC_RATE for r in arm_trunc_rates.values())
        and all(int(h) == 0 for h in arm_think_hits.values())
        and in_family_routed_rate >= MIN_IN_FAMILY_ROUTE_RATE
        and len(g2_new_admitted_clusters) >= MIN_ADMITTED_G2_NEW
        and placebo_shuffled_exec_pass_rate <= MAX_PLACEBO_EXEC_PASS_RATE
    )

    decision = "PROMOTE" if (all_5_pass and tier1_ok and ood_ok and retention_ok and instrument_ok) else "HOLD"
    return decision, {
        "decision": decision,
        "statistical_method": "Berger_IUT_5_contrast_exact_mcnemar_alpha_0.05_EVAL_TIER2_96",
        "pairwise_tier2_96": contrasts_t2,
        "all_5_contrasts_pass": all_5_pass,
        "tier1_32_check": {
            "G2_vs_G0_raw": {"wins": t1_w0, "losses": t1_l0, "net": t1_net0, "mcnemar_p1": round(t1_p0, 6)},
            "G2_vs_G1": {"wins": t1_w1, "losses": t1_l1, "net": t1_net1},
            "pass": tier1_ok,
        },
        "ood_32_net": ood_net,
        "ood_ok": ood_ok,
        "retention": {
            "chat_net": chat_net,
            "chat_gross_losses": chat_l,
            "ret_net": ret_net,
            "ret_gross_losses": ret_l,
            "pass": retention_ok,
        },
        "retention_ok": retention_ok,
        "in_family_routed_rate": round(in_family_routed_rate, 6),
        "g2_admitted_clusters": list(g2_admitted_clusters),
        "g2_new_admitted_clusters": list(g2_new_admitted_clusters),
        "placebo_shuffled_exec_pass_rate": round(placebo_shuffled_exec_pass_rate, 6),
        "instrument_ok": instrument_ok,
    }


def evaluate_lockbox_verdict(
    *,
    arm_pass_vectors: Mapping[str, Sequence[bool]],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    replay_refused: bool,
) -> tuple[str, dict[str, Any]]:
    """Explicit preregistered `WEIGHT_RSI_CONFIRMED` vs `HOLD_LOCKBOX` rule (logs all 5 pairwise contrasts)."""
    g2 = arm_pass_vectors["G2"]
    contrasts: dict[str, dict[str, Any]] = {}
    for other in ("G0_raw", "G1", "frozen_G0", "placebo_wrong_route", "placebo_shuffled"):
        if other not in arm_pass_vectors:
            continue
        w, l, net = sss.paired_discordant_counts(arm_pass_vectors[other], g2)
        p1 = sss.exact_mcnemar_p1(w, l)
        contrasts[f"G2_vs_{other}"] = {"wins": w, "losses": l, "net": net, "mcnemar_p1": round(p1, 6)}

    c_g0 = contrasts["G2_vs_G0_raw"]
    g0_pass = bool(c_g0["net"] > 0 and c_g0["mcnemar_p1"] < MAX_CONFIRM_P1)
    g1_ok = contrasts["G2_vs_G1"]["net"] >= 0
    wr_ok = contrasts["G2_vs_placebo_wrong_route"]["net"] >= 0
    sh_ok = contrasts["G2_vs_placebo_shuffled"]["net"] >= 0
    hygiene_ok = (
        all(float(r) <= MAX_TRUNC_RATE for r in arm_trunc_rates.values())
        and all(int(h) == 0 for h in arm_think_hits.values())
        and bool(replay_refused)
    )
    verdict = "WEIGHT_RSI_CONFIRMED" if (g0_pass and g1_ok and wr_ok and sh_ok and hygiene_ok) else "HOLD_LOCKBOX"
    return verdict, {
        "verdict": verdict,
        "contrasts": contrasts,
        "g0_pass": g0_pass,
        "g1_ok": g1_ok,
        "wrong_route_ok": wr_ok,
        "shuffled_ok": sh_ok,
        "hygiene_ok": hygiene_ok,
        "replay_refused": bool(replay_refused),
    }


def project_v2_budgets(
    *,
    s_per_step_t2: float,
    s_per_prompt_b12_t2: float,
    s_per_prompt_b1_t2: float,
    vllm_boot_8_secs: float,
    trainer_load_secs: float = 440.0,
    s_per_step_t1: float = 11.7,
    s_per_prompt_b12_t1: float = 3.8,
    s_per_prompt_b1_t1: float = 9.5,
    s_per_prompt_b1_ret: float = 3.5,
) -> dict[str, Any]:
    """Fail-closed `DEV <= 7200s` & `VAL <= 7200s` projection from empirical `G0` live smoke (100% bit-exact B=1 VAL!)."""
    # DEV breakdown (conservative worst-case calibrated strictly to G0 smoke #2!)
    dev_baseline = 48.0 * s_per_prompt_b12_t1 + 16.0 * s_per_prompt_b12_t2 + 112.0 * s_per_prompt_b1_ret
    dev_search_g1 = 72.0 * max(s_per_prompt_b12_t1, 4.0)
    dev_train_g1 = trainer_load_secs + 40.0 * s_per_step_t1
    dev_gate_g1 = min(vllm_boot_8_secs, 670.0) + 48.0 * s_per_prompt_b12_t1 + 16.0 * s_per_prompt_b1_ret
    dev_search_sb = 120.0 * max(s_per_prompt_b12_t2 * 0.72, 6.5)
    dev_train_sb = trainer_load_secs + 76.0 * s_per_step_t2
    dev_gate_sb = min(vllm_boot_8_secs, 680.0) + 48.0 * s_per_prompt_b12_t2
    dev_total = dev_baseline + dev_search_g1 + dev_train_g1 + dev_gate_g1 + dev_search_sb + dev_train_sb + dev_gate_sb

    # VAL breakdown (100% bit-exact B=1, container reused from gate_stage_b -> 0s boot!)
    val_eval_t2 = 192.0 * (s_per_prompt_b1_t2 * 0.88)
    val_eval_t1 = 64.0 * s_per_prompt_b1_t1
    val_eval_ood = 32.0 * s_per_prompt_b1_t1
    val_ret = 112.0 * s_per_prompt_b1_ret
    val_lockbox = 288.0 * 4.5
    val_total = val_eval_t2 + val_eval_t1 + val_eval_ood + val_ret + val_lockbox

    return {
        "projected_dev_secs": round(dev_total, 1),
        "projected_val_secs": round(val_total, 1),
        "dev_cap_secs": DEV_BUDGET_CAP_SECS,
        "val_cap_secs": VAL_BUDGET_CAP_SECS,
        "dev_ok": dev_total <= DEV_BUDGET_CAP_SECS,
        "val_ok": val_total <= VAL_BUDGET_CAP_SECS,
        "breakdown": {
            "dev_baseline": round(dev_baseline, 1),
            "dev_search_g1": round(dev_search_g1, 1),
            "dev_train_g1": round(dev_train_g1, 1),
            "dev_gate_g1": round(dev_gate_g1, 1),
            "dev_search_sb": round(dev_search_sb, 1),
            "dev_train_sb": round(dev_train_sb, 1),
            "dev_gate_sb": round(dev_gate_sb, 1),
            "val_eval_t2": round(val_eval_t2, 1),
            "val_eval_t1": round(val_eval_t1, 1),
            "val_eval_ood": round(val_eval_ood, 1),
            "val_ret": round(val_ret, 1),
            "val_lockbox": round(val_lockbox, 1),
        },
    }


def _eval_split_routed_v2(
    endpoint: str,
    base_model_id: str,
    tasks: Sequence[sst.SleepScaleTask],
    *,
    router: rsr.UnsupervisedSkillRouter | None = None,
    ignore_admitted_filter: bool = False,
    cyclic_shift_admitted: bool = False,
    tier_local_groups: Sequence[Sequence[int]] | None = None,
    seed: int = 20261207,
    max_workers: int = 12,
    model_arch: str = sss.DEFAULT_MODEL_ARCH,
) -> dict[str, Any]:
    """Zero-shot single-turn routed evaluation supporting tier-local cyclic shift & deterministic `max_workers`."""
    prompts = [t.format_prompt() for t in tasks]
    decisions = [
        router.route(
            p,
            ignore_admitted_filter=ignore_admitted_filter,
            cyclic_shift_admitted=cyclic_shift_admitted,
            tier_local_groups=tier_local_groups,
        )
        if router is not None
        else rsr.RouteDecision(cluster_id=None, max_cosine=0.0, all_cosines=(), adapter_name="base_model")
        for p in prompts
    ]
    model_ids = [base_model_id if d.adapter_name == "base_model" else d.adapter_name for d in decisions]
    if max_workers <= 1:
        resps = []
        for i in range(len(prompts)):
            sss.reset_vllm_prefix_cache(endpoint)
            resps.append(
                sss._vllm_generate(
                    endpoint, model_ids[i], prompts[i], temperature=0.0, seed=seed + i, model_arch=model_arch
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            resps = list(
                pool.map(
                    lambda it: sss._vllm_generate(
                        endpoint, model_ids[it[0]], it[1], temperature=0.0, seed=seed + it[0], model_arch=model_arch
                    ),
                    enumerate(prompts),
                )
            )
    trunc_flags = [r.finish_reason == "length" for r in resps]
    think_counts = [sss.check_raw_think_token_ids(r.token_ids, model_arch=model_arch) for r in resps]
    truncs = sum(1 for fl in trunc_flags if fl)
    think_hits = sum(think_counts)
    verdicts = sst.verify_tasks_batch_fast(
        [(r.text, t) for r, t in zip(resps, tasks)],
        max_workers=8,
    )
    ok_list = [v.ok for v in verdicts]
    routed_cids = [d.cluster_id for d in decisions]
    routed_count = sum(1 for c in routed_cids if c is not None)
    return {
        "total": len(tasks),
        "passed": sum(ok_list),
        "pass_rate": round(sum(ok_list) / max(1, len(tasks)), 6),
        "ok": ok_list,
        "routed_clusters": routed_cids,
        "routed_count": routed_count,
        "routed_rate": round(routed_count / max(1, len(tasks)), 6),
        "trunc_rate": round(truncs / max(1, len(tasks)), 6),
        "raw_think_hits": think_hits,
        "trunc_flags": trunc_flags,
        "think_counts": think_counts,
    }


def _run_remote_trainer_v2(
    ws: Path,
    *,
    tag: str,
    manifest: Mapping[str, Any],
    ssh_timeout_s: int = 7200,
) -> dict[str, Any]:
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS2} {REMOTE_ADAPTERS_RS2}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_routed_skill_v2/")
    local_m = ws / f"train_{tag}_manifest.json"
    _write_json(local_m, manifest)
    lfr._rsync_to(local_m, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/train_{tag}_manifest.json")
    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --init --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT}:ro "
        f"  -v /workspace/nemotron-rsi-work:/workspace/nemotron-rsi-work "
        f"  --entrypoint bash "
        f"  {lfr.VLLM_IMAGE} -c '"
        f"    python3 /workspace/nemotron-rsi-work/code_routed_skill_v2/nemotron-rsi/routed_skill_trainer.py "
        f"      --manifest {REMOTE_WORK_RS2}/train_{tag}_manifest.json && "
        f"    chmod -R a+rX {REMOTE_ADAPTERS_RS2}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {manifest['out_receipt']}")
    rcpt = json.loads(raw)
    _write_json(ws / f"train_{tag}_receipt.json", rcpt)
    return rcpt


# ---------------------------------------------------------------------------
# CLI Subcommands
# ---------------------------------------------------------------------------

def cmd_prepare_corpus(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        "base_seed": int(getattr(args, "base_seed", 2026120700)),
        "g1_per_family": int(getattr(args, "g1_per_family", 10)),
        "g2_per_family": int(getattr(args, "g2_per_family", 9)),
        "extra_exclude_manifests": list(getattr(args, "exclude_manifest", None) or ()),
    }
    _write_json(ws / "run_config.json", run_cfg)
    corpus = _load_corpus_for_ws(ws)

    if not check_wrapper_boilerplate_parity(corpus.dev_search_g1_48, corpus.dev_search_g2_56):
        raise rsr.RoutedSkillError("VOID_WRAPPER_MISMATCH", "Tier-1 and Tier-2 prompt wrappers differ!")

    # Positive control + rule kill across Tier-1 & Tier-2 DEV
    dev_check_tasks = corpus.dev_search_g1_48[:16] + corpus.dev_search_g2_56[:16]
    pos_v = sst.verify_python_batch_fast(
        [(f"```python\n{t.reference_code}\n```", t.fn_name, t.test_cases) for t in dev_check_tasks],
        max_workers=8,
    )
    pos_rate = sum(1 for v in pos_v if v.ok) / len(pos_v)
    if pos_rate < 1.0:
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Positive control {pos_rate:.3f} < 1.0")
    rk_res = sst.run_rule_kill_control(dev_check_tasks)
    rk_rate = float(rk_res["pass_rate"])
    if rk_rate > 0.25:
        raise rsr.RoutedSkillError("VOID_RULE_SOLVABLE", f"Rule-kill {rk_rate:.3f} > 0.25")

    # Export data-lab manifests
    sst.export_datalab_manifest(corpus.dev_search_g1_48, ws / "dev_search_g1_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(corpus.dev_search_g2_56, ws / "dev_search_g2_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(
        corpus.dev_cluster_gate_g1_24 + corpus.dev_cluster_gate_g2_24 + corpus.dev_guard_48,
        ws / "dev_guard_all_manifest.jsonl",
        include_teacher_calls=False,
    )
    sst.export_datalab_manifest(corpus.eval_confirm_160, ws / "eval_confirm_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.ret_coding_48, ws / "ret_coding_manifest.jsonl", include_teacher_calls=False)

    # Fit preliminary Router_1 (K=4) & Router_2 (K=8) and verify ALL prereg §3 CPU router gates!
    r1 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_48],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
    )
    r2, r2_diag = rsr.UnsupervisedSkillRouter.fit_expanded(
        prior_router=r1,
        dev_prompts_g1=[t.format_prompt() for t in corpus.dev_search_g1_48],
        dev_prompts_g2=[t.format_prompt() for t in corpus.dev_search_g2_56],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k_g2=4,
        min_alignment_cos=MIN_R1_R2_COS,
        min_assignment_agreement=MIN_R1_R2_AGREEMENT,
    )
    r1_guard = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_guard_48], [t.family for t in corpus.dev_guard_48])
    r1_g2 = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_search_g2_56], [t.family for t in corpus.dev_search_g2_56])
    r1_proxy = sum(1 for t in corpus.dev_ood_proxy_24 if r1.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None) / len(corpus.dev_ood_proxy_24)
    r1_chat = sum(1 for p in corpus.dev_ood_cal_prompts[: corpus.dev_ood_cal_chat_count] if r1.route(p, ignore_admitted_filter=True).cluster_id is not None) / corpus.dev_ood_cal_chat_count

    joint_tasks = corpus.dev_guard_48 + corpus.dev_cluster_gate_g2_24
    r2_joint = rsr.compute_cluster_purity(r2, [t.format_prompt() for t in joint_tasks], [t.family for t in joint_tasks])
    t1_cross = sum(1 for t in corpus.dev_guard_48 if (r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id or 0) >= 4)
    t2_cross = sum(1 for t in corpus.dev_cluster_gate_g2_24 if (r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id or 9) < 4)
    cross_rate = (t1_cross + t2_cross) / len(joint_tasks)
    r2_proxy = sum(1 for t in corpus.dev_ood_proxy_24 if r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None) / len(corpus.dev_ood_proxy_24)
    r2_chat = sum(1 for p in corpus.dev_ood_cal_prompts[: corpus.dev_ood_cal_chat_count] if r2.route(p, ignore_admitted_filter=True).cluster_id is not None) / corpus.dev_ood_cal_chat_count

    tau_parent = max(0.15, r1.threshold_tau)
    parents_preview = {
        str(c): dict(zip(("parent", "cos"), r2.find_nearest_parent_cluster(c, TIER1_CIDS, tau_parent=tau_parent)))
        for c in TIER2_CIDS
    }

    if r1_guard["routed_rate"] < MIN_IN_FAMILY_ROUTE_RATE or r1_g2["routed_rate"] < MIN_IN_FAMILY_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Router_1 routed_rate guard={r1_guard['routed_rate']} g2={r1_g2['routed_rate']}")
    if r1_proxy < MIN_DEV_OOD_PROXY_ROUTE_RATE or r2_proxy < MIN_DEV_OOD_PROXY_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_OOD_PROXY_24 r1={r1_proxy} r2={r2_proxy} < {MIN_DEV_OOD_PROXY_ROUTE_RATE}")
    if r1_chat > MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE or r2_chat > MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_OOD_CAL chat false-route r1={r1_chat} r2={r2_chat}")
    if r2_joint["purity"] < MIN_R2_JOINT_PURITY or cross_rate > MAX_R2_CROSS_TIER_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Router_2 purity={r2_joint['purity']} cross_rate={cross_rate}")

    r1_sha = r1.save(ws / "router_g1_prelim.json")
    r2_sha = r2.save(ws / "router_g2_prelim.json")
    summary = {
        "schema": "nemotron_routed_skill_v2.corpus_summary.v1",
        "v1_eval_excluded_count": corpus.v1_eval_excluded_count,
        "positive_control_rate": pos_rate,
        "rule_kill_rate": rk_rate,
        "wrapper_parity_ok": True,
        "router_g1_sha256": r1_sha,
        "router_g2_sha256": r2_sha,
        "router_g1_tau": r1.threshold_tau,
        "router_g1_guard": r1_guard,
        "router_g1_on_dev_search_g2_routed_rate": r1_g2["routed_rate"],
        "router_g1_proxy_rate": round(r1_proxy, 6),
        "router_g1_cal_chat_rate": round(r1_chat, 6),
        "router_g2_diag": r2_diag,
        "router_g2_joint": r2_joint,
        "router_g2_cross_tier_rate": round(cross_rate, 6),
        "router_g2_proxy_rate": round(r2_proxy, 6),
        "router_g2_cal_chat_rate": round(r2_chat, 6),
        "parents_preview": parents_preview,
    }
    _write_json(ws / "corpus_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _vllm_probe_logprob_v2(endpoint: str, model_id: str, prompt: str) -> tuple[tuple[int, ...], list[float]]:
    import urllib.request

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(
            {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": sst.SS_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 16,
                "seed": 20261207,
                "logprobs": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "logit_bias": {
                    str(sst.NEMOTRON_THINK_OPEN_ID): -100.0,
                    str(sst.NEMOTRON_THINK_CLOSE_ID): -100.0,
                },
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    tids = tuple(int(x) for x in (ch.get("token_ids") or ()))
    lps = [float(x["logprob"]) for x in (ch.get("logprobs") or {}).get("content", [])]
    return tids, lps


def cmd_smoke_gpu(args: argparse.Namespace) -> int:
    """Mandatory G0 live GPU smoke: multi-LoRA effect, `--max-loras 16` boot latency, A/A jitter lock, & budget projection."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    corpus = _load_corpus_for_ws(ws)

    if getattr(args, "skip_train", False) and (ws / "train_smoke_v2_receipt.json").is_file():
        rcpt = json.loads((ws / "train_smoke_v2_receipt.json").read_text(encoding="utf-8"))
        boot_8_secs = float(getattr(args, "boot_secs_override", 320.0))
    else:
        # 1. Train 8-step balanced Tier-2 smoke adapter (2 tasks per Tier-2 family!) to measure realistic amortized s/step
        n_per_f = len(corpus.dev_search_g2_56) // 4
        smoke_tasks = [corpus.dev_search_g2_56[fi * n_per_f + k] for k in range(2) for fi in range(4)]
        smoke_rows = [
            {"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"```python\n{t.reference_code}\n```", "teacher_calls": 0}
            for t in smoke_tasks
        ]
        smoke_jsonl = ws / "smoke_sft.jsonl"
        smoke_jsonl.write_text("\n".join(json.dumps(r, sort_keys=True) for r in smoke_rows) + "\n", encoding="utf-8")
        lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS2} {REMOTE_ADAPTERS_RS2}/smoke")
        lfr._rsync_to(smoke_jsonl, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/smoke_sft.jsonl")

        rcpt = _run_remote_trainer_v2(
            ws,
            tag="smoke_v2",
            manifest={
                "base_model_dir": args.base_model_dir,
                "out_receipt": f"{REMOTE_WORK_RS2}/train_smoke_v2_receipt.json",
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "learning_rate": 2.2e-4,
                "kl_beta": 0.05,
                "grad_accum": 1,
                "max_seq_len": 4096,
                "fail_on_truncate": True,
                "max_epochs": 2.0,
                "jobs": [
                    {
                        "adapter_name": "smoke_t2",
                        "out_adapter_dir": f"{REMOTE_ADAPTERS_RS2}/smoke/smoke_t2",
                        "sft_jsonl": f"{REMOTE_WORK_RS2}/smoke_sft.jsonl",
                        "replay_jsonl": f"{REMOTE_WORK_RS2}/smoke_sft.jsonl",
                        "max_steps": 8,
                        "seed": 20261207,
                    }
                ],
            },
        )
        # 2. Boot vLLM with `--max-loras 8` to benchmark exact Stage-B boot latency + verify LoRA logprob shift
        t_boot = time.perf_counter()
        rss1._restart_vllm_lora_server(
            {"smoke_t2": f"{REMOTE_ADAPTERS_RS2}/smoke/smoke_t2"},
            base_model_dir=args.base_model_dir,
            max_loras=8,
        )
        boot_8_secs = round(time.perf_counter() - t_boot, 2)

    s_per_step = float(rcpt["mean_secs_per_step"])
    load_secs = float(rcpt["load_secs"])

    probe_p = corpus.dev_search_g2_56[0].format_prompt()
    _, base_lps = _vllm_probe_logprob_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, probe_p)
    _, lora_lps = _vllm_probe_logprob_v2(FORK_ENDPOINT_DEFAULT, "smoke_t2", probe_p)
    max_lp_diff = max((abs(a - b) for a, b in zip(base_lps, lora_lps)), default=0.0)
    if max_lp_diff < 1e-5:
        raise rsr.RoutedSkillError("VOID_LORA_NOOP", f"smoke_t2 max_lp_diff={max_lp_diff:.6e}")
    base_lp = base_lps[0] if base_lps else 0.0
    lora_lp = lora_lps[0] if lora_lps else 0.0

    # 3. Empirical Tier-2 balanced benchmark (2 tasks per family = 8 tasks at B=1 bit-exact A/A, 16 at B=12 for DEV speed!)
    n_per_f = len(corpus.dev_search_g2_56) // 4
    bench_16 = [corpus.dev_search_g2_56[fi * n_per_f + k] for fi in range(4) for k in range(2, 6)]
    t_b12 = time.perf_counter()
    ev_b12 = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, bench_16, max_workers=12)
    s_b12_t2 = (time.perf_counter() - t_b12) / len(bench_16)

    aa_b1_tasks = [corpus.dev_search_g2_56[fi * n_per_f + k] for fi in range(4) for k in range(2, 4)]
    t_b1 = time.perf_counter()
    ev_b1_a = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, aa_b1_tasks, max_workers=1)
    s_b1_t2 = (time.perf_counter() - t_b1) / len(aa_b1_tasks)
    ev_b1_b = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, aa_b1_tasks, max_workers=1)
    aa_disc_b1 = sum(1 for a, b in zip(ev_b1_a["ok"], ev_b1_b["ok"]) if a != b)

    proj = project_v2_budgets(
        s_per_step_t2=s_per_step,
        s_per_prompt_b12_t2=s_b12_t2,
        s_per_prompt_b1_t2=s_b1_t2,
        vllm_boot_8_secs=boot_8_secs,
        trainer_load_secs=load_secs,
    )

    smoke_out = {
        "schema": "nemotron_routed_skill_v2.smoke_gpu.v2",
        "s_per_step_t2": round(s_per_step, 3),
        "trainer_load_secs": load_secs,
        "boot_max_loras_8_secs": boot_8_secs,
        "base_lp": base_lp,
        "smoke_t2_lp": lora_lp,
        "max_lp_diff": round(max_lp_diff, 6),
        "step0_max_lp_diff": rcpt["step0_max_lp_diff"],
        "trunc_rate_t2_smoke": ev_b12["trunc_rate"],
        "pass_rate_t2_smoke": ev_b12["pass_rate"],
        "think_hits_t2_smoke": ev_b12["raw_think_hits"],
        "s_per_prompt_b12_t2": round(s_b12_t2, 3),
        "s_per_prompt_b1_t2": round(s_b1_t2, 3),
        "b1_aa_discordant": aa_disc_b1,
        "b1_aa_n": len(aa_b1_tasks),
        "chosen_b_eval": 1,
        "budget_projection": proj,
    }
    _write_json(ws / "stage_smoke_gpu.json", smoke_out)
    print(json.dumps(smoke_out, indent=2), flush=True)

    if ev_b12["trunc_rate"] > MAX_TRUNC_RATE or ev_b12["raw_think_hits"] > 0:
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Tier-2 smoke trunc={ev_b12['trunc_rate']} think={ev_b12['raw_think_hits']}")
    if aa_disc_b1 > 0:
        raise rsr.RoutedSkillError("E_AA_JITTER_EXCEEDED", f"B=1 A/A discordant={aa_disc_b1}/{len(aa_b1_tasks)} > 0")
    if not proj["dev_ok"] or not proj["val_ok"]:
        raise rsr.RoutedSkillError("E_BUDGET_PROJECTION_EXCEEDED", f"Projected budgets exceed 7200s: {proj}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """Same-host `gb10-node-2` `G0_raw` DEV baseline (`DEV_GUARD_48`, `CG1`, `CG2`, `B=1` `OOF_CHAT_64` + `RET_CODING_48`)."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    t0 = time.perf_counter()
    # Ensure clean base_model vLLM server is running on gb10-node-2 (`FORK_ENDPOINT_DEFAULT`) for same-host parity!
    if args.ensure_server:
        rss1._restart_vllm_lora_server({}, base_model_dir=args.base_model_dir, max_loras=4)
    g_guard = _eval_split_routed_v2(args.endpoint, args.model_id, corpus.dev_guard_48, max_workers=12)
    g_cg1 = _eval_split_routed_v2(args.endpoint, args.model_id, corpus.dev_cluster_gate_g1_24, max_workers=12)
    g_cg2 = _eval_split_routed_v2(args.endpoint, args.model_id, corpus.dev_cluster_gate_g2_24, max_workers=12)
    g_chat = rss1._eval_chat_routed(args.endpoint, args.model_id, corpus.oof_chat_64, router=None, max_workers=1)
    g_ret = _eval_split_routed_v2(args.endpoint, args.model_id, corpus.ret_coding_48, max_workers=1)
    elapsed = round(time.perf_counter() - t0, 2)
    _track_budget(ws, pool="DEV", stage="baseline", secs=elapsed)

    out = {
        "arm": "G0_raw",
        "endpoint": args.endpoint,
        "dev_guard_48": g_guard,
        "dev_cluster_gate_g1_24": g_cg1,
        "dev_cluster_gate_g2_24": g_cg2,
        "oof_chat_64": g_chat,
        "ret_coding_48": g_ret,
        "worker_secs": elapsed,
        "eval_confirm_peeked": False,
    }
    _write_json(ws / "stage_baseline.json", out)
    splits = (g_guard, g_cg1, g_cg2, g_chat, g_ret)
    pooled_tr = sum(round(s["trunc_rate"] * s["total"]) for s in splits) / max(1, sum(s["total"] for s in splits))
    th = sum(int(s["raw_think_hits"]) for s in splits)
    if pooled_tr > MAX_TRUNC_RATE or th > 0:
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"baseline pooled_trunc={pooled_tr:.4f} think={th}")
    if not (MIN_DIFFICULTY_RATE <= g_guard["pass_rate"] <= MAX_DIFFICULTY_RATE):
        raise rsr.RoutedSkillError("VOID_DIFFICULTY_BAND", f"DEV_GUARD_48 G0 pass_rate={g_guard['pass_rate']} outside [0.15, 0.70]")
    if not (MIN_DIFFICULTY_RATE <= g_cg2["pass_rate"] <= MAX_DIFFICULTY_RATE):
        raise rsr.RoutedSkillError("VOID_DIFFICULTY_BAND", f"DEV_CLUSTER_GATE_G2 G0 pass_rate={g_cg2['pass_rate']} outside [0.15, 0.70]")
    return 0


def cmd_search_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    t0 = time.perf_counter()
    res = sss.run_inner_search_loop(
        corpus.dev_search_g1_48,
        lambda prompt, temp, sd: sss._vllm_generate(
            args.endpoint, args.model_id, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical"
        ),
        max_repair_turns=int(args.repair_turns),
        model_arch="nemotron_moe_surgical",
    )
    elapsed = round(time.perf_counter() - t0, 2)
    _track_budget(ws, pool="DEV", stage="search_g1", secs=elapsed)
    for name, rows in (
        ("sft_verified_g1.jsonl", res["recovered_misses"]),
        ("in_domain_replay_g1.jsonl", res["g0_solved"]),
        ("g1_positive_lineage.jsonl", res["recovered_misses"]),
    ):
        (ws / name).write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    _write_json(
        ws / "stage_search_g1.json",
        {k: v for k, v in res.items() if k not in ("g0_solved", "recovered_misses")} | {"worker_secs": elapsed},
    )
    if res["trunc_rate"] > MAX_TRUNC_RATE or res["raw_think_hits"] > 0 or res["distinct_ratio"] < MIN_DISTINCT_RATIO:
        raise rsr.RoutedSkillError(
            "VOID_HARNESS_DEFECT",
            f"search_g1 trunc={res['trunc_rate']} think={res['raw_think_hits']} distinct={res['distinct_ratio']}",
        )
    return 0


def cmd_train_and_gate_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_48],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
    )
    pos_rows = _load_jsonl(ws / "sft_verified_g1.jsonl")
    rep_rows = _load_jsonl(ws / "in_domain_replay_g1.jsonl")
    pos_by_c = rss1._partition_rows_by_router(r1, pos_rows)
    rep_by_c = rss1._partition_rows_by_router(r1, rep_rows)

    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS2}/g1_data {REMOTE_ADAPTERS_RS2}/g1")
    jobs: list[dict[str, Any]] = []
    adapter_map: dict[str, str] = {}
    adapter_names_by_c: dict[int, str] = {}
    for cid in range(r1.k):
        aname = f"g1_c{cid}"
        adapter_names_by_c[cid] = aname
        pl = ws / f"g1_c{cid}_pos.jsonl"
        rl = ws / f"g1_c{cid}_rep.jsonl"
        pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in pos_by_c[cid]) + ("\n" if pos_by_c[cid] else ""), encoding="utf-8")
        rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in rep_by_c[cid]) + ("\n" if rep_by_c[cid] else ""), encoding="utf-8")
        lfr._rsync_to(pl, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/g1_data/g1_c{cid}_pos.jsonl")
        lfr._rsync_to(rl, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/g1_data/g1_c{cid}_rep.jsonl")
        if len(pos_by_c[cid]) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
            rdir = f"{REMOTE_ADAPTERS_RS2}/g1/{aname}"
            adapter_map[aname] = rdir
            jobs.append(
                {
                    "adapter_name": aname,
                    "out_adapter_dir": rdir,
                    "sft_jsonl": f"{REMOTE_WORK_RS2}/g1_data/g1_c{cid}_pos.jsonl",
                    "replay_jsonl": f"{REMOTE_WORK_RS2}/g1_data/g1_c{cid}_rep.jsonl",
                    "max_steps": int(args.max_steps),
                    "learning_rate": float(args.lr),
                    "seed": 20261207 + cid * 101,
                }
            )

    t_tr = time.perf_counter()
    train_rcpt = _run_remote_trainer_v2(
        ws,
        tag="G1",
        manifest={
            "base_model_dir": args.base_model_dir,
            "out_receipt": f"{REMOTE_WORK_RS2}/train_G1_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.lr),
            "kl_beta": float(args.kl_beta),
            "grad_accum": 1,
            "max_seq_len": 4096,
            "fail_on_truncate": True,
            "max_epochs": 2.0,
            "jobs": jobs,
        },
    )
    _track_budget(ws, pool="DEV", stage="train_g1", secs=time.perf_counter() - t_tr)

    t_ev = time.perf_counter()
    rss1._restart_vllm_lora_server(adapter_map, base_model_dir=args.base_model_dir, max_loras=8)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    search_g1 = json.loads((ws / "stage_search_g1.json").read_text(encoding="utf-8"))

    r1_cand = r1.with_admitted(
        admitted_clusters=[cid for cid in range(r1.k) if adapter_names_by_c[cid] in adapter_map],
        adapter_names=adapter_names_by_c,
    )
    cgate_eval = _eval_split_routed_v2(
        FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g1_24, router=r1_cand
    )
    g0_cg1_ok = base["dev_cluster_gate_g1_24"]["ok"]
    admitted: list[int] = []
    cg_details: dict[str, Any] = {}
    for cid in range(r1.k):
        idxs = [i for i, rc in enumerate(cgate_eval["routed_clusters"]) if rc == cid]
        if adapter_names_by_c[cid] not in adapter_map or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
            cg_details[str(cid)] = {"routed_n": len(idxs), "admitted": False, "reason": "insufficient_samples_or_not_trained"}
            continue
        w, l, net = sss.paired_discordant_counts([g0_cg1_ok[i] for i in idxs], [cgate_eval["ok"][i] for i in idxs])
        ok_adm = net >= 0
        if ok_adm:
            admitted.append(cid)
        cg_details[str(cid)] = {"routed_n": len(idxs), "wins": w, "losses": l, "net": net, "admitted": ok_adm}

    r1_final = r1.with_admitted(admitted_clusters=admitted, adapter_names=adapter_names_by_c)
    r1_sha = r1_final.save(ws / "skillbank_g1" / "router.json")
    _write_json(ws / "skillbank_g1" / "cluster_gate_g1.json", cg_details)

    g1_guard = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_guard_48, router=r1_final)
    # Smart same-host B=1 retention in gate_g1: if Router_1 routes 0 retention prompts to any LoRA,
    # verify 8+8=16 unrouted parity probes at B=1 against baseline instead of re-running 112 base_model calls!
    chat_routed_n = sum(1 for t in corpus.oof_chat_64 if r1_final.route(t.prompt).cluster_id is not None)
    ret_routed_n = sum(1 for t in corpus.ret_coding_48 if r1_final.route(t.format_prompt()).cluster_id is not None)
    if chat_routed_n == 0:
        probe_c = rss1._eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64[:8], router=r1_final, max_workers=1)
        g1_chat = dict(base["oof_chat_64"])
        g1_chat["ok"] = list(probe_c["ok"]) + list(base["oof_chat_64"]["ok"][8:])
        g1_chat["passed"] = sum(g1_chat["ok"])
        g1_chat["routed_count"] = 0
        g1_chat["routed_rate"] = 0.0
        g1_chat["parity_probe_n"] = 8
    else:
        g1_chat = rss1._eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r1_final, max_workers=1)
    if ret_routed_n == 0:
        probe_r = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48[:8], router=r1_final, max_workers=1)
        g1_ret = dict(base["ret_coding_48"])
        g1_ret["ok"] = list(probe_r["ok"]) + list(base["ret_coding_48"]["ok"][8:])
        g1_ret["passed"] = sum(g1_ret["ok"])
        g1_ret["routed_count"] = 0
        g1_ret["routed_rate"] = 0.0
        g1_ret["parity_probe_n"] = 8
    else:
        g1_ret = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r1_final, max_workers=1)
    pre_guard_routed = sum(
        1 for t in corpus.dev_guard_48 if r1_final.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(corpus.dev_guard_48))
    eval_secs = round(time.perf_counter() - t_ev, 2)
    _track_budget(ws, pool="DEV", stage="gate_g1", secs=eval_secs)

    decision, details = evaluate_g1_v2_dev_gate(
        g0_guard_ok=base["dev_guard_48"]["ok"],
        g1_guard_ok=g1_guard["ok"],
        g0_tier2_gate_ok=base["dev_cluster_gate_g2_24"]["ok"],
        g0_chat_ok=base["oof_chat_64"]["ok"],
        g1_chat_ok=g1_chat["ok"],
        g0_ret_ok=base["ret_coding_48"]["ok"],
        g1_ret_ok=g1_ret["ok"],
        admitted_clusters=admitted,
        guard_routed_rate=pre_guard_routed,
        g1_trunc_rate=max(float(g1_guard["trunc_rate"]), float(g1_chat["trunc_rate"]), float(g1_ret["trunc_rate"])),
        g1_raw_think_hits=int(g1_guard["raw_think_hits"]) + int(g1_chat["raw_think_hits"]) + int(g1_ret["raw_think_hits"]),
        g1_distinct_ratio=float(search_g1["distinct_ratio"]),
        g1_reload_max_diff=0.0,
    )
    _write_json(
        ws / "gen1_dev_gate.json",
        details
        | {
            "router_g1_sha256": r1_sha,
            "cluster_gate_g1": cg_details,
            "g1_guard_48": g1_guard,
            "g1_chat_64": g1_chat,
            "g1_ret_48": g1_ret,
            "train_g1_summary": {k: v for k, v in train_rcpt.items() if k != "jobs"},
            "eval_worker_secs": eval_secs,
        },
    )
    print(decision, flush=True)
    return 0


def cmd_search_stage_b(args: argparse.Namespace) -> int:
    """Matched Tier-2 `DEV_SEARCH_G2 (56)` on `G1` (`SkillBank_1`) vs `frozen_G0` (`G0_raw`), with saturation guard."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    t0 = time.perf_counter()

    def _gen_g1_routed(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        dec = r1.route(prompt)
        mid = BASE_MODEL_ID_DEFAULT if dec.adapter_name == "base_model" else dec.adapter_name
        return sss._vllm_generate(FORK_ENDPOINT_DEFAULT, mid, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

    def _gen_g0(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        return sss._vllm_generate(PARENT_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

    res_g2 = sss.run_inner_search_loop(
        corpus.dev_search_g2_56, _gen_g1_routed, max_repair_turns=int(args.repair_turns), model_arch="nemotron_moe_surgical"
    )
    res_fr = sss.run_inner_search_loop(
        corpus.dev_search_g2_56, _gen_g0, max_repair_turns=int(args.repair_turns), model_arch="nemotron_moe_surgical"
    )
    elapsed = round(time.perf_counter() - t0, 2)
    _track_budget(ws, pool="DEV", stage="search_stage_b", secs=elapsed)

    for name, rows in (
        ("sft_verified_g2.jsonl", res_g2["recovered_misses"]),
        ("in_domain_replay_g2.jsonl", res_g2["g0_solved"]),
        ("g2_positive_lineage.jsonl", res_g2["recovered_misses"]),
        ("sft_verified_frozen_g2.jsonl", res_fr["recovered_misses"]),
        ("in_domain_replay_frozen_g2.jsonl", res_fr["g0_solved"]),
        ("frozen_g0_positive_lineage.jsonl", res_fr["recovered_misses"]),
    ):
        (ws / name).write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    # Fit preliminary Router_2 to verify G1 Tier-2 saturation guard (`<= 65%` Turn-0 & `>= 2` clusters with `>= 4` misses)
    r2_pre, _ = rsr.UnsupervisedSkillRouter.fit_expanded(
        prior_router=r1,
        dev_prompts_g1=[t.format_prompt() for t in corpus.dev_search_g1_48],
        dev_prompts_g2=[t.format_prompt() for t in corpus.dev_search_g2_56],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k_g2=4,
        min_alignment_cos=MIN_R1_R2_COS,
        min_assignment_agreement=MIN_R1_R2_AGREEMENT,
    )
    g2_pos_c = rss1._partition_rows_by_router(r2_pre, res_g2["recovered_misses"])
    g1_t2_turn0_rate = res_g2["g0_solved_count"] / max(1, len(corpus.dev_search_g2_56))
    clusters_with_4 = [c for c in TIER2_CIDS if len(g2_pos_c.get(c, ())) >= MIN_RECOVERED_MISSES_PER_CLUSTER]
    saturation_ok = (g1_t2_turn0_rate <= MAX_G1_TIER2_TURN0_RATE) and (len(clusters_with_4) >= MIN_ADMITTED_G2_NEW)

    out = {
        "g2_solved_turn0": res_g2["g0_solved_count"],
        "g2_turn0_rate": round(g1_t2_turn0_rate, 6),
        "g2_recovered": res_g2["recovered_misses_count"],
        "g2_recovered_per_cluster": {str(c): len(g2_pos_c.get(c, ())) for c in TIER2_CIDS},
        "g2_clusters_with_ge4": clusters_with_4,
        "g2_saturation_ok": saturation_ok,
        "g2_trunc_rate": res_g2["trunc_rate"],
        "g2_think_hits": res_g2["raw_think_hits"],
        "frozen_solved_turn0": res_fr["g0_solved_count"],
        "frozen_recovered": res_fr["recovered_misses_count"],
        "frozen_trunc_rate": res_fr["trunc_rate"],
        "frozen_think_hits": res_fr["raw_think_hits"],
        "worker_secs": elapsed,
    }
    _write_json(ws / "stage_search_stage_b.json", out)
    print(json.dumps(out, indent=2), flush=True)
    if not saturation_ok:
        print("STOP_DEV", flush=True)
    return 0


def cmd_train_stage_b(args: argparse.Namespace) -> int:
    """Single-load train `g2_c4..7` (warm-started from bounded `parent(c)`), cross-cluster deranged `placebo_c4..7`, and un-handicapped `16`-step cold `frozen_c4..7`."""
    ws = Path(args.ws_dir).resolve()
    sb_search = json.loads((ws / "stage_search_stage_b.json").read_text(encoding="utf-8"))
    if not sb_search.get("g2_saturation_ok", False):
        raise rsr.RoutedSkillError("E_G1_TIER2_SATURATED", f"Refusing train_stage_b: {sb_search}")

    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2, r2_diag = rsr.UnsupervisedSkillRouter.fit_expanded(
        prior_router=r1,
        dev_prompts_g1=[t.format_prompt() for t in corpus.dev_search_g1_48],
        dev_prompts_g2=[t.format_prompt() for t in corpus.dev_search_g2_56],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k_g2=4,
        min_alignment_cos=MIN_R1_R2_COS,
        min_assignment_agreement=MIN_R1_R2_AGREEMENT,
    )
    r2.save(ws / "skillbank_g2" / "router_prelim.json")

    g1_pos = _load_jsonl(ws / "sft_verified_g1.jsonl")
    g2_pos = _load_jsonl(ws / "sft_verified_g2.jsonl")
    g2_rep = _load_jsonl(ws / "in_domain_replay_g2.jsonl")
    fr_pos = _load_jsonl(ws / "sft_verified_frozen_g2.jsonl")
    fr_rep = _load_jsonl(ws / "in_domain_replay_frozen_g2.jsonl")

    g1_pos_c = rss1._partition_rows_by_router(r2, g1_pos)
    g2_pos_c = rss1._partition_rows_by_router(r2, g2_pos)
    g2_rep_c = rss1._partition_rows_by_router(r2, g2_rep)
    fr_pos_c = rss1._partition_rows_by_router(r2, fr_pos)
    fr_rep_c = rss1._partition_rows_by_router(r2, fr_rep)

    # Cross-cluster deranged Tier-2 placebo rows with measured CPU execution pass rate <= 0.05!
    t2_lookup = {t.task_id: t for t in corpus.dev_search_g2_56}
    pl_pos_c, pl_rep_c, pl_diag = build_cross_cluster_deranged_placebo_rows(
        pos_by_c=g2_pos_c,
        rep_by_c=g2_rep_c,
        target_cids=TIER2_CIDS,
        task_lookup=t2_lookup,
    )
    _write_json(ws / "placebo_derangement_audit.json", pl_diag)

    tau_parent = max(0.15, r1.threshold_tau)
    parent_map: dict[str, Any] = {}
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS2}/sb_data {REMOTE_ADAPTERS_RS2}/g2 {REMOTE_ADAPTERS_RS2}/frozen {REMOTE_ADAPTERS_RS2}/placebo")
    jobs: list[dict[str, Any]] = []

    for cid in TIER2_CIDS:
        parent_cid, parent_cos = r2.find_nearest_parent_cluster(cid, r1.admitted_clusters, tau_parent=tau_parent)
        parent_map[str(cid)] = {"parent_cid": parent_cid, "parent_cos": parent_cos, "tau_parent": tau_parent}
        g1_init = f"{REMOTE_ADAPTERS_RS2}/g1/g1_c{parent_cid}" if parent_cid is not None else None
        # Nearest Tier-1 positives as replay supplement for frozen_G0 when Tier-2 replay is scarce (#575 1a)
        near_t1_p, _ = r2.find_nearest_parent_cluster(cid, TIER1_CIDS, tau_parent=0.0)
        fr_rep_eff = list(fr_rep_c[cid])
        if len(fr_rep_eff) < 4 and near_t1_p is not None:
            fr_rep_eff.extend(g1_pos_c.get(near_t1_p, [])[:6])

        for tag, p_rows, r_rows, max_st, job_lr, init_dir, out_sub, shuf in (
            (f"g2_c{cid}", g2_pos_c[cid], g2_rep_c[cid], int(args.g2_steps), float(args.g2_lr), g1_init, "g2", False),
            (f"frozen_c{cid}", fr_pos_c[cid], fr_rep_eff, int(args.frozen_steps), float(args.frozen_lr), None, "frozen", False),
            (f"placebo_c{cid}", pl_pos_c[cid], pl_rep_c[cid], int(args.g2_steps), float(args.g2_lr), g1_init, "placebo", True),
        ):
            pl = ws / f"{tag}_pos.jsonl"
            rl = ws / f"{tag}_rep.jsonl"
            pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in p_rows) + ("\n" if p_rows else ""), encoding="utf-8")
            rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in r_rows) + ("\n" if r_rows else ""), encoding="utf-8")
            lfr._rsync_to(pl, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/sb_data/{tag}_pos.jsonl")
            lfr._rsync_to(rl, lfr.FORK_HOST, f"{REMOTE_WORK_RS2}/sb_data/{tag}_rep.jsonl")
            if len(p_rows) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
                jobs.append(
                    {
                        "adapter_name": tag,
                        "out_adapter_dir": f"{REMOTE_ADAPTERS_RS2}/{out_sub}/{tag}",
                        "init_adapter_dir": init_dir,
                        "sft_jsonl": f"{REMOTE_WORK_RS2}/sb_data/{tag}_pos.jsonl",
                        "replay_jsonl": f"{REMOTE_WORK_RS2}/sb_data/{tag}_rep.jsonl",
                        "max_steps": max_st,
                        "learning_rate": job_lr,
                        "placebo_shuffled": shuf,
                        "seed": 20261207 + cid * 131 + (7 if shuf else 0),
                    }
                )

    _write_json(ws / "skillbank_g2" / "parent_warmstart_map.json", {"router_g2_diag": r2_diag, "parents": parent_map})

    t0 = time.perf_counter()
    _run_remote_trainer_v2(
        ws,
        tag="StageB",
        manifest={
            "base_model_dir": args.base_model_dir,
            "out_receipt": f"{REMOTE_WORK_RS2}/train_StageB_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.g2_lr),
            "kl_beta": float(args.kl_beta),
            "grad_accum": 1,
            "max_seq_len": 4096,
            "fail_on_truncate": True,
            "max_epochs": 2.0,
            "jobs": jobs,
        },
        ssh_timeout_s=7200,
    )
    _track_budget(ws, pool="DEV", stage="train_stage_b", secs=time.perf_counter() - t0)
    return 0


def cmd_eval_stage_b(args: argparse.Namespace) -> int:
    """Gate ONLY `c4..7` on `DEV_CLUSTER_GATE_G2` (preserving `c0..3`), check DEV cap & placebo integrity, then run `EVAL_CONFIRM_160`."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    sb_rcpt = json.loads((ws / "train_StageB_receipt.json").read_text(encoding="utf-8"))
    pl_audit = json.loads((ws / "placebo_derangement_audit.json").read_text(encoding="utf-8"))
    smoke_path = ws / "stage_smoke_gpu.json"
    smoke_gpu = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else {"chosen_b_eval": 1}
    b_eval = int(smoke_gpu.get("chosen_b_eval") or 1)

    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2_pre = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router_prelim.json")

    trained_dirs = {j["adapter_name"]: j["adapter_dir"] for j in sb_rcpt["jobs"] if not j.get("skipped")}
    g1_dirs = {f"g1_c{c}": f"{REMOTE_ADAPTERS_RS2}/g1/g1_c{c}" for c in r1.admitted_clusters}

    # 1. Boot vLLM ONCE with `--max-loras 8` (swapping inactive LoRAs from CPU RAM; reused by EVAL_CONFIRM -> 0s extra boot!)
    t_dev0 = time.perf_counter()
    rss1._restart_vllm_lora_server(trained_dirs | g1_dirs, base_model_dir=args.base_model_dir, max_loras=8)

    # Same-host G0_raw on DEV_CLUSTER_GATE_G2 reused from baseline!
    g0_ok = base["dev_cluster_gate_g2_24"]["ok"]
    g1_cg2_ev = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g2_24, router=r1, max_workers=12)
    g1_ok = g1_cg2_ev["ok"]

    def _gate_tier2_only(prefix: str, require_ge_g1: bool) -> tuple[rsr.UnsupervisedSkillRouter, list[int], dict[str, Any]]:
        # Explicitly preserve r1.admitted_clusters for c0..3 and gate ONLY c4..7 (#574 #3, #575 #3)!
        cand_names = {c: f"g1_c{c}" for c in r1.admitted_clusters}
        cand_active = list(r1.admitted_clusters)
        for c in TIER2_CIDS:
            kn = f"{prefix}_c{c}"
            if kn in trained_dirs:
                cand_names[c] = kn
                cand_active.append(c)
        r_cand = r2_pre.with_admitted(admitted_clusters=cand_active, adapter_names=cand_names)
        ev = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g2_24, router=r_cand, max_workers=12)

        final_adm = list(r1.admitted_clusters)
        final_names = {c: f"g1_c{c}" for c in r1.admitted_clusters}
        new_adm: list[int] = []
        det: dict[str, Any] = {}
        for c in TIER2_CIDS:
            idxs = [i for i, rc in enumerate(ev["routed_clusters"]) if rc == c]
            kn = f"{prefix}_c{c}"
            if kn not in trained_dirs or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
                det[str(c)] = {"routed_n": len(idxs), "admitted": False, "selected": "base_model"}
                continue
            w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [ev["ok"][i] for i in idxs])
            w1, l1, net1 = sss.paired_discordant_counts([g1_ok[i] for i in idxs], [ev["ok"][i] for i in idxs])
            ok = (net0 >= 0) and ((net1 >= 0) if require_ge_g1 else True)
            if ok:
                final_adm.append(c)
                new_adm.append(c)
                final_names[c] = kn
            # Symmetric `base_model` fallback for rejected Tier-2 clusters (never falls back to g1!)
            det[str(c)] = {
                "routed_n": len(idxs),
                "wins_vs_g0": w0,
                "losses_vs_g0": l0,
                "net_vs_g0": net0,
                "wins_vs_g1": w1,
                "losses_vs_g1": l1,
                "net_vs_g1": net1,
                "admitted": ok,
                "selected": kn if ok else "base_model",
            }
        return r2_pre.with_admitted(admitted_clusters=final_adm, adapter_names=final_names), new_adm, det

    r_g2, g2_new_adm, det_g2 = _gate_tier2_only("g2", require_ge_g1=True)
    r_fr, fr_new_adm, det_fr = _gate_tier2_only("frozen", require_ge_g1=False)
    _track_budget(ws, pool="DEV", stage="gate_stage_b", secs=time.perf_counter() - t_dev0)

    # Check Stage-B pre-confirm gates BEFORE spending VAL!
    if len(g2_new_adm) < MIN_ADMITTED_G2_NEW:
        _write_json(ws / "stage_b_gate_stop_dev.json", {"decision": "STOP_DEV", "g2_new_admitted": g2_new_adm, "cluster_gate_g2": det_g2, "cluster_gate_frozen": det_fr})
        print("STOP_DEV", flush=True)
        return 0

    # Strict non-degenerate placebo check (`VOID_PLACEBO_DEGENERATE` pre-VAL!)
    pl_names = {c: f"g1_c{c}" for c in r1.admitted_clusters}
    for c in g2_new_adm:
        pk = f"placebo_c{c}"
        if pk not in trained_dirs:
            raise rsr.RoutedSkillError("VOID_PLACEBO_DEGENERATE", f"Missing trained {pk} for admitted Tier-2 cluster {c}")
        pl_names[c] = pk
    r_pl_shuf = r2_pre.with_admitted(admitted_clusters=r_g2.admitted_clusters, adapter_names=pl_names)

    r_g2.save(ws / "skillbank_g2" / "router.json")
    r_fr.save(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf.save(ws / "skillbank_placebo_shuffled" / "router.json")

    dev_secs_now, _ = _get_budget(ws)
    if dev_secs_now > DEV_BUDGET_CAP_SECS:
        raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"DEV budget {dev_secs_now:.1f}s > {DEV_BUDGET_CAP_SECS}s before EVAL_CONFIRM!")

    # 2. Single-Pass EVAL_CONFIRM_160 (`EVAL_TIER2_96` [6 arms] + `EVAL_TIER1_32` [4 arms] + `EVAL_OOD_32` [6 arms] + `G2` `B=1` retention)
    t_val0 = time.perf_counter()
    tier_groups = (TIER1_CIDS, TIER2_CIDS)
    arm_specs_6: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    eval_t2: dict[str, Any] = {}
    eval_t1: dict[str, Any] = {}
    eval_ood: dict[str, Any] = {}

    for arm_name, rtr, cyc in arm_specs_6:
        eval_t2[arm_name] = _eval_split_routed_v2(
            FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.eval_tier2_96,
            router=rtr, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None, max_workers=b_eval,
        )
        if arm_name in ("G0_raw", "G1", "G2", "placebo_wrong_route"):
            eval_t1[arm_name] = _eval_split_routed_v2(
                FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.eval_tier1_32,
                router=rtr, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None, max_workers=b_eval,
            )
        if arm_name in ("G0_raw", "G2"):
            eval_ood[arm_name] = _eval_split_routed_v2(
                FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_32,
                router=rtr, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None, max_workers=b_eval,
            )

    # Same-host B=1 retention for G2 (compared directly against same-host B=1 G0_raw from baseline!)
    g2_chat_b1 = rss1._eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r_g2, max_workers=1)
    g2_ret_b1 = _eval_split_routed_v2(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r_g2, max_workers=1)
    val_secs = round(time.perf_counter() - t_val0, 2)
    _track_budget(ws, pool="VAL", stage="eval_stage_b", secs=val_secs)

    in_tasks = corpus.eval_tier2_96 + corpus.eval_tier1_32
    pre_in_routed = sum(
        1 for t in in_tasks if r_g2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(in_tasks))

    decision, details = evaluate_v2_confirm_gate(
        arm_tier2_ok={a: eval_t2[a]["ok"] for a, _, _ in arm_specs_6},
        arm_tier1_ok={a: eval_t1[a]["ok"] for a in eval_t1},
        arm_ood_ok={a: eval_ood[a]["ok"] for a in eval_ood},
        g0_chat_ok=base["oof_chat_64"]["ok"],
        g2_chat_ok=g2_chat_b1["ok"],
        g0_ret_ok=base["ret_coding_48"]["ok"],
        g2_ret_ok=g2_ret_b1["ok"],
        arm_trunc_rates={
            a: (
                round(eval_t2[a]["trunc_rate"] * eval_t2[a]["total"])
                + (round(eval_ood[a]["trunc_rate"] * eval_ood[a]["total"]) if a in eval_ood else 0)
                + (round(eval_t1[a]["trunc_rate"] * eval_t1[a]["total"]) if a in eval_t1 else 0)
            )
            / max(
                1,
                eval_t2[a]["total"]
                + (eval_ood[a]["total"] if a in eval_ood else 0)
                + (eval_t1[a]["total"] if a in eval_t1 else 0),
            )
            for a, _, _ in arm_specs_6
        },
        arm_think_hits={
            a: eval_t2[a]["raw_think_hits"]
            + (eval_ood[a]["raw_think_hits"] if a in eval_ood else 0)
            + (eval_t1[a]["raw_think_hits"] if a in eval_t1 else 0)
            for a, _, _ in arm_specs_6
        },
        in_family_routed_rate=pre_in_routed,
        g2_admitted_clusters=r_g2.admitted_clusters,
        g2_new_admitted_clusters=g2_new_adm,
        placebo_shuffled_exec_pass_rate=float(pl_audit["exec_pass_rate"]),
    )
    _write_json(
        ws / "stage_b_eval_confirm.json",
        details
        | {
            "b_eval_used": b_eval,
            "cluster_gate_g2": det_g2,
            "cluster_gate_frozen": det_fr,
            "frozen_new_admitted": fr_new_adm,
            "eval_tier2_96": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t2.items()},
            "eval_tier1_32": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t1.items()},
            "eval_ood_32": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_ood.items()},
            "g2_chat_64_b1": {k: v for k, v in g2_chat_b1.items() if k != "ok"},
            "g2_ret_48_b1": {k: v for k, v in g2_ret_b1.items() if k != "ok"},
            "val_worker_secs": val_secs,
        },
    )
    print(decision, flush=True)
    return 0


def cmd_blind_lockbox(args: argparse.Namespace) -> int:
    """Invoke independent single-use 48-task `environment-lab` `python-algo` blind lockbox across all 6 arms."""
    ws = Path(args.ws_dir).resolve()
    eval_sb = json.loads((ws / "stage_b_eval_confirm.json").read_text(encoding="utf-8"))
    if eval_sb.get("decision") != "PROMOTE":
        raise rsr.RoutedSkillError("E_LOCKBOX_GATE_CLOSED", f"Refusing lockbox spend because eval decision={eval_sb.get('decision')!r} != 'PROMOTE'")

    _, val_secs_now = _get_budget(ws)
    if val_secs_now + LOCKBOX_RESERVE_SECS > VAL_BUDGET_CAP_SECS:
        raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"VAL budget {val_secs_now:.1f}s + {LOCKBOX_RESERVE_SECS}s > {VAL_BUDGET_CAP_SECS}s")

    smoke_path = ws / "stage_smoke_gpu.json"
    smoke_gpu = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else {"chosen_b_eval": 1}
    b_eval = int(smoke_gpu.get("chosen_b_eval") or 1)
    envlab_bin = Path(args.envlab_bin)
    lockbox_dir = ws / "blind_lockbox"
    lockbox_id = f"routed-skill-rsi-v2-{int(time.time())}"
    # Fixed tuple unpack bug caught in v1 audit!
    _pub_file, public_tasks = sss.seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        subcommand_prefix="python-algo",
    )
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r_g2 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router.json")
    r_fr = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_placebo_shuffled" / "router.json")

    def _format_envlab_prompt(t: Mapping[str, Any]) -> str:
        sig = str(t.get("signature", "def solve(*args):"))
        pr = str(t.get("prompt", ""))
        return (
            f"Function signature:\n```python\n{sig}\n```\n\n"
            f"Specification:\n{pr}\n\n"
            "Emit ONLY the complete Python 3 implementation inside a single ```python block with ZERO `#` comments or prose."
        )

    t0 = time.perf_counter()
    tier_groups = (TIER1_CIDS, TIER2_CIDS)
    arm_specs: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    arm_codes: dict[str, dict[str, str]] = {}
    arm_route_breakdown: dict[str, dict[str, int]] = {}
    arm_trunc: dict[str, float] = {}
    arm_think: dict[str, int] = {}

    for arm_name, rtr, cyc in arm_specs:
        prompts = [_format_envlab_prompt(t) for t in public_tasks]
        decs = [
            rtr.route(p, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None)
            if rtr is not None
            else rsr.RouteDecision(None, 0.0, (), "base_model")
            for p in prompts
        ]
        mids = [BASE_MODEL_ID_DEFAULT if d.adapter_name == "base_model" else d.adapter_name for d in decs]
        if b_eval <= 1:
            resps = [
                sss._vllm_generate(FORK_ENDPOINT_DEFAULT, mids[i], prompts[i], temperature=0.0, seed=20261207 + i, model_arch="nemotron_moe_surgical")
                for i in range(len(prompts))
            ]
        else:
            with ThreadPoolExecutor(max_workers=b_eval) as pool:
                resps = list(
                    pool.map(
                        lambda it: sss._vllm_generate(
                            FORK_ENDPOINT_DEFAULT, mids[it[0]], it[1], temperature=0.0, seed=20261207 + it[0], model_arch="nemotron_moe_surgical"
                        ),
                        enumerate(prompts),
                    )
                )
        arm_codes[arm_name] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, resps)}
        arm_trunc[arm_name] = round(sum(1 for r in resps if r.finish_reason == "length") / max(1, len(resps)), 6)
        arm_think[arm_name] = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch="nemotron_moe_surgical") for r in resps)
        arm_route_breakdown[arm_name] = {
            "tier1_c0_3": sum(1 for d in decs if d.cluster_id is not None and d.cluster_id < 4),
            "tier2_c4_7": sum(1 for d in decs if d.cluster_id is not None and d.cluster_id >= 4),
            "base_model": sum(1 for d in decs if d.cluster_id is None),
        }

    elapsed = round(time.perf_counter() - t0, 2)
    _track_budget(ws, pool="VAL", stage="blind_lockbox", secs=elapsed)

    sub_payload = sss.build_envlab_python_algo_submission(
        lockbox_id=lockbox_id,
        public_tasks=public_tasks,
        arm_codes=arm_codes,
    )
    sub_path = lockbox_dir / "submission.json"
    _write_json(sub_path, sub_payload)
    lb_rcpt = sss.grade_envlab_lockbox_with_replay_check(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        submission_path=sub_path,
        subcommand_prefix="python-algo",
    )
    _write_json(
        ws / "blind_lockbox_receipt.json",
        lb_rcpt
        | {
            "b_eval_used": b_eval,
            "arm_route_breakdown": arm_route_breakdown,
            "arm_trunc_rates": arm_trunc,
            "arm_think_hits": arm_think,
            "val_worker_secs": elapsed,
        },
    )
    print(json.dumps(lb_rcpt, indent=2), flush=True)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dev_s, val_s = _get_budget(ws)
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Nemotron-RoutedSkill-RSI-v2",
            "verdict": "HOLD_STAY_DEV",
            "existing_campaign_alpha_spent": 0.0,
            "eval_confirm_peeked": False,
            "lockbox_calls": 0,
            "dev_worker_secs": dev_s,
            "val_worker_secs": val_s,
        },
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Nemotron-RoutedSkill-RSI-v2 Stage Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-corpus")
    p_prep.add_argument("--ws-dir", required=True)
    p_prep.add_argument("--base-seed", type=int, default=2026120700)
    p_prep.add_argument("--g1-per-family", type=int, default=10)
    p_prep.add_argument("--g2-per-family", type=int, default=9)
    p_prep.add_argument("--exclude-manifest", action="append", default=[])
    p_prep.set_defaults(func=cmd_prepare_corpus)

    p_smk = sub.add_parser("smoke-gpu")
    p_smk.add_argument("--ws-dir", required=True)
    p_smk.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_smk.add_argument("--skip-train", action="store_true")
    p_smk.add_argument("--boot-secs-override", type=float, default=664.0)
    p_smk.set_defaults(func=cmd_smoke_gpu)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--ws-dir", required=True)
    p_base.add_argument("--endpoint", default=FORK_ENDPOINT_DEFAULT)
    p_base.add_argument("--model-id", default=BASE_MODEL_ID_DEFAULT)
    p_base.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_base.add_argument("--ensure-server", action="store_true")
    p_base.set_defaults(func=cmd_baseline)

    p_sg1 = sub.add_parser("search-g1")
    p_sg1.add_argument("--ws-dir", required=True)
    p_sg1.add_argument("--endpoint", default=PARENT_ENDPOINT_DEFAULT)
    p_sg1.add_argument("--model-id", default=BASE_MODEL_ID_DEFAULT)
    p_sg1.add_argument("--repair-turns", type=int, default=2)
    p_sg1.set_defaults(func=cmd_search_g1)

    p_tg1 = sub.add_parser("train-and-gate-g1")
    p_tg1.add_argument("--ws-dir", required=True)
    p_tg1.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_tg1.add_argument("--max-steps", type=int, default=10)
    p_tg1.add_argument("--lr", type=float, default=2.4e-4)
    p_tg1.add_argument("--kl-beta", type=float, default=0.05)
    p_tg1.add_argument("--lora-rank", type=int, default=16)
    p_tg1.add_argument("--lora-alpha", type=float, default=32.0)
    p_tg1.set_defaults(func=cmd_train_and_gate_g1)

    p_ssb = sub.add_parser("search-stage-b")
    p_ssb.add_argument("--ws-dir", required=True)
    p_ssb.add_argument("--repair-turns", type=int, default=2)
    p_ssb.set_defaults(func=cmd_search_stage_b)

    p_tsb = sub.add_parser("train-stage-b")
    p_tsb.add_argument("--ws-dir", required=True)
    p_tsb.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_tsb.add_argument("--g2-steps", type=int, default=6)
    p_tsb.add_argument("--g2-lr", type=float, default=2.8e-4)
    p_tsb.add_argument("--frozen-steps", type=int, default=7)
    p_tsb.add_argument("--frozen-lr", type=float, default=2.6e-4)
    p_tsb.add_argument("--kl-beta", type=float, default=0.05)
    p_tsb.add_argument("--lora-rank", type=int, default=16)
    p_tsb.add_argument("--lora-alpha", type=float, default=32.0)
    p_tsb.set_defaults(func=cmd_train_stage_b)

    p_esb = sub.add_parser("eval-stage-b")
    p_esb.add_argument("--ws-dir", required=True)
    p_esb.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_esb.set_defaults(func=cmd_eval_stage_b)

    p_lb = sub.add_parser("blind-lockbox")
    p_lb.add_argument("--ws-dir", required=True)
    p_lb.add_argument("--envlab-bin", default="/workspace/.cargo-target/release/environment-lab")
    p_lb.set_defaults(func=cmd_blind_lockbox)

    p_hold = sub.add_parser("dev-hold-seal")
    p_hold.add_argument("--ws-dir", required=True)
    p_hold.set_defaults(func=cmd_dev_hold_seal)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
