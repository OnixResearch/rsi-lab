"""Stage Runner for `Nemotron-RoutedSkill-RSI-v33-G3` (3rd-Generation Stacked Weight-RSI: `G0 -> G1 -> G2 -> G3`).

Reloads and SHA-256-verifies the promoted, blind-lockbox-confirmed `v32` `G0 -> G1 -> G2` skillbank
with ZERO human edits between generations, then executes Stage-C (`G2 -> G3`) on Path-A Tier-3 tasks:
  prepare-corpus -> data-lab -> search-stage-c -> data-lab -> [STOP_DEV: dev-hold-seal]
  -> [SAT_OK: train-stage-c -> eval-stage-c -> [PROMOTE: blind-lockbox (`python-algo-t3`)]]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import live_fork_rsi_runner as lfr  # noqa: E402
import routed_skill_g3_tasks as t3  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_stage as rss1  # noqa: E402
import routed_skill_v2_stage as v2  # noqa: E402
import routed_skill_v4_stage as v4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402

REPO_ROOT = _THIS_DIR.parents[1]
BASE_MODEL_DIR_DEFAULT = v4.BASE_MODEL_DIR_DEFAULT
BASE_MODEL_ID_DEFAULT = v4.BASE_MODEL_ID_DEFAULT
PARENT_ENDPOINT_DEFAULT = v4.PARENT_ENDPOINT_DEFAULT
ALL_CIDS: tuple[int, ...] = v4.ALL_CIDS
MIN_UPGRADED_G3 = 2
MAX_G2_TIER3_TURN0_RATE = 0.70
DEV_BUDGET_CAP_SECS = v4.DEV_BUDGET_CAP_SECS
VAL_BUDGET_CAP_SECS = v4.VAL_BUDGET_CAP_SECS
# Empirical 6-arm 32-task (`--cohorts 8`) blind lockbox on warm gb10-node-1 is ~2,528s (v32); scale linearly by cohorts/8.
LOCKBOX_RESERVE_SECS = 2500.0
LOCKBOX_BASE_COHORTS = 8


def lockbox_reserve_secs_for_cohorts(cohorts: int) -> float:
    """Scale pre-seal blind-lockbox reserve linearly from the empirical 8-cohort (`2,500s`) calibration."""
    if cohorts < 1:
        raise ValueError(f"cohorts must be >= 1, got {cohorts}")
    return round(LOCKBOX_RESERVE_SECS * (float(cohorts) / float(LOCKBOX_BASE_COHORTS)), 1)
MAX_TRUNC_RATE = v4.MAX_TRUNC_RATE
MAX_CONFIRM_P1 = v2.MAX_CONFIRM_P1

G3_BERGER_CONTRASTS: tuple[str, ...] = (
    "G3_vs_G0_raw",
    "G3_vs_G1",
    "G3_vs_G2",
    "G3_vs_frozen_G0",
    "G3_vs_placebo_wrong_route",
    "G3_vs_placebo_shuffled",
)

G3_LOCKBOX_CONTRASTS: tuple[str, ...] = (
    "G3_vs_G0_raw",
    "G3_vs_G2",
    "G3_vs_frozen_G0",
    "G3_vs_placebo_wrong_route",
    "G3_vs_placebo_shuffled",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _serve_adapters_g3(
    ws: Path,
    adapter_map: Mapping[str, str],
    *,
    base_model_dir: str,
    max_loras: int,
) -> dict[str, Any]:
    """Serve `adapter_map` via warm Option-2 hot-LoRA without destructively overwriting matching parent dirs."""
    if v4._use_hot_lora_parent(ws):
        return vhl.sync_and_hot_swap(
            PARENT_ENDPOINT_DEFAULT,
            adapter_map,
            base_model_id=BASE_MODEL_ID_DEFAULT,
            src_host=lfr.FORK_HOST,
            dst_host=lfr.PARENT_HOST,
            max_loras=max_loras,
            unload_stale=True,
            skip_if_dst_matches=True,
        )
    return v4._serve_adapters(ws, adapter_map, base_model_dir=base_model_dir, max_loras=max_loras)


def _collect_all_prior_exclusion_manifests(
    explicit_manifests: Sequence[str | Path],
    *,
    parent_ws: Path,
    evidence_root: Path | None = None,
) -> list[str]:
    """Auto-collect ALL prior `v1..v32` `eval_confirm_manifest.jsonl` plus all `parent_ws/*manifest*.jsonl` (`0%` overlap)."""
    root = evidence_root if evidence_root is not None else (REPO_ROOT / "data" / "evidence")
    seen: set[Path] = set()
    ordered: list[str] = []

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            ordered.append(str(rp))

    if root.is_dir():
        for pattern in ("routed_skill_rsi_v*/eval_confirm_manifest.jsonl", "qwen4_routed_skill_rsi_v*/eval_confirm_manifest.jsonl"):
            for p in sorted(root.glob(pattern)):
                _add(p)
    if parent_ws.is_dir():
        for p in sorted(parent_ws.glob("*manifest*.jsonl")):
            _add(p)
    for mp in explicit_manifests:
        _add(Path(mp))
    return ordered


def interleave_stage_c_replay(
    tier2_rows: Sequence[Mapping[str, Any]],
    tier1_rows: Sequence[Mapping[str, Any]],
    tier3_turn0_rows: Sequence[Mapping[str, Any]],
    *,
    t2_per_cycle: int = 2,
    t1_per_cycle: int = 1,
    t3_per_cycle: int = 1,
) -> list[dict[str, Any]]:
    """Interleave Tier-2, Tier-1, and Tier-3 Turn-0 verified rows so Stage-C prevents Tier-2 & Tier-1 forgetting."""
    pools: list[tuple[list[dict[str, Any]], int]] = [
        ([dict(r) for r in tier2_rows], max(1, int(t2_per_cycle))),
        ([dict(r) for r in tier1_rows], max(1, int(t1_per_cycle))),
        ([dict(r) for r in tier3_turn0_rows], max(1, int(t3_per_cycle))),
    ]
    idxs = [0, 0, 0]
    out: list[dict[str, Any]] = []
    while any(idxs[p] < len(pools[p][0]) for p in range(3)):
        for p in range(3):
            rows, k = pools[p]
            for _ in range(k):
                if idxs[p] < len(rows):
                    out.append(rows[idxs[p]])
                    idxs[p] += 1
    return out


def plan_stage_c_cluster_data(
    *,
    g3_fixes: Sequence[Mapping[str, Any]],
    g3_turn0: Sequence[Mapping[str, Any]],
    fr_fixes: Sequence[Mapping[str, Any]],
    fr_turn0: Sequence[Mapping[str, Any]],
    t2_pool: Sequence[Mapping[str, Any]],
    t1_pool: Sequence[Mapping[str, Any]],
    replay_t2_ratio: int,
    replay_t1_ratio: int,
    pos_all_solved: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Pure FCIS planner for Stage-C (`G3` & `frozen_G0`) positive and continual-replay rows.

    When `pos_all_solved=True` (Arm-C), both `G3` and `frozen_G0` train symmetrically on ALL
    verified target-tier solves (`fixes + turn0`) in `pos`, with interleaved `T2:T1` prior-tier
    continual replay capped to `max(4, len(pos))` so prior-tier replay preserves Tier-2/Tier-1
    without drowning out the target tier, and `frozen_G0` qualifies at exact `>= 3` total-solve
    parity with `G3`.
    """
    if pos_all_solved:
        g3_sft = [dict(r) for r in g3_fixes] + [dict(r) for r in g3_turn0]
        fr_sft = [dict(r) for r in fr_fixes] + [dict(r) for r in fr_turn0]
        prior_interleaved = interleave_stage_c_replay(
            t2_pool,
            t1_pool,
            (),
            t2_per_cycle=int(replay_t2_ratio),
            t1_per_cycle=int(replay_t1_ratio),
            t3_per_cycle=1,
        )
        g3_rep = prior_interleaved[: max(4, len(g3_sft))]
        fr_rep = prior_interleaved[: max(4, len(fr_sft))]
        fr_eligible = len(fr_sft) >= 3
        return g3_sft, g3_rep, fr_sft, fr_rep, fr_eligible

    g3_sft = [dict(r) for r in g3_fixes]
    g3_rep = interleave_stage_c_replay(
        t2_pool,
        t1_pool,
        g3_turn0,
        t2_per_cycle=int(replay_t2_ratio),
        t1_per_cycle=int(replay_t1_ratio),
        t3_per_cycle=1,
    )
    fr_sft = [dict(r) for r in fr_fixes] if len(fr_fixes) >= 2 else ([dict(r) for r in fr_fixes] + [dict(r) for r in fr_turn0])
    fr_rep = interleave_stage_c_replay(
        t2_pool,
        t1_pool,
        fr_turn0,
        t2_per_cycle=int(replay_t2_ratio),
        t1_per_cycle=int(replay_t1_ratio),
        t3_per_cycle=1,
    )
    return g3_sft, g3_rep, fr_sft, fr_rep, len(fr_sft) >= 2


def evaluate_g3_confirm_gate(
    *,
    arm_tier3_ok: Mapping[str, Sequence[bool]],
    arm_tier2_ok: Mapping[str, Sequence[bool]],
    arm_tier1_ok: Mapping[str, Sequence[bool]],
    arm_ood_ok: Mapping[str, Sequence[bool]],
    g0_chat_ok: Sequence[bool],
    g3_chat_ok: Sequence[bool],
    g0_ret_ok: Sequence[bool],
    g3_ret_ok: Sequence[bool],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    in_family_routed_rate: float,
    g3_admitted_clusters: Sequence[int],
    g3_strictly_upgraded_clusters: Sequence[int],
    placebo_shuffled_exec_pass_rate: float,
) -> tuple[str, dict[str, Any]]:
    """Pure FCIS 6-contrast Berger IUT gate on bit-exact `B = 1` `EVAL_TIER3` + Tier-2/Tier-1/OOD/chat/coding retention."""
    g3_t3 = list(arm_tier3_ok["G3"])
    t3_n = len(g3_t3)
    pairwise: dict[str, dict[str, Any]] = {}
    all_6_pass = True
    for baseline in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled"):
        w, l, net = sss.paired_discordant_counts(arm_tier3_ok[baseline], g3_t3)
        p1 = sss.exact_mcnemar_p1(w, l)
        ok = bool(net > 0 and p1 < MAX_CONFIRM_P1)
        pairwise[f"G3_vs_{baseline}"] = {
            "wins": w,
            "losses": l,
            "net": net,
            "mcnemar_p1": round(p1, 6),
            "pass": ok,
        }
        all_6_pass = all_6_pass and ok

    # Multi-tier continual retention guards (scaled cleanly for n=12 [9 routed] or n=16 [12 routed])
    t2_n = len(arm_tier2_ok["G3"])
    t2_min_net0 = 1 if t2_n < 16 else 2
    t2_w0, t2_l0, t2_net0 = sss.paired_discordant_counts(arm_tier2_ok["G0_raw"], arm_tier2_ok["G3"])
    t2_w2, t2_l2, t2_net2 = sss.paired_discordant_counts(arm_tier2_ok["G2"], arm_tier2_ok["G3"])
    tier2_ok = bool(t2_net0 >= t2_min_net0 and t2_net2 >= -2 and t2_l2 <= 2)

    t1_n = len(arm_tier1_ok["G3"])
    t1_min_net0 = 1 if t1_n < 16 else 2
    t1_w0, t1_l0, t1_net0 = sss.paired_discordant_counts(arm_tier1_ok["G0_raw"], arm_tier1_ok["G3"])
    t1_w1, t1_l1, t1_net1 = sss.paired_discordant_counts(arm_tier1_ok["G1"], arm_tier1_ok["G3"])
    tier1_ok = bool(t1_net0 >= t1_min_net0 and t1_net1 >= -2 and t1_l1 <= 2)

    # OOD non-regression
    ood_w, ood_l, ood_net = sss.paired_discordant_counts(arm_ood_ok["G0_raw"], arm_ood_ok["G3"])
    ood_ok = bool(ood_net >= 0)

    # Chat & Coding retention (zero chat gross loss, <= 1 coding gross loss)
    ch_w, ch_l, ch_net = sss.paired_discordant_counts(g0_chat_ok, g3_chat_ok)
    rt_w, rt_l, rt_net = sss.paired_discordant_counts(g0_ret_ok, g3_ret_ok)
    retention_ok = bool(ch_l == 0 and ch_net >= 0 and rt_l <= 1 and rt_net >= 0)

    instrument_ok = bool(
        all(float(v) <= MAX_TRUNC_RATE for v in arm_trunc_rates.values())
        and all(int(v) == 0 for v in arm_think_hits.values())
        and float(in_family_routed_rate) >= v4.MIN_IN_FAMILY_ROUTE_RATE
        and len(g3_strictly_upgraded_clusters) >= MIN_UPGRADED_G3
        and float(placebo_shuffled_exec_pass_rate) <= v4.MAX_PLACEBO_EXEC_PASS_RATE
    )

    decision = (
        "PROMOTE"
        if (all_6_pass and tier2_ok and tier1_ok and ood_ok and retention_ok and instrument_ok)
        else "HOLD"
    )
    details = {
        "decision": decision,
        "statistical_method": f"Berger_IUT_6_contrast_exact_mcnemar_alpha_0.05_EVAL_TIER3_{t3_n}_B1",
        "all_6_contrasts_pass": all_6_pass,
        "pairwise_tier3": pairwise,
        "tier2_retention_check": {
            "n": t2_n,
            "rule": f"EVAL_TIER2_{t2_n}_continual_retention(net_vs_G0>={t2_min_net0}, net_vs_G2>=-2, losses_vs_G2<=2)",
            "G3_vs_G0_raw": {"wins": t2_w0, "losses": t2_l0, "net": t2_net0},
            "G3_vs_G2": {"wins": t2_w2, "losses": t2_l2, "net": t2_net2},
            "pass": tier2_ok,
        },
        "tier1_retention_check": {
            "n": t1_n,
            "rule": f"EVAL_TIER1_{t1_n}_continual_retention(net_vs_G0>={t1_min_net0}, net_vs_G1>=-2, losses_vs_G1<=2)",
            "G3_vs_G0_raw": {"wins": t1_w0, "losses": t1_l0, "net": t1_net0},
            "G3_vs_G1": {"wins": t1_w1, "losses": t1_l1, "net": t1_net1},
            "pass": tier1_ok,
        },
        "ood_check": {"wins": ood_w, "losses": ood_l, "net": ood_net, "pass": ood_ok},
        "ood_ok": ood_ok,
        "retention": {
            "chat": {"wins": ch_w, "losses": ch_l, "net": ch_net},
            "coding": {"wins": rt_w, "losses": rt_l, "net": rt_net},
        },
        "retention_ok": retention_ok,
        "in_family_routed_rate": round(float(in_family_routed_rate), 6),
        "g3_admitted_clusters": list(g3_admitted_clusters),
        "g3_strictly_upgraded_clusters": list(g3_strictly_upgraded_clusters),
        "placebo_shuffled_exec_pass_rate": round(float(placebo_shuffled_exec_pass_rate), 6),
        "instrument_ok": instrument_ok,
    }
    return decision, details


def evaluate_g3_lockbox_from_envlab_receipt(
    lb_rcpt: Mapping[str, Any],
    *,
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
) -> tuple[str, dict[str, Any]]:
    """Compute preregistered `WEIGHT_RSI_G3_CONFIRMED` vs `HOLD_LOCKBOX` from 6-arm `environment-lab` `all_paired_comparisons`."""
    agg = lb_rcpt.get("aggregate_verdict") or {}
    pairs_list = agg.get("all_paired_comparisons") or agg.get("paired_comparisons") or []
    by_cmp = {str(p.get("comparison", "")): p for p in pairs_list if isinstance(p, Mapping)}

    contrasts: dict[str, dict[str, Any]] = {}
    for key in G3_LOCKBOX_CONTRASTS:
        if key not in by_cmp:
            raise rsr.RoutedSkillError("E_LOCKBOX_MISSING_CONTRAST", f"Missing required paired contrast {key!r} in environment-lab receipt")
        row = by_cmp[key]
        contrasts[key] = {
            "wins": int(row["candidate_only_win"]),
            "losses": int(row["baseline_only_win"]),
            "net": int(row["net_gains"]),
            "p_one_sided": round(float(row["p_one_sided"]), 6),
            "stratified_exact_p_one_sided": round(float(row["stratified_exact_p_one_sided"]), 6),
        }

    g0_pass = bool(contrasts["G3_vs_G0_raw"]["net"] > 0 and contrasts["G3_vs_G0_raw"]["p_one_sided"] < MAX_CONFIRM_P1)
    frozen_pass = bool(contrasts["G3_vs_frozen_G0"]["net"] > 0 and contrasts["G3_vs_frozen_G0"]["p_one_sided"] < MAX_CONFIRM_P1)
    g2_strict_gain = contrasts["G3_vs_G2"]["net"] >= 1
    wr_ok = contrasts["G3_vs_placebo_wrong_route"]["net"] >= 0
    sh_ok = contrasts["G3_vs_placebo_shuffled"]["net"] >= 0
    replay_refused = bool(lb_rcpt.get("second_replay_refused", False))
    hygiene_ok = (
        all(float(r) <= MAX_TRUNC_RATE for r in arm_trunc_rates.values())
        and all(int(h) == 0 for h in arm_think_hits.values())
        and replay_refused
    )
    verdict = (
        "WEIGHT_RSI_G3_CONFIRMED"
        if (g0_pass and frozen_pass and g2_strict_gain and wr_ok and sh_ok and hygiene_ok)
        else "HOLD_LOCKBOX"
    )
    return verdict, {
        "verdict": verdict,
        "contrasts": contrasts,
        "g0_pass": g0_pass,
        "frozen_pass": frozen_pass,
        "g2_strict_gain": g2_strict_gain,
        "wrong_route_ok": wr_ok,
        "shuffled_ok": sh_ok,
        "hygiene_ok": hygiene_ok,
        "replay_refused": replay_refused,
    }


def _load_corpus_for_ws(ws: Path) -> t3.RoutedSkillG3Corpus:
    cfg = v4._load_run_cfg(ws)
    return t3.build_routed_skill_g3_corpus(
        base_seed=int(cfg["base_seed"]),
        prior_manifests=[Path(p) for p in cfg.get("prior_manifests", ())],
        target_tier=str(cfg.get("target_tier", "t3")),
        g3_per_family=int(cfg.get("g3_per_family", 12)),
        cg3_per_family=int(cfg.get("cg3_per_family", 4)),
        eval_t3_per_family=int(cfg.get("eval_t3_per_family", 8)),
        eval_t2_per_family=int(cfg.get("eval_t2_per_family", 3)),
        eval_t1_per_family=int(cfg.get("eval_t1_per_family", 3)),
    )


def _verify_and_record_parent(ws: Path, parent_ws: Path, *, verify_remote: bool) -> dict[str, Any]:
    """Hash-verify promoted parent (`v32` `G0 -> G1 -> G2`) on local & remote hosts with ZERO edits."""
    parent_eval = json.loads((parent_ws / "stage_b_eval_confirm.json").read_text(encoding="utf-8"))
    if parent_eval.get("decision") != "PROMOTE":
        raise rsr.RoutedSkillError("E_PARENT_NOT_PROMOTED", f"Parent {parent_ws} decision={parent_eval.get('decision')!r} != PROMOTE")
    parent_lb = json.loads((parent_ws / "blind_lockbox_receipt.json").read_text(encoding="utf-8"))
    if parent_lb.get("lockbox_verdict") != "WEIGHT_RSI_CONFIRMED":
        raise rsr.RoutedSkillError("E_PARENT_NOT_CONFIRMED", f"Parent {parent_ws} lockbox_verdict={parent_lb.get('lockbox_verdict')!r}")

    parent_cfg = json.loads((parent_ws / "run_config.json").read_text(encoding="utf-8"))
    parent_tag = str(parent_cfg.get("remote_tag", "routed_skill_v32"))
    parent_remote_adapters = f"/workspace/nemotron-rsi-work/{parent_tag}/adapters"

    r1_path = parent_ws / "skillbank_g1" / "router.json"
    r2_path = parent_ws / "skillbank_g2" / "router.json"
    r1 = rsr.UnsupervisedSkillRouter.load(r1_path)
    r2 = rsr.UnsupervisedSkillRouter.load(r2_path)
    r1_sha = _sha256_file(r1_path)
    r2_sha = _sha256_file(r2_path)

    (ws / "parent_skillbank" / "g1").mkdir(parents=True, exist_ok=True)
    (ws / "parent_skillbank" / "g2").mkdir(parents=True, exist_ok=True)
    r1.save(ws / "parent_skillbank" / "g1" / "router.json")
    r2.save(ws / "parent_skillbank" / "g2" / "router.json")

    remote_hashes: dict[str, dict[str, str]] = {}
    if verify_remote:
        for gen_label, adm, prefix in (("g1", r1.admitted_clusters, "g1_c"), ("g2", r2.admitted_clusters, "g2_c")):
            for c in adm:
                aname = f"{prefix}{c}"
                rpath = f"{parent_remote_adapters}/{gen_label}/{aname}/adapter_model.safetensors"
                sha_train = lfr._ssh(lfr.FORK_HOST, f"sha256sum {rpath} | awk '{{print $1}}'").strip()
                sha_eval = lfr._ssh(lfr.PARENT_HOST, f"sha256sum {rpath} | awk '{{print $1}}'").strip()
                if not sha_train or sha_train != sha_eval:
                    raise rsr.RoutedSkillError(
                        "E_PARENT_ADAPTER_HASH_MISMATCH",
                        f"Adapter {aname} SHA mismatch across hosts: train={sha_train!r} eval={sha_eval!r}",
                    )
                remote_hashes[aname] = {"remote_dir": f"{parent_remote_adapters}/{gen_label}/{aname}", "safetensors_sha256": sha_train}

    manifest = {
        "parent_ws": str(parent_ws),
        "parent_wave": str(parent_cfg.get("wave_name") or parent_cfg.get("wave") or "Nemotron-RoutedSkill-RSI-v32"),
        "parent_remote_tag": parent_tag,
        "parent_remote_adapters": parent_remote_adapters,
        "parent_decision": parent_eval["decision"],
        "parent_lockbox_verdict": parent_lb["lockbox_verdict"],
        "parent_verdict_digest_sha256": (parent_lb.get("aggregate_verdict") or {}).get("verdict_digest_sha256"),
        "r1_sha256": r1_sha,
        "r2_sha256": r2_sha,
        "r1_admitted_clusters": list(r1.admitted_clusters),
        "r2_admitted_clusters": list(r2.admitted_clusters),
        "remote_adapter_hashes": remote_hashes,
    }
    v2._write_json(ws / "parent_v32_manifest.json", manifest)
    return manifest


def cmd_prepare_corpus(args: argparse.Namespace) -> int:
    """Build 100% disjoint Tier-3 corpus, verify zero overlap with `v1..v32`, hash-verify `v32` parent, and run pre-GPU checks."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    parent_ws = Path(args.parent_ws).resolve()

    target_tier = str(getattr(args, "target_tier", "t3"))
    if target_tier not in t3.TARGET_TIER_FAMILIES:
        raise rsr.RoutedSkillError("E_INVALID_TARGET_TIER", f"Unsupported target_tier={target_tier!r}")
    target_fams = list(t3.TARGET_TIER_FAMILIES[target_tier][0])
    prior_manifests = _collect_all_prior_exclusion_manifests(args.exclude_manifest or (), parent_ws=parent_ws)
    cfg = {
        "wave_name": str(args.wave_name),
        "remote_tag": str(args.remote_tag),
        "parent_ws": str(parent_ws),
        "base_seed": int(args.base_seed),
        "target_tier": target_tier,
        "g3_per_family": int(args.g3_per_family),
        "cg3_per_family": int(args.cg3_per_family),
        "eval_t3_per_family": int(args.eval_t3_per_family),
        "eval_t2_per_family": int(args.eval_t2_per_family),
        "eval_t1_per_family": int(args.eval_t1_per_family),
        "repair_temp": float(args.repair_temp),
        "hot_lora_parent": bool(args.hot_lora_parent),
        "same_server_baseline": bool(args.same_server_baseline),
        "prior_manifests": prior_manifests,
        "tier3_families": target_fams,
        "unified_max_tokens": sst.SS_UNIFIED_MAX_TOKENS,
        "unified_enable_thinking": sst.SS_UNIFIED_ENABLE_THINKING,
    }
    v2._write_json(ws / "run_config.json", cfg)

    parent_manifest = _verify_and_record_parent(ws, parent_ws, verify_remote=not bool(args.skip_remote_parent_check))
    corpus = _load_corpus_for_ws(ws)

    # Parallelized pre-GPU positive-control (100% pass) & stub kill-control (0% pass) & router alignment (100%)
    all_coding = corpus.dev_search_g3 + corpus.dev_cluster_gate_g3 + corpus.eval_confirm_all + corpus.ret_coding_48
    t3_split = corpus.dev_search_g3 + corpus.eval_tier3
    with ThreadPoolExecutor(max_workers=8) as pool:
        pos_results = list(pool.map(lambda t: sst.verify_python_solution(t.reference_code, fn_name=t.fn_name, test_cases=t.test_cases).ok, all_coding))
        stub_results = list(pool.map(lambda t: sst.verify_python_solution(t.stub_code, fn_name=t.fn_name, test_cases=t.test_cases).ok, t3_split))
    pos_pass = sum(1 for ok in pos_results if ok)
    stub_pass = sum(1 for ok in stub_results if ok)
    if pos_pass != len(all_coding):
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Positive control failed: {pos_pass}/{len(all_coding)}")
    if stub_pass != 0:
        raise rsr.RoutedSkillError("VOID_RULE_SOLVABLE", f"Stub kill-control passed {stub_pass} Tier-3 tasks!")

    r2 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g2" / "router.json")
    t3_route_hits = sum(1 for t in t3_split if r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None)
    t3_total = len(t3_split)
    if t3_route_hits < int(0.95 * t3_total):
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Parent G2 router matched only {t3_route_hits}/{t3_total} Tier-3 tasks!")

    # Export data-lab lineage manifests using canonical sst.export_datalab_manifest
    sst.export_datalab_manifest(corpus.dev_search_g3, ws / "dev_search_g3_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(corpus.dev_cluster_gate_g3, ws / "dev_cgate_g3_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.eval_confirm_all, ws / "eval_confirm_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.ret_coding_48, ws / "ret_coding_manifest.jsonl", include_teacher_calls=False)

    summary = {
        "wave_name": cfg["wave_name"],
        "base_seed": cfg["base_seed"],
        "prior_manifests_count": len(prior_manifests),
        "prior_eval_excluded_count": corpus.prior_eval_excluded_count,
        "counts": {
            "dev_search_g3": len(corpus.dev_search_g3),
            "dev_cgate_g3": len(corpus.dev_cluster_gate_g3),
            "eval_tier3": len(corpus.eval_tier3),
            "eval_tier2": len(corpus.eval_tier2),
            "eval_tier1": len(corpus.eval_tier1),
            "eval_ood_16": len(corpus.eval_ood_16),
            "oof_chat_64": len(corpus.oof_chat_64),
            "ret_coding_48": len(corpus.ret_coding_48),
        },
        "pos_control_pass": f"{pos_pass}/{len(all_coding)}",
        "stub_kill_pass": f"{stub_pass}/{t3_total}",
        "parent_g2_router_match": f"{t3_route_hits}/{t3_total}",
        "parent_v32_manifest": parent_manifest,
    }
    v2._write_json(ws / "corpus_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_search_stage_c(args: argparse.Namespace) -> int:
    """Run Stage-C DEV self-play search on `DEV_SEARCH_G3_48` (`G2` parent vs matched cold `frozen_G0`), `teacher_calls = 0`."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    parent_manifest = json.loads((ws / "parent_v32_manifest.json").read_text(encoding="utf-8"))
    r2 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g2" / "router.json")
    eval_ep = v4._eval_endpoint(ws)

    g2_dirs = {
        f"g2_c{c}": f"{parent_manifest['parent_remote_adapters']}/g2/g2_c{c}"
        for c in r2.admitted_clusters
    }
    t0 = time.perf_counter()
    try:
        serve_rcpt = _serve_adapters_g3(ws, g2_dirs, base_model_dir=args.base_model_dir, max_loras=8)

        # 1. G2 parent self-play search on DEV_SEARCH_G3_48 (routed per task)
        def _gen_g2(prompt: str, temp: float, sd: int) -> sss.GenResponse:
            dec = r2.route(prompt)
            mid = BASE_MODEL_ID_DEFAULT if dec.adapter_name == "base_model" else dec.adapter_name
            return sss._vllm_generate(eval_ep, mid, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

        g2_res = sss.run_inner_search_loop(
            corpus.dev_search_g3,
            _gen_g2,
            max_repair_turns=int(args.repair_turns),
            repair_temp=float(args.repair_temp),
            model_arch="nemotron_moe_surgical",
            seed=20270201,
        )

        # 2. Matched cold frozen_G0 search on identical DEV_SEARCH_G3_48 (exact same seed for strict symmetry!)
        def _gen_g0(prompt: str, temp: float, sd: int) -> sss.GenResponse:
            return sss._vllm_generate(eval_ep, BASE_MODEL_ID_DEFAULT, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

        fr_res = sss.run_inner_search_loop(
            corpus.dev_search_g3,
            _gen_g0,
            max_repair_turns=int(args.repair_turns),
            repair_temp=float(args.repair_temp),
            model_arch="nemotron_moe_surgical",
            seed=20270201,
        )
    finally:
        if v4._use_hot_lora_parent(ws):
            vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)

    elapsed = round(time.perf_counter() - t0, 2)
    v2._track_budget(ws, pool="DEV", stage="search_stage_c", secs=elapsed)

    # Save verified trajectories (`recovered_misses` = SFT fixes, `g0_solved` = Turn-0 replay; strictly `teacher_calls = 0`)
    g2_fixes = list(g2_res["recovered_misses"])
    g2_turn0 = list(g2_res["g0_solved"])
    fr_fixes = list(fr_res["recovered_misses"])
    fr_turn0 = list(fr_res["g0_solved"])

    for fname, rows in (
        ("sft_verified_g3.jsonl", g2_fixes),
        ("in_domain_replay_g3.jsonl", g2_turn0),
        ("sft_verified_frozen_g3.jsonl", fr_fixes),
        ("in_domain_replay_frozen_g3.jsonl", fr_turn0),
    ):
        (ws / fname).write_text("\n".join(json.dumps(x, sort_keys=True) for x in rows) + ("\n" if rows else ""), encoding="utf-8")

    # Emit positive lineage files for data-lab audit
    g3_lin = [dict(r, generation="G3", teacher_calls=0) for r in (g2_fixes + g2_turn0)]
    fr_lin = [dict(r, generation="frozen_G0", teacher_calls=0) for r in (fr_fixes + fr_turn0)]
    (ws / "g3_positive_lineage.jsonl").write_text("\n".join(json.dumps(x, sort_keys=True) for x in g3_lin) + ("\n" if g3_lin else ""), encoding="utf-8")
    (ws / "frozen_g0_positive_lineage.jsonl").write_text("\n".join(json.dumps(x, sort_keys=True) for x in fr_lin) + ("\n" if fr_lin else ""), encoding="utf-8")

    pos_all_solved = bool(getattr(args, "stage_c_pos_all_solved", False))
    g3_pos_c = rss1._partition_rows_by_router(r2, g2_fixes)
    g3_rep_c = rss1._partition_rows_by_router(r2, g2_turn0)
    t3_per_c = len(corpus.dev_search_g3) // max(1, len(ALL_CIDS))
    eligible_cids = [
        c
        for c in r2.admitted_clusters
        if v4.stage_b_cluster_has_sufficient_fixes(
            n_fixes=len(g3_pos_c[c]),
            n_turn0=len(g3_rep_c[c]),
            n_total=t3_per_c,
            g1_admitted=True,
            pos_all_solved=pos_all_solved,
        )
    ]
    active_turn0_rate = sum(len(g3_rep_c[c]) for c in r2.admitted_clusters) / max(1, len(r2.admitted_clusters) * t3_per_c)
    hygiene_ok = (
        float(g2_res["trunc_rate"]) <= MAX_TRUNC_RATE
        and int(g2_res["raw_think_hits"]) == 0
        and float(fr_res["trunc_rate"]) <= MAX_TRUNC_RATE
        and int(fr_res["raw_think_hits"]) == 0
        and float(g2_res["distinct_ratio"]) >= v4.MIN_DISTINCT_RATIO
    )
    sat_ok = bool(hygiene_ok and active_turn0_rate <= MAX_G2_TIER3_TURN0_RATE and len(eligible_cids) >= MIN_UPGRADED_G3)

    rcpt = {
        "elapsed_secs": elapsed,
        "serve_receipt": serve_rcpt,
        "g2_search": {
            "turn0": g2_res["g0_solved_count"],
            "recovered": g2_res["recovered_misses_count"],
            "total": len(corpus.dev_search_g3),
            "active_turn0_rate": round(active_turn0_rate, 6),
            "trunc_rate": g2_res["trunc_rate"],
            "raw_think_hits": g2_res["raw_think_hits"],
            "distinct_ratio": g2_res["distinct_ratio"],
            "per_cluster_fixes": {str(c): len(g3_pos_c[c]) for c in ALL_CIDS},
            "per_cluster_turn0": {str(c): len(g3_rep_c[c]) for c in ALL_CIDS},
        },
        "frozen_g0_search": {
            "turn0": fr_res["g0_solved_count"],
            "recovered": fr_res["recovered_misses_count"],
            "total": len(corpus.dev_search_g3),
            "trunc_rate": fr_res["trunc_rate"],
            "raw_think_hits": fr_res["raw_think_hits"],
            "distinct_ratio": fr_res["distinct_ratio"],
        },
        "g3_eligible_cids": eligible_cids,
        "hygiene_ok": hygiene_ok,
        "g3_saturation_ok": sat_ok,
    }
    v2._write_json(ws / "stage_search_stage_c.json", rcpt)
    print(json.dumps(rcpt, indent=2), flush=True)
    return 0


def cmd_train_stage_c(args: argparse.Namespace) -> int:
    """Single-load train `g3_c*` (warm-started from `v32` `g2_c*`), cold `frozen_c*`, & cross-cluster deranged `placebo_c*`."""
    ws = Path(args.ws_dir).resolve()
    sc_search = json.loads((ws / "stage_search_stage_c.json").read_text(encoding="utf-8"))
    if not sc_search.get("g3_saturation_ok", False):
        raise rsr.RoutedSkillError("E_G2_TIER3_SATURATED", f"Refusing train_stage_c: {sc_search}")

    cfg = v4._load_run_cfg(ws)
    parent_ws = Path(cfg["parent_ws"])
    parent_manifest = json.loads((ws / "parent_v32_manifest.json").read_text(encoding="utf-8"))
    corpus = _load_corpus_for_ws(ws)
    r2 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g2" / "router.json")

    g1_pos = v2._load_jsonl(parent_ws / "sft_verified_g1.jsonl")
    g1_rep = v2._load_jsonl(parent_ws / "in_domain_replay_g1.jsonl")
    g2_pos = v2._load_jsonl(parent_ws / "sft_verified_g2.jsonl")
    g2_rep = v2._load_jsonl(parent_ws / "in_domain_replay_g2.jsonl")
    g3_pos = v2._load_jsonl(ws / "sft_verified_g3.jsonl")
    g3_rep = v2._load_jsonl(ws / "in_domain_replay_g3.jsonl")
    fr_pos = v2._load_jsonl(ws / "sft_verified_frozen_g3.jsonl")
    fr_rep = v2._load_jsonl(ws / "in_domain_replay_frozen_g3.jsonl")

    g1_pos_c = rss1._partition_rows_by_router(r2, g1_pos)
    g1_rep_c = rss1._partition_rows_by_router(r2, g1_rep)
    g2_pos_c = rss1._partition_rows_by_router(r2, g2_pos)
    g2_rep_c = rss1._partition_rows_by_router(r2, g2_rep)
    g3_pos_c = rss1._partition_rows_by_router(r2, g3_pos)
    g3_rep_c = rss1._partition_rows_by_router(r2, g3_rep)
    fr_pos_c = rss1._partition_rows_by_router(r2, fr_pos)
    fr_rep_c = rss1._partition_rows_by_router(r2, fr_rep)

    pos_all_solved = bool(getattr(args, "stage_c_pos_all_solved", False))
    g3_eligible_cids = [int(c) for c in sc_search["g3_eligible_cids"]]
    g3_eligible_set = set(g3_eligible_cids)

    t3_lookup = {t.task_id: t for t in corpus.dev_search_g3}
    pl_src_pos_c = {c: (list(g3_pos_c[c]) + list(g3_rep_c[c])) for c in ALL_CIDS} if pos_all_solved else g3_pos_c
    pl_src_rep_c = {c: [] for c in ALL_CIDS} if pos_all_solved else g3_rep_c
    pl_pos_c, pl_rep_c, pl_diag = v2.build_cross_cluster_deranged_placebo_rows(
        pos_by_c=pl_src_pos_c,
        rep_by_c=pl_src_rep_c,
        target_cids=ALL_CIDS,
        task_lookup=t3_lookup,
        active_cids=g3_eligible_cids,
    )
    v2._write_json(ws / "placebo_derangement_audit.json", pl_diag)

    rem_work, rem_adapters, _ = v4._remote_paths(ws)
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {rem_work}/sc_data {rem_adapters}/g3 {rem_adapters}/frozen {rem_adapters}/placebo")
    jobs: list[dict[str, Any]] = []
    warmstart_map: dict[str, Any] = {}

    for cid in r2.admitted_clusters:
        g2_init = f"{parent_manifest['parent_remote_adapters']}/g2/g2_c{cid}"
        warmstart_map[str(cid)] = {"init_from": g2_init, "g2_admitted": True}

        t2_pool = list(g2_pos_c[cid]) + list(g2_rep_c[cid][:4])
        t1_pool = list(g1_pos_c[cid]) + list(g1_rep_c[cid][:4])
        g3_sft_eff, g3_rep_eff, fr_sft_eff, fr_rep_eff, fr_eligible = plan_stage_c_cluster_data(
            g3_fixes=g3_pos_c[cid],
            g3_turn0=g3_rep_c[cid],
            fr_fixes=fr_pos_c[cid],
            fr_turn0=fr_rep_c[cid],
            t2_pool=t2_pool,
            t1_pool=t1_pool,
            replay_t2_ratio=int(args.replay_t2_ratio),
            replay_t1_ratio=int(args.replay_t1_ratio),
            pos_all_solved=pos_all_solved,
        )

        g3_elig = cid in g3_eligible_set
        for tag, p_rows, r_rows, max_st, job_lr, init_dir, out_sub, shuf, eligible in (
            (f"g3_c{cid}", g3_sft_eff, g3_rep_eff, int(args.g3_steps), float(args.g3_lr), g2_init, "g3", False, g3_elig),
            (f"frozen_c{cid}", fr_sft_eff, fr_rep_eff, int(args.frozen_steps), float(args.frozen_lr), None, "frozen", False, fr_eligible),
            (f"placebo_c{cid}", pl_pos_c[cid], pl_rep_c[cid], int(args.g3_steps), float(args.g3_lr), g2_init, "placebo", True, g3_elig and len(pl_pos_c[cid]) >= 2),
        ):
            pl = ws / f"{tag}_pos.jsonl"
            rl = ws / f"{tag}_rep.jsonl"
            pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in p_rows) + ("\n" if p_rows else ""), encoding="utf-8")
            rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in r_rows) + ("\n" if r_rows else ""), encoding="utf-8")
            lfr._rsync_to(pl, lfr.FORK_HOST, f"{rem_work}/sc_data/{tag}_pos.jsonl")
            lfr._rsync_to(rl, lfr.FORK_HOST, f"{rem_work}/sc_data/{tag}_rep.jsonl")
            if eligible:
                jobs.append(
                    {
                        "adapter_name": tag,
                        "out_adapter_dir": f"{rem_adapters}/{out_sub}/{tag}",
                        "init_adapter_dir": init_dir,
                        "sft_jsonl": f"{rem_work}/sc_data/{tag}_pos.jsonl",
                        "replay_jsonl": f"{rem_work}/sc_data/{tag}_rep.jsonl",
                        "max_steps": max_st,
                        "learning_rate": job_lr,
                        "placebo_shuffled": shuf,
                        "preserve_replay_order": not shuf,
                        "seed": 20270213 + cid * 131 + (7 if shuf else 0),
                    }
                )

    (ws / "skillbank_g3").mkdir(parents=True, exist_ok=True)
    v2._write_json(ws / "skillbank_g3" / "warmstart_map.json", warmstart_map)
    t0 = time.perf_counter()
    rcpt = v4._run_remote_trainer_v4(
        ws,
        tag="StageC",
        manifest={
            "base_model_dir": args.base_model_dir,
            "out_receipt": f"{rem_work}/train_StageC_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.g3_lr),
            "kl_beta": float(args.kl_beta),
            "grad_accum": max(1, int(args.grad_accum)),
            "max_seq_len": v4.TRAINER_MAX_SEQ_LEN,
            "fail_on_truncate": True,
            "max_epochs": 2.0,
            "jobs": jobs,
        },
        ssh_timeout_s=7200,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    v2._track_budget(ws, pool="DEV", stage="train_stage_c", secs=elapsed)
    print(json.dumps({"jobs_count": len(jobs), "elapsed_secs": elapsed, "mean_secs_per_step": rcpt.get("mean_secs_per_step")}, indent=2), flush=True)
    return 0


def cmd_eval_stage_c(args: argparse.Namespace) -> int:
    """Gate `g3_c*` & `frozen_c*` on `DEV_CGATE_G3_16`, then run bit-exact `B = 1` 7-arm `EVAL_CONFIRM`."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    parent_manifest = json.loads((ws / "parent_v32_manifest.json").read_text(encoding="utf-8"))
    sc_rcpt = json.loads((ws / "train_StageC_receipt.json").read_text(encoding="utf-8"))
    pl_audit = json.loads((ws / "placebo_derangement_audit.json").read_text(encoding="utf-8"))

    r1 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g1" / "router.json")
    r2 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g2" / "router.json")

    trained_dirs = {j["adapter_name"]: j["adapter_dir"] for j in sc_rcpt["jobs"] if not j.get("skipped")}
    parent_adm_root = parent_manifest["parent_remote_adapters"]
    g1_dirs = {f"g1_c{c}": f"{parent_adm_root}/g1/g1_c{c}" for c in r1.admitted_clusters}
    g2_dirs = {f"g2_c{c}": f"{parent_adm_root}/g2/g2_c{c}" for c in r2.admitted_clusters}

    t_dev0 = time.perf_counter()
    eval_ep = v4._eval_endpoint(ws)
    same_srv = bool(v4._load_run_cfg(ws).get("same_server_baseline", True))
    try:
        serve_rcpt = _serve_adapters_g3(ws, trained_dirs | g1_dirs | g2_dirs, base_model_dir=args.base_model_dir, max_loras=16)

        g0_cg3 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g3, router=None, max_workers=8)
        g2_cg3 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g3, router=r2, max_workers=8)
        g0_ok = g0_cg3["ok"]
        g2_ok = g2_cg3["ok"]

        g3_cand_names = {c: f"g3_c{c}" for c in r2.admitted_clusters if f"g3_c{c}" in trained_dirs}
        r_g3_cand = r2.with_admitted(admitted_clusters=list(g3_cand_names.keys()), adapter_names=g3_cand_names)
        g3_cg3 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g3, router=r_g3_cand, max_workers=8)

        g3_final_adm: list[int] = []
        g3_final_names: dict[int, str] = {}
        g3_strictly_upgraded: list[int] = []
        det_g3: dict[str, Any] = {}
        for c in ALL_CIDS:
            idxs = [i for i, rc in enumerate(g3_cg3["routed_clusters"]) if rc == c]
            kn = f"g3_c{c}"
            fallback_nm = f"g2_c{c}" if c in r2.admitted_clusters else "base_model"
            if kn not in trained_dirs or len(idxs) < v4.MIN_CLUSTER_GATE_ROUTED:
                if fallback_nm != "base_model":
                    g3_final_adm.append(c)
                    g3_final_names[c] = fallback_nm
                det_g3[str(c)] = {"routed_n": len(idxs), "upgraded": False, "selected": fallback_nm}
                continue
            w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [g3_cg3["ok"][i] for i in idxs])
            w2, l2, net2 = sss.paired_discordant_counts([g2_ok[i] for i in idxs], [g3_cg3["ok"][i] for i in idxs])
            upgraded = (net0 >= 0) and (net2 >= 0)
            if upgraded:
                g3_final_adm.append(c)
                g3_final_names[c] = kn
                g3_strictly_upgraded.append(c)
            elif fallback_nm != "base_model":
                g3_final_adm.append(c)
                g3_final_names[c] = fallback_nm
            det_g3[str(c)] = {
                "routed_n": len(idxs),
                "wins_vs_g0": w0,
                "losses_vs_g0": l0,
                "net_vs_g0": net0,
                "wins_vs_g2": w2,
                "losses_vs_g2": l2,
                "net_vs_g2": net2,
                "upgraded": upgraded,
                "selected": kn if upgraded else fallback_nm,
            }
        r_g3 = r2.with_admitted(admitted_clusters=g3_final_adm, adapter_names=g3_final_names)

        fr_cand_names = {c: f"frozen_c{c}" for c in r2.admitted_clusters if f"frozen_c{c}" in trained_dirs}
        r_fr_cand = r2.with_admitted(admitted_clusters=list(fr_cand_names.keys()), adapter_names=fr_cand_names)
        fr_cg3 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g3, router=r_fr_cand, max_workers=8)
        fr_final_adm: list[int] = []
        fr_final_names: dict[int, str] = {}
        det_fr: dict[str, Any] = {}
        for c in ALL_CIDS:
            idxs = [i for i, rc in enumerate(fr_cg3["routed_clusters"]) if rc == c]
            kn = f"frozen_c{c}"
            if kn not in trained_dirs or len(idxs) < v4.MIN_CLUSTER_GATE_ROUTED:
                det_fr[str(c)] = {"routed_n": len(idxs), "admitted": False, "selected": "base_model"}
                continue
            w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [fr_cg3["ok"][i] for i in idxs])
            ok = net0 >= 0
            if ok:
                fr_final_adm.append(c)
                fr_final_names[c] = kn
            det_fr[str(c)] = {"routed_n": len(idxs), "wins_vs_g0": w0, "losses_vs_g0": l0, "net_vs_g0": net0, "admitted": ok, "selected": kn if ok else "base_model"}
        r_fr = r2.with_admitted(admitted_clusters=fr_final_adm, adapter_names=fr_final_names)

        v2._track_budget(ws, pool="DEV", stage="gate_stage_c", secs=time.perf_counter() - t_dev0)

        if len(g3_strictly_upgraded) < MIN_UPGRADED_G3:
            if v4._use_hot_lora_parent(ws):
                vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)
            v2._write_json(
                ws / "stage_c_gate_stop_dev.json",
                {"decision": "STOP_DEV", "g3_strictly_upgraded": g3_strictly_upgraded, "cluster_gate_g3": det_g3, "cluster_gate_frozen": det_fr},
            )
            print("STOP_DEV", flush=True)
            return 0

        pl_names: dict[int, str] = {}
        for c in g3_final_adm:
            if c in g3_strictly_upgraded:
                pk = f"placebo_c{c}"
                if pk not in trained_dirs:
                    raise rsr.RoutedSkillError("VOID_PLACEBO_DEGENERATE", f"Missing trained {pk} for upgraded cluster {c}")
                pl_names[c] = pk
            else:
                pl_names[c] = g3_final_names[c]
        r_pl_shuf = r2.with_admitted(admitted_clusters=g3_final_adm, adapter_names=pl_names)

        r_g3.save(ws / "skillbank_g3" / "router.json")
        (ws / "skillbank_frozen").mkdir(parents=True, exist_ok=True)
        (ws / "skillbank_placebo_shuffled").mkdir(parents=True, exist_ok=True)
        r_fr.save(ws / "skillbank_frozen" / "router.json")
        r_pl_shuf.save(ws / "skillbank_placebo_shuffled" / "router.json")

        dev_secs_now, _ = v2._get_budget(ws)
        if dev_secs_now > DEV_BUDGET_CAP_SECS:
            raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"DEV budget {dev_secs_now:.1f}s > {DEV_BUDGET_CAP_SECS}s!")

        # 2. Bit-exact B=1 EVAL_CONFIRM across 7 arms (base-model-only dedup, every LoRA live)
        t_val0 = time.perf_counter()
        arm_specs_7: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
            ("G0_raw", None, False),
            ("G1", r1, False),
            ("G2", r2, False),
            ("G3", r_g3, False),
            ("frozen_G0", r_fr, False),
            ("placebo_wrong_route", r_g3, True),
            ("placebo_shuffled", r_pl_shuf, False),
        )
        eval_t3: dict[str, Any] = {}
        eval_t2: dict[str, Any] = {}
        eval_t1: dict[str, Any] = {}
        eval_ood: dict[str, Any] = {}
        t3_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}
        t2_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}
        t1_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}

        for arm_name, rtr, cyc in arm_specs_7:
            if arm_name == "G0_raw" or not same_srv or rtr is None:
                eval_t3[arm_name] = v2._eval_split_routed_v2(
                    eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier3, router=rtr, cyclic_shift_admitted=cyc, max_workers=1, seed=20270214,
                )
                if arm_name in ("G0_raw", "G2", "G3"):
                    eval_t2[arm_name] = v2._eval_split_routed_v2(
                        eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier2, router=rtr, cyclic_shift_admitted=cyc, max_workers=1, seed=20270215,
                    )
                if arm_name in ("G0_raw", "G1", "G3"):
                    eval_t1[arm_name] = v2._eval_split_routed_v2(
                        eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier1, router=rtr, cyclic_shift_admitted=cyc, max_workers=1, seed=20270216,
                    )
            else:
                eval_t3[arm_name] = v4._eval_split_routed_dedup_b1(
                    eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier3, router=rtr, cyclic_shift_admitted=cyc, seed=20270214,
                    g0_base_eval=eval_t3["G0_raw"], probe_max=2, label=f"eval_t3:{arm_name}", eval_cache=t3_cache,
                )
                if arm_name in ("G2", "G3"):
                    eval_t2[arm_name] = v4._eval_split_routed_dedup_b1(
                        eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier2, router=rtr, cyclic_shift_admitted=cyc, seed=20270215,
                        g0_base_eval=eval_t2["G0_raw"], probe_max=2, label=f"eval_t2:{arm_name}", eval_cache=t2_cache,
                    )
                if arm_name in ("G1", "G3"):
                    eval_t1[arm_name] = v4._eval_split_routed_dedup_b1(
                        eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_tier1, router=rtr, cyclic_shift_admitted=cyc, seed=20270216,
                        g0_base_eval=eval_t1["G0_raw"], probe_max=2, label=f"eval_t1:{arm_name}", eval_cache=t1_cache,
                    )

        # Unrouted OOD, Chat, and Coding guards (fail-closed B=1 parity proof + B=8 tail when 0 routed)
        ood_routed = sum(1 for t in corpus.eval_ood_16 if r_g3.route(t.format_prompt()).cluster_id is not None)
        if same_srv and ood_routed == 0:
            h0 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_16[:4], router=None, max_workers=1, seed=20270217)
            hp = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_16[:4], router=r_g3, max_workers=1, seed=20270217)
            if list(hp["ok"]) != list(h0["ok"]) or list(hp["trunc_flags"]) != list(h0["trunc_flags"]) or list(hp["think_counts"]) != list(h0["think_counts"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 eval_ood parity mismatch!")
            tl = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_16[4:], router=None, max_workers=8, seed=20270218)
            o_ok = list(h0["ok"]) + list(tl["ok"])
            o_tr = list(h0["trunc_flags"]) + list(tl["trunc_flags"])
            o_th = list(h0["think_counts"]) + list(tl["think_counts"])
            ood_rec = {"total": len(corpus.eval_ood_16), "passed": sum(o_ok), "pass_rate": round(sum(o_ok) / max(1, len(o_ok)), 6), "ok": o_ok, "routed_count": 0, "routed_rate": 0.0, "parity_probe_unrouted_n": 4, "trunc_rate": round(sum(1 for x in o_tr if x) / max(1, len(o_tr)), 6), "raw_think_hits": sum(o_th), "trunc_flags": o_tr, "think_counts": o_th}
            eval_ood["G0_raw"] = dict(ood_rec)
            eval_ood["G3"] = dict(ood_rec)
        else:
            eval_ood["G0_raw"] = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_16, router=None, max_workers=1, seed=20270217)
            eval_ood["G3"] = v4._eval_split_routed_dedup_b1(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_16, router=r_g3, cyclic_shift_admitted=False, seed=20270217, g0_base_eval=eval_ood["G0_raw"], probe_max=2, label="eval_ood:G3")

        chat_routed = sum(1 for t in corpus.oof_chat_64 if r_g3.route(t.prompt).cluster_id is not None)
        if same_srv and chat_routed == 0:
            ch0 = rss1._eval_chat_routed(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64[:4], router=None, max_workers=1)
            chp = rss1._eval_chat_routed(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64[:4], router=r_g3, max_workers=1)
            if list(chp["ok"]) != list(ch0["ok"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 chat parity mismatch!")
            cht = rss1._eval_chat_routed(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64[4:], router=None, max_workers=8)
            g0_chat_ok = list(ch0["ok"]) + list(cht["ok"])
            g3_chat_rec = {"total": len(corpus.oof_chat_64), "passed": sum(g0_chat_ok), "ok": g0_chat_ok, "routed_count": 0, "routed_rate": 0.0, "parity_probe_n": 4, "trunc_rate": round((round(ch0["trunc_rate"] * ch0["total"]) + round(cht["trunc_rate"] * cht["total"])) / max(1, len(corpus.oof_chat_64)), 6), "raw_think_hits": int(ch0["raw_think_hits"]) + int(cht["raw_think_hits"])}
        else:
            g0_chat_ev = rss1._eval_chat_routed(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=None, max_workers=1)
            g0_chat_ok = g0_chat_ev["ok"]
            g3_chat_rec = rss1._eval_chat_routed(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r_g3, max_workers=1)

        ret_routed = sum(1 for t in corpus.ret_coding_48 if r_g3.route(t.format_prompt()).cluster_id is not None)
        if same_srv and ret_routed == 0:
            rh0 = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48[:4], router=None, max_workers=1)
            rhp = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48[:4], router=r_g3, max_workers=1)
            if list(rhp["ok"]) != list(rh0["ok"]) or list(rhp["trunc_flags"]) != list(rh0["trunc_flags"]) or list(rhp["think_counts"]) != list(rh0["think_counts"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 ret_coding parity mismatch!")
            rht = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48[4:], router=None, max_workers=8)
            g0_ret_ok = list(rh0["ok"]) + list(rht["ok"])
            r_tr = list(rh0["trunc_flags"]) + list(rht["trunc_flags"])
            r_th = list(rh0["think_counts"]) + list(rht["think_counts"])
            g3_ret_rec = {"total": len(corpus.ret_coding_48), "passed": sum(g0_ret_ok), "pass_rate": round(sum(g0_ret_ok) / max(1, len(g0_ret_ok)), 6), "ok": g0_ret_ok, "routed_count": 0, "routed_rate": 0.0, "parity_probe_n": 4, "trunc_rate": round(sum(1 for x in r_tr if x) / max(1, len(r_tr)), 6), "raw_think_hits": sum(r_th)}
        else:
            g0_ret_ev = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=None, max_workers=1)
            g0_ret_ok = g0_ret_ev["ok"]
            g3_ret_rec = v2._eval_split_routed_v2(eval_ep, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r_g3, max_workers=1)

        val_secs = round(time.perf_counter() - t_val0, 2)
        v2._track_budget(ws, pool="VAL", stage="eval_stage_c", secs=val_secs)

        in_tasks = corpus.eval_tier3 + corpus.eval_tier2 + corpus.eval_tier1
        pre_in_routed = sum(1 for t in in_tasks if r_g3.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None) / max(1, len(in_tasks))

        arm_trunc_rates: dict[str, float] = {}
        arm_think_hits: dict[str, int] = {}
        for a, _, _ in arm_specs_7:
            t_num = (
                round(eval_t3[a]["trunc_rate"] * eval_t3[a]["total"])
                + (round(eval_t2[a]["trunc_rate"] * eval_t2[a]["total"]) if a in eval_t2 else 0)
                + (round(eval_t1[a]["trunc_rate"] * eval_t1[a]["total"]) if a in eval_t1 else 0)
                + (round(eval_ood[a]["trunc_rate"] * eval_ood[a]["total"]) if a in eval_ood else 0)
            )
            t_den = (
                eval_t3[a]["total"]
                + (eval_t2[a]["total"] if a in eval_t2 else 0)
                + (eval_t1[a]["total"] if a in eval_t1 else 0)
                + (eval_ood[a]["total"] if a in eval_ood else 0)
            )
            th_sum = (
                int(eval_t3[a]["raw_think_hits"])
                + (int(eval_t2[a]["raw_think_hits"]) if a in eval_t2 else 0)
                + (int(eval_t1[a]["raw_think_hits"]) if a in eval_t1 else 0)
                + (int(eval_ood[a]["raw_think_hits"]) if a in eval_ood else 0)
            )
            if a == "G3":
                t_num += round(g3_chat_rec["trunc_rate"] * g3_chat_rec["total"]) + round(g3_ret_rec["trunc_rate"] * g3_ret_rec["total"])
                t_den += g3_chat_rec["total"] + g3_ret_rec["total"]
                th_sum += int(g3_chat_rec["raw_think_hits"]) + int(g3_ret_rec["raw_think_hits"])
            arm_trunc_rates[a] = t_num / max(1, t_den)
            arm_think_hits[a] = th_sum

        decision, details = evaluate_g3_confirm_gate(
            arm_tier3_ok={a: eval_t3[a]["ok"] for a, _, _ in arm_specs_7},
            arm_tier2_ok={a: eval_t2[a]["ok"] for a in eval_t2},
            arm_tier1_ok={a: eval_t1[a]["ok"] for a in eval_t1},
            arm_ood_ok={a: eval_ood[a]["ok"] for a in eval_ood},
            g0_chat_ok=g0_chat_ok,
            g3_chat_ok=g3_chat_rec["ok"],
            g0_ret_ok=g0_ret_ok,
            g3_ret_ok=g3_ret_rec["ok"],
            arm_trunc_rates=arm_trunc_rates,
            arm_think_hits=arm_think_hits,
            in_family_routed_rate=pre_in_routed,
            g3_admitted_clusters=r_g3.admitted_clusters,
            g3_strictly_upgraded_clusters=g3_strictly_upgraded,
            placebo_shuffled_exec_pass_rate=float(pl_audit["exec_pass_rate"]),
        )
        v2._write_json(
            ws / "stage_c_eval_confirm.json",
            details
            | {
                "b_eval_used": 1,
                "cluster_gate_g3": det_g3,
                "cluster_gate_frozen": det_fr,
                "frozen_admitted": fr_final_adm,
                "eval_tier3": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t3.items()},
                "eval_tier2": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t2.items()},
                "eval_tier1": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t1.items()},
                "eval_ood_16": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_ood.items()},
                "g3_chat_64_b1": {k: v for k, v in g3_chat_rec.items() if k != "ok"},
                "g3_ret_48_b1": {k: v for k, v in g3_ret_rec.items() if k != "ok"},
                "serve_receipt": serve_rcpt,
                "val_worker_secs": val_secs,
            },
        )
        print(json.dumps(details, indent=2), flush=True)
        if decision != "PROMOTE" and v4._use_hot_lora_parent(ws):
            vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)
        print(decision, flush=True)
        return 0
    except Exception:
        if v4._use_hot_lora_parent(ws):
            vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)
        raise


def cmd_blind_lockbox(args: argparse.Namespace) -> int:
    """Invoke independent single-use blind `environment-lab` `python-algo-t3` lockbox at bit-exact `B = 1` across 6 arms."""
    ws = Path(args.ws_dir).resolve()
    eval_sc = json.loads((ws / "stage_c_eval_confirm.json").read_text(encoding="utf-8"))
    if eval_sc.get("decision") != "PROMOTE":
        raise rsr.RoutedSkillError("E_LOCKBOX_GATE_CLOSED", f"Refusing lockbox spend because eval decision={eval_sc.get('decision')!r} != 'PROMOTE'")

    cohorts = int(args.cohorts) if getattr(args, "cohorts", None) else LOCKBOX_BASE_COHORTS
    lockbox_reserve = lockbox_reserve_secs_for_cohorts(cohorts)
    _, val_secs_now = v2._get_budget(ws)
    if val_secs_now + lockbox_reserve > VAL_BUDGET_CAP_SECS:
        raise rsr.RoutedSkillError(
            "VOID_BUDGET_EXCEEDED",
            f"VAL budget {val_secs_now:.1f}s + {lockbox_reserve:.1f}s ({cohorts} cohorts) > {VAL_BUDGET_CAP_SECS}s",
        )

    envlab_bin = Path(args.envlab_bin)
    lockbox_prefix = str(getattr(args, "lockbox_prefix", "python-algo-t3"))
    lockbox_dir = ws / "blind_lockbox"
    tag = str(v4._load_run_cfg(ws).get("remote_tag", "routed_skill_v33_g3")).replace("_", "-")
    lockbox_id = f"{tag}-{int(time.time())}"
    _pub_file, public_tasks = sss.seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        subcommand_prefix=lockbox_prefix,
        cohorts=cohorts,
    )
    r2 = rsr.UnsupervisedSkillRouter.load(ws / "parent_skillbank" / "g2" / "router.json")
    r3 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g3" / "router.json")
    r_fr = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_placebo_shuffled" / "router.json")

    t0 = time.perf_counter()
    eval_ep = v4._eval_endpoint(ws)
    same_srv = bool(v4._load_run_cfg(ws).get("same_server_baseline", True))
    parent_manifest = json.loads((ws / "parent_v32_manifest.json").read_text(encoding="utf-8"))
    sc_rcpt = json.loads((ws / "train_StageC_receipt.json").read_text(encoding="utf-8"))
    trained_dirs = {j["adapter_name"]: j["adapter_dir"] for j in sc_rcpt["jobs"] if not j.get("skipped")}
    parent_adm_root = parent_manifest["parent_remote_adapters"]
    g2_dirs = {f"g2_c{c}": f"{parent_adm_root}/g2/g2_c{c}" for c in r2.admitted_clusters}

    # 6 arms (`162` live calls at `--cohorts 8`, exact empirical `v32` budget parity ~2,520s; `G1` verified on EVAL_TIER3_32)
    arm_specs: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G2", r2, False),
        ("G3", r3, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r3, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    prompts = [v4.format_envlab_lockbox_prompt(t) for t in public_tasks]
    arm_codes: dict[str, dict[str, str]] = {}
    arm_route_counts: dict[str, dict[str, int]] = {}
    arm_trunc: dict[str, float] = {}
    arm_think: dict[str, int] = {}
    lb_cache: dict[tuple[str, int], sss.GenResponse] = {}

    try:
        _serve_adapters_g3(ws, trained_dirs | g2_dirs, base_model_dir=BASE_MODEL_DIR_DEFAULT, max_loras=16)

        for arm_name, rtr, cyc in arm_specs:
            decs = [
                rtr.route(p, cyclic_shift_admitted=cyc)
                if rtr is not None
                else rsr.RouteDecision(None, 0.0, (), "base_model")
                for p in prompts
            ]
            mids = [BASE_MODEL_ID_DEFAULT if d.adapter_name == "base_model" else d.adapter_name for d in decs]
            if arm_name == "G0_raw" or not same_srv or not lb_cache:
                resps = [
                    sss._vllm_generate(eval_ep, mids[i], prompts[i], temperature=0.0, seed=20270217 + i, model_arch="nemotron_moe_surgical")
                    for i in range(len(prompts))
                ]
                if same_srv:
                    for i, r in enumerate(resps):
                        if mids[i] == BASE_MODEL_ID_DEFAULT:
                            lb_cache[(BASE_MODEL_ID_DEFAULT, i)] = r
                parity_probes = 0
                cached_reused = 0
            else:
                cached_idxs = [i for i in range(len(prompts)) if mids[i] == BASE_MODEL_ID_DEFAULT and (BASE_MODEL_ID_DEFAULT, i) in lb_cache]
                cached_set = set(cached_idxs)
                uncached_idxs = [i for i in range(len(prompts)) if i not in cached_set]
                probe_idxs = cached_idxs[:2]
                probe_set = set(probe_idxs)
                eval_set = set(uncached_idxs) | probe_set
                resps = [lb_cache[(BASE_MODEL_ID_DEFAULT, i)] if i in cached_set else None for i in range(len(prompts))]  # type: ignore[misc]
                for i in sorted(eval_set):
                    r = sss._vllm_generate(eval_ep, mids[i], prompts[i], temperature=0.0, seed=20270217 + i, model_arch="nemotron_moe_surgical")
                    if i in probe_set and r.text != lb_cache[(BASE_MODEL_ID_DEFAULT, i)].text:
                        raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", f"Lockbox cached B=1 parity mismatch on arm={arm_name} idx={i}")
                    if mids[i] == BASE_MODEL_ID_DEFAULT:
                        lb_cache[(BASE_MODEL_ID_DEFAULT, i)] = r
                    resps[i] = r
                parity_probes = len(probe_idxs)
                cached_reused = len(cached_idxs) - len(probe_idxs)
            arm_codes[arm_name] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, resps)}
            arm_trunc[arm_name] = round(sum(1 for r in resps if r.finish_reason == "length") / max(1, len(resps)), 6)
            arm_think[arm_name] = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch="nemotron_moe_surgical") for r in resps)
            arm_route_counts[arm_name] = {
                "routed_lora": sum(1 for d in decs if d.cluster_id is not None),
                "base_model": sum(1 for d in decs if d.cluster_id is None),
                "parity_probes": parity_probes,
                "cached_reused": cached_reused,
            }

        elapsed = round(time.perf_counter() - t0, 2)
        v2._track_budget(ws, pool="VAL", stage="blind_lockbox", secs=elapsed)
        _, val_secs_after = v2._get_budget(ws)
        if val_secs_after > VAL_BUDGET_CAP_SECS:
            raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"Post-lockbox VAL budget {val_secs_after:.1f}s > {VAL_BUDGET_CAP_SECS}s cap!")

        sub_payload = sss.build_envlab_python_algo_submission(
            lockbox_id=lockbox_id,
            public_tasks=public_tasks,
            arm_codes=arm_codes,
        )
        sub_path = lockbox_dir / "submission.json"
        v2._write_json(sub_path, sub_payload)
        lb_rcpt = sss.grade_envlab_lockbox_with_replay_check(
            envlab_bin=envlab_bin,
            lockbox_dir=lockbox_dir,
            lockbox_id=lockbox_id,
            submission_path=sub_path,
            subcommand_prefix=lockbox_prefix,
        )
        lb_verdict, lb_summary = evaluate_g3_lockbox_from_envlab_receipt(
            lb_rcpt,
            arm_trunc_rates=arm_trunc,
            arm_think_hits=arm_think,
        )
        v2._write_json(
            ws / "blind_lockbox_receipt.json",
            lb_rcpt
            | {
                "lockbox_verdict": lb_verdict,
                "lockbox_evaluation": lb_summary,
                "b_eval_used": 1,
                "cohorts_used": cohorts,
                "arm_route_counts": arm_route_counts,
                "arm_trunc_rates": arm_trunc,
                "arm_think_hits": arm_think,
                "val_worker_secs": elapsed,
                "val_total_secs": val_secs_after,
            },
        )
        print(json.dumps(lb_summary, indent=2), flush=True)
    finally:
        if v4._use_hot_lora_parent(ws):
            vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    if v4._use_hot_lora_parent(ws):
        vhl.hot_swap_lora_adapters(PARENT_ENDPOINT_DEFAULT, {}, base_model_id=BASE_MODEL_ID_DEFAULT, unload_stale=True)
    dev_s, val_s = v2._get_budget(ws)
    rec = {"verdict": "HOLD_STAY_DEV", "dev_worker_secs": dev_s, "val_worker_secs": val_s, "blind_lockbox_calls": 0}
    v2._write_json(ws / "dev_hold_seal.json", rec)
    print(json.dumps(rec, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Nemotron-RoutedSkill-RSI-v33-G3 Stage-C (G2 -> G3) stage runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare-corpus")
    sp.add_argument("--ws-dir", required=True)
    sp.add_argument("--parent-ws", required=True)
    sp.add_argument("--base-seed", type=int, default=2027020100)
    sp.add_argument("--wave-name", default="Nemotron-RoutedSkill-RSI-v33-G3")
    sp.add_argument("--remote-tag", default="routed_skill_v33_g3")
    sp.add_argument("--target-tier", choices=("t3", "t4"), default="t3")
    sp.add_argument("--g3-per-family", type=int, default=12)
    sp.add_argument("--cg3-per-family", type=int, default=4)
    sp.add_argument("--eval-t3-per-family", type=int, default=8)
    sp.add_argument("--eval-t2-per-family", type=int, default=3)
    sp.add_argument("--eval-t1-per-family", type=int, default=3)
    sp.add_argument("--repair-temp", type=float, default=1.25)
    sp.add_argument("--hot-lora-parent", action="store_true")
    sp.add_argument("--same-server-baseline", action="store_true")
    sp.add_argument("--skip-remote-parent-check", action="store_true")
    sp.add_argument("--exclude-manifest", action="append", default=[])
    sp.set_defaults(func=cmd_prepare_corpus)

    sp = sub.add_parser("search-stage-c")
    sp.add_argument("--ws-dir", required=True)
    sp.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    sp.add_argument("--repair-turns", type=int, default=3)
    sp.add_argument("--repair-temp", type=float, default=1.25)
    sp.add_argument("--stage-c-pos-all-solved", action="store_true")
    sp.set_defaults(func=cmd_search_stage_c)

    sp = sub.add_parser("train-stage-c")
    sp.add_argument("--ws-dir", required=True)
    sp.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    sp.add_argument("--lora-rank", type=int, default=16)
    sp.add_argument("--lora-alpha", type=float, default=32.0)
    sp.add_argument("--g3-steps", type=int, default=5)
    sp.add_argument("--g3-lr", type=float, default=2.4e-4)
    sp.add_argument("--frozen-steps", type=int, default=7)
    sp.add_argument("--frozen-lr", type=float, default=2.6e-4)
    sp.add_argument("--grad-accum", type=int, default=2)
    sp.add_argument("--kl-beta", type=float, default=0.08)
    sp.add_argument("--replay-t2-ratio", type=int, default=2)
    sp.add_argument("--replay-t1-ratio", type=int, default=1)
    sp.add_argument("--stage-c-pos-all-solved", action="store_true")
    sp.set_defaults(func=cmd_train_stage_c)

    sp = sub.add_parser("eval-stage-c")
    sp.add_argument("--ws-dir", required=True)
    sp.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    sp.set_defaults(func=cmd_eval_stage_c)

    sp = sub.add_parser("blind-lockbox")
    sp.add_argument("--ws-dir", required=True)
    sp.add_argument("--envlab-bin", required=True)
    sp.add_argument("--lockbox-prefix", default="python-algo-t3")
    sp.add_argument("--cohorts", type=int, default=8)
    sp.set_defaults(func=cmd_blind_lockbox)

    sp = sub.add_parser("dev-hold-seal")
    sp.add_argument("--ws-dir", required=True)
    sp.set_defaults(func=cmd_dev_hold_seal)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
