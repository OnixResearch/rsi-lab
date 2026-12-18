"""Lattice-Driven Stage Runner for `Nemotron-RoutedSkill-RSI-v1` (Per-Cluster Routed PEFT LoRA SkillBank RSI).

Implements all preregistered stages (`docs/prereg/nemotron-routed-skill-rsi-v1.md` v2, `830a2eef`,
dual STAGE0_APPROVE #570/#571):
  prepare-corpus -> data-lab -> smoke-gpu -> baseline -> search-g1 -> train-g1 -> gate-g1
  -> [STOP_DEV: dev-hold-seal]
  -> [CONTINUE: search-stage-b -> data-lab -> train-stage-b -> eval-stage-b -> decision-lockbox -> blind-lockbox]
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import os
import random
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import live_fork_rsi_runner as lfr  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_trainer as rst  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402

RS_CORE_FAMILIES: tuple[str, ...] = (
    "ss_bv64_bitpack_merge_lanes",
    "ss_py_parity_shortest_path",
    "ss_bv64_hamming_clique_dp",
    "ss_py_dp_forbid_run",
)
RS_DEV_OOD_PROXY_FAMILIES: tuple[str, ...] = (
    "ss_py_sliding_subarray_mod",
    "ss_py_budgeted_dag_paths",
)
RS_EVAL_OOD_FAMILIES: tuple[str, ...] = (
    "ss_oof_py_minmax_partition_k",
    "ss_oof_bv64_gray_window_opt",
)

BASE_MODEL_DIR_DEFAULT = os.environ.get(
    "RSI_BASE_MODEL_DIR", f"{lfr.MODELS_ROOT}/nemotron-3.5-lightning-30b-a3b-bf16"
)
BASE_MODEL_ID_DEFAULT = "nemotron-3.5-lightning-30b-a3b-bf16"
PARENT_ENDPOINT_DEFAULT = lfr.PARENT_URL
FORK_ENDPOINT_DEFAULT = lfr.FORK_URL
REMOTE_WORK_RS = f"{lfr.REMOTE_HOME}/nemotron-rsi-work/routed_skill"
REMOTE_ADAPTERS_ROOT = f"{REMOTE_WORK_RS}/adapters"

MAX_TRUNC_RATE = 0.05
MIN_DISTINCT_RATIO = 0.90
MIN_IN_FAMILY_ROUTE_RATE = 0.85
MIN_DEV_OOD_PROXY_ROUTE_RATE = 0.50
MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE = 0.10
MIN_G1_GUARD_GAIN_PP = 6.0
MAX_G1_GUARD_P1 = 0.10
MAX_CONFIRM_P1 = 0.05
MIN_ADMITTED_CLUSTERS = 2
MIN_CLUSTER_GATE_ROUTED = 4
MIN_RECOVERED_MISSES_PER_CLUSTER = 4
DEV_BUDGET_CAP_SECS = 7200.0
VAL_BUDGET_CAP_SECS = 7200.0


@dataclass(frozen=True)
class RoutedSkillCorpus:
    dev_ood_cal_prompts: tuple[str, ...]
    dev_ood_cal_chat_count: int
    dev_ood_proxy_24: tuple[sst.SleepScaleTask, ...]
    dev_search_g1_72: tuple[sst.SleepScaleTask, ...]
    dev_search_g2_48: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g1_32: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g2_32: tuple[sst.SleepScaleTask, ...]
    dev_guard_64: tuple[sst.SleepScaleTask, ...]
    eval_in_family_128: tuple[sst.SleepScaleTask, ...]
    eval_ood_32: tuple[sst.SleepScaleTask, ...]
    oof_chat_64: tuple[sst.ChatAnchorTask, ...]
    ret_coding_48: tuple[sst.SleepScaleTask, ...]

    @property
    def eval_confirm_160(self) -> tuple[sst.SleepScaleTask, ...]:
        return self.eval_in_family_128 + self.eval_ood_32


def _build_dev_ood_cal_48(seed: int = 2026120601) -> tuple[tuple[str, ...], int]:
    """Build 48 strictly disjoint DEV_OOD_CAL prompts (32 general chat/logic + 16 classic utility coding).

    Zero overlap with `OOF_CHAT_64` or `RET_CODING_48`.
    """
    rng = random.Random(seed)
    chat_prompts: list[str] = []
    # 32 disjoint everyday chat/factual/simple-arithmetic prompts
    capitals = [
        ("Italy", "Rome"), ("Spain", "Madrid"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
        ("Poland", "Warsaw"), ("Greece", "Athens"), ("Egypt", "Cairo"), ("Kenya", "Nairobi"),
        ("Peru", "Lima"), ("Chile", "Santiago"), ("India", "New Delhi"), ("Thailand", "Bangkok"),
    ]
    for country, _cap in capitals:
        chat_prompts.append(f"What is the capital city of {country}? Answer in one short phrase.")
    for i in range(10):
        a = rng.randint(17, 89)
        b = rng.randint(13, 73)
        chat_prompts.append(f"Compute {a} + {b} * 2 and respond with only the integer result.")
    words = [
        "mountain", "lantern", "harbor", "compass", "orchard",
        "meadow", "glacier", "canyon", "beacon", "voyage",
    ]
    for w in words:
        chat_prompts.append(f"Write one concise English sentence defining the everyday noun '{w}'.")
    assert len(chat_prompts) == 32

    # 16 disjoint classic utility coding prompts (strictly disjoint from RET_CODING_48 families)
    util_specs = [
        "Given a string `s`, return the string with all consecutive duplicate characters collapsed to a single character.",
        "Given a list of strings `words`, group anagrams together and return the count of distinct anagram groups.",
        "Given a positive integer `n`, return True if `n` is a palindrome in base 10, else False.",
        "Given a list of integers `arr` and an integer `k`, rotate `arr` right by `k` positions and return the new list.",
        "Given two strings `a` and `b`, return the length of their longest common prefix.",
        "Given a string `s` of words separated by spaces, return the words in reverse order joined by a single space.",
        "Given a list of integers `nums`, return the second largest distinct integer, or -1 if fewer than two distinct values exist.",
        "Given a 2D square matrix `mat`, return the sum of elements on its main and anti-diagonals without double-counting the center.",
        "Given a string `text`, count how many vowels (`a, e, i, o, u`, case-insensitive) appear in `text`.",
        "Given a sorted list of integers `nums` and a target `t`, return the index of `t` or -1 if absent.",
        "Given a list of integers `nums`, move all zeros to the end while preserving relative order of non-zero elements.",
        "Given two sorted integer lists `a` and `b`, merge them into a single sorted list.",
        "Given a string `s`, return the index of the first non-repeating character, or -1 if none exists.",
        "Given a list of `(key, val)` pairs, sum values per key and return the key with the largest total.",
        "Given a positive integer `n`, return the list of its prime factors in non-decreasing order.",
        "Given a string `csv_line` of comma-separated integers, parse and return their integer mean rounded down.",
    ]
    coding_prompts = [
        f"Function signature:\n```python\ndef solve_util_{i}(x):\n```\n\nSpecification:\n{spec}\n\n"
        "Emit ONLY the complete Python 3 implementation inside a single ```python block with ZERO `#` comments or prose."
        for i, spec in enumerate(util_specs)
    ]
    assert len(coding_prompts) == 16
    return tuple(chat_prompts + coding_prompts), 32


def _build_mixed_tier_split(
    families: Sequence[str],
    per_family_t1: int,
    per_family_t2: int,
    split_id: str,
    rng: random.Random,
    seen_fps: set[str],
) -> tuple[sst.SleepScaleTask, ...]:
    """Generate balanced Tier-1 + Tier-2 tasks across `families` with 0% fingerprint overlap."""
    out: list[sst.SleepScaleTask] = []
    idx = 0
    builders = {**sst._IN_FAMILY_BUILDERS, **sst._OOF_FAMILY_BUILDERS}
    for tier, count in ((1, per_family_t1), (2, per_family_t2)):
        for _ in range(count):
            for fam in families:
                gen = builders[fam]
                for _attempt in range(64):
                    t = gen(rng, f"{split_id}_t{tier}_{idx:04d}_{fam}", split_id, tier)
                    if t.semantic_fingerprint not in seen_fps:
                        seen_fps.add(t.semantic_fingerprint)
                        out.append(t)
                        idx += 1
                        break
                else:
                    raise rsr.RoutedSkillError("E_CORPUS_GEN_COLLISION", f"Failed unique sample for {fam} in {split_id}")
    return tuple(out)


def build_routed_skill_corpus(base_seed: int = 2026120600) -> RoutedSkillCorpus:
    """Build all strictly disjoint splits for `Nemotron-RoutedSkill-RSI-v1`."""
    rng = random.Random(base_seed)
    seen_fps: set[str] = set()
    cal_prompts, cal_chat_n = _build_dev_ood_cal_48(seed=base_seed + 1)

    dev_search_g1 = _build_mixed_tier_split(RS_CORE_FAMILIES, 18, 0, "dev_search_g1", rng, seen_fps)
    dev_search_g2 = _build_mixed_tier_split(RS_CORE_FAMILIES, 0, 12, "dev_search_g2", rng, seen_fps)
    dev_cgate_g1 = _build_mixed_tier_split(RS_CORE_FAMILIES, 8, 0, "dev_cluster_gate_g1", rng, seen_fps)
    dev_cgate_g2 = _build_mixed_tier_split(RS_CORE_FAMILIES, 4, 4, "dev_cluster_gate_g2", rng, seen_fps)
    dev_guard = _build_mixed_tier_split(RS_CORE_FAMILIES, 8, 8, "dev_guard_64", rng, seen_fps)
    dev_ood_proxy = _build_mixed_tier_split(RS_DEV_OOD_PROXY_FAMILIES, 12, 0, "dev_ood_proxy_24", rng, seen_fps)
    eval_in = _build_mixed_tier_split(RS_CORE_FAMILIES, 16, 16, "eval_in_family_128", rng, seen_fps)
    eval_ood = _build_mixed_tier_split(RS_EVAL_OOD_FAMILIES, 16, 0, "eval_ood_32", rng, seen_fps)
    oof_chat = tuple(sst.build_oof_chat_64(seed=2026120591))
    ret_coding = tuple(sst.build_ret_coding_48(seen_fps=seen_fps, seed=2026120592))

    assert len(dev_search_g1) == 72
    assert len(dev_search_g2) == 48
    assert len(dev_cgate_g1) == 32
    assert len(dev_cgate_g2) == 32
    assert len(dev_guard) == 64
    assert len(dev_ood_proxy) == 24
    assert len(eval_in) == 128
    assert len(eval_ood) == 32
    assert len(oof_chat) == 64
    assert len(ret_coding) == 48
    return RoutedSkillCorpus(
        dev_ood_cal_prompts=cal_prompts,
        dev_ood_cal_chat_count=cal_chat_n,
        dev_ood_proxy_24=dev_ood_proxy,
        dev_search_g1_72=dev_search_g1,
        dev_search_g2_48=dev_search_g2,
        dev_cluster_gate_g1_32=dev_cgate_g1,
        dev_cluster_gate_g2_32=dev_cgate_g2,
        dev_guard_64=dev_guard,
        eval_in_family_128=eval_in,
        eval_ood_32=eval_ood,
        oof_chat_64=oof_chat,
        ret_coding_48=ret_coding,
    )


# ---------------------------------------------------------------------------
# Binding Decision Gates (Pure Functional Core)
# ---------------------------------------------------------------------------

def evaluate_g1_routed_dev_gate(
    *,
    g0_guard_ok: Sequence[bool],
    g1_guard_ok: Sequence[bool],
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
) -> tuple[str, dict[str, Any]]:
    """Binding fail-fast `g1-dev-gate` (ZERO `EVAL_CONFIRM_160` peek)."""
    n_guard = len(g0_guard_ok)
    g_w, g_l, g_net = sss.paired_discordant_counts(g0_guard_ok, g1_guard_ok)
    g_p1 = sss.exact_mcnemar_p1(g_w, g_l)
    gain_pp = (100.0 * g_net / n_guard) if n_guard > 0 else 0.0
    _cw, chat_l, chat_net = sss.paired_discordant_counts(g0_chat_ok, g1_chat_ok)
    _rw, ret_l, ret_net = sss.paired_discordant_counts(g0_ret_ok, g1_ret_ok)

    guard_ok = (gain_pp >= MIN_G1_GUARD_GAIN_PP) and (g_p1 < MAX_G1_GUARD_P1)
    admitted_ok = len(admitted_clusters) >= MIN_ADMITTED_CLUSTERS
    route_ok = guard_routed_rate >= MIN_IN_FAMILY_ROUTE_RATE
    retention_ok = (chat_l == 0) and (ret_net >= 0) and (ret_l <= 1)
    instrument_ok = (
        (g1_trunc_rate <= MAX_TRUNC_RATE)
        and (g1_raw_think_hits == 0)
        and (g1_distinct_ratio >= MIN_DISTINCT_RATIO)
        and (g1_reload_max_diff == 0.0)
    )
    decision = "CONTINUE" if (guard_ok and admitted_ok and route_ok and retention_ok and instrument_ok) else "STOP_DEV"
    return decision, {
        "decision": decision,
        "guard_n": n_guard,
        "guard_wins": g_w,
        "guard_losses": g_l,
        "guard_net": g_net,
        "guard_gain_pp": round(gain_pp, 3),
        "guard_mcnemar_p1": round(g_p1, 6),
        "guard_ok": guard_ok,
        "admitted_clusters": list(admitted_clusters),
        "admitted_ok": admitted_ok,
        "guard_routed_rate": round(guard_routed_rate, 6),
        "route_ok": route_ok,
        "chat_gross_losses": chat_l,
        "chat_net": chat_net,
        "ret_gross_losses": ret_l,
        "ret_net": ret_net,
        "retention_ok": retention_ok,
        "trunc_rate": round(g1_trunc_rate, 6),
        "raw_think_hits": g1_raw_think_hits,
        "distinct_ratio": round(g1_distinct_ratio, 6),
        "reload_max_diff": g1_reload_max_diff,
        "instrument_ok": instrument_ok,
    }


def evaluate_routed_confirm_gate(
    *,
    arm_in_family_ok: Mapping[str, Sequence[bool]],
    arm_ood_ok: Mapping[str, Sequence[bool]],
    arm_chat_ok: Mapping[str, Sequence[bool]],
    arm_ret_ok: Mapping[str, Sequence[bool]],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    in_family_routed_rate: float,
    g2_admitted_clusters: Sequence[int],
    placebo_shuffled_verdict_corr: float,
) -> tuple[str, dict[str, Any]]:
    """5-Contrast Berger Intersection-Union Test (IUT) on `IN_FAMILY_128` + `OOD_32` + Retention."""
    required = ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
    for arm in required:
        if arm not in arm_in_family_ok:
            raise rsr.RoutedSkillError("E_MISSING_ARM", f"Missing required arm {arm!r}")

    pairwise: dict[str, dict[str, Any]] = {}
    all_5_pass = True
    for ref_arm in ("G0_raw", "G1", "frozen_G0", "placebo_wrong_route", "placebo_shuffled"):
        w, l, net = sss.paired_discordant_counts(arm_in_family_ok[ref_arm], arm_in_family_ok["G2"])
        p1 = sss.exact_mcnemar_p1(w, l)
        ok = (net > 0) and (p1 < MAX_CONFIRM_P1)
        pairwise[f"G2_vs_{ref_arm}"] = {"wins": w, "losses": l, "net": net, "mcnemar_p1": round(p1, 6), "pass": ok}
        if not ok:
            all_5_pass = False

    _ow, _ol, ood_net = sss.paired_discordant_counts(arm_ood_ok["G0_raw"], arm_ood_ok["G2"])
    ood_ok = ood_net >= 0

    ret_checks: dict[str, bool] = {}
    for arm in ("G1", "G2"):
        _cw, cl, _cn = sss.paired_discordant_counts(arm_chat_ok["G0_raw"], arm_chat_ok[arm])
        _rw, rl, rn = sss.paired_discordant_counts(arm_ret_ok["G0_raw"], arm_ret_ok[arm])
        ret_checks[arm] = (cl == 0) and (rn >= 0) and (rl <= 1)
    retention_ok = all(ret_checks.values())

    instrument_ok = (
        all(float(arm_trunc_rates.get(a, 1.0)) <= MAX_TRUNC_RATE for a in required)
        and all(int(arm_think_hits.get(a, 1)) == 0 for a in required)
        and (in_family_routed_rate >= MIN_IN_FAMILY_ROUTE_RATE)
        and (len(g2_admitted_clusters) >= MIN_ADMITTED_CLUSTERS)
        and (abs(placebo_shuffled_verdict_corr) <= 0.10)
    )
    decision = "PROMOTE" if (all_5_pass and ood_ok and retention_ok and instrument_ok) else "HOLD"
    return decision, {
        "decision": decision,
        "statistical_method": "Berger_IUT_5_contrast_exact_mcnemar_alpha_0.05",
        "pairwise_in_family_128": pairwise,
        "all_5_contrasts_pass": all_5_pass,
        "ood_32_net": ood_net,
        "ood_ok": ood_ok,
        "retention_checks": ret_checks,
        "retention_ok": retention_ok,
        "in_family_routed_rate": round(in_family_routed_rate, 6),
        "g2_admitted_clusters": list(g2_admitted_clusters),
        "placebo_shuffled_verdict_corr": round(placebo_shuffled_verdict_corr, 6),
        "instrument_ok": instrument_ok,
    }


def project_budget_from_smoke(
    *,
    secs_per_step: float,
    secs_per_eval: float,
    secs_per_search_call: float,
    load_secs: float = 420.0,
) -> dict[str, Any]:
    """Compute exact projected DEV & VAL cumulative worker-seconds from empirical `G0` live smoke."""
    # DEV includes Stage A + ALL of Stage B search/train/cluster-gate + G0 on DEV_CLUSTER_GATE_G2!
    dev_baseline = (32 + 32 + 64 + 64 + 48 + 24) * secs_per_eval
    dev_search_g1 = (72 * 2.0) * secs_per_search_call
    dev_train_g1 = load_secs + (4 * 20) * secs_per_step
    dev_gate_g1 = (32 + 64 + 64 + 48) * secs_per_eval
    dev_search_sb = (2 * 48 * 2.0) * secs_per_search_call
    dev_train_sb = load_secs + (4 * 16 + 4 * 36 + 4 * 16) * secs_per_step
    dev_gate_sb = (2 * 32) * secs_per_eval
    dev_total = dev_baseline + dev_search_g1 + dev_train_g1 + dev_gate_g1 + dev_search_sb + dev_train_sb + dev_gate_sb

    val_confirm = (6 * 160) * secs_per_eval
    val_ret = (2 * 112) * secs_per_eval
    val_lockbox = (6 * 48) * secs_per_eval
    val_total = val_confirm + val_ret + val_lockbox
    return {
        "projected_dev_secs": round(dev_total, 2),
        "dev_cap_secs": DEV_BUDGET_CAP_SECS,
        "dev_within_cap": dev_total <= DEV_BUDGET_CAP_SECS,
        "projected_val_secs": round(val_total, 2),
        "val_cap_secs": VAL_BUDGET_CAP_SECS,
        "val_within_cap": val_total <= VAL_BUDGET_CAP_SECS,
        "breakdown_dev": {
            "baseline_264": round(dev_baseline, 1),
            "search_g1": round(dev_search_g1, 1),
            "train_g1": round(dev_train_g1, 1),
            "gate_g1": round(dev_gate_g1, 1),
            "search_stage_b": round(dev_search_sb, 1),
            "train_stage_b": round(dev_train_sb, 1),
            "gate_stage_b": round(dev_gate_sb, 1),
        },
    }


# ---------------------------------------------------------------------------
# vLLM Multi-LoRA Server Management & Routed Evaluation on Spark Fleet
# ---------------------------------------------------------------------------

def _write_json(path: Path, obj: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _restart_vllm_lora_server(
    lora_modules: Mapping[str, str],
    *,
    host: str = lfr.FORK_HOST,
    container_name: str = "nemotron-fork",
    port: int = 8102,
    base_model_dir: str = BASE_MODEL_DIR_DEFAULT,
    served_model_name: str = BASE_MODEL_ID_DEFAULT,
    max_loras: int = 12,
    max_lora_rank: int = 16,
    wait_timeout_s: int = 1200,
) -> list[str]:
    """Boot fresh vLLM multi-LoRA container on `gb10-node-2:8102` and verify all adapter IDs load."""
    lora_args = ""
    if lora_modules:
        pairs = " ".join(f"{name}={path}" for name, path in sorted(lora_modules.items()))
        lora_args = f" --enable-lora --max-loras {max_loras} --max-lora-rank {max_lora_rank} --lora-modules {pairs}"
    launch = (
        f"set -euo pipefail; "
        f"docker stop {container_name} || true; "
        f"docker rm {container_name} || true; "
        f"sleep 2; "
        f"docker run -d --name {container_name} --device nvidia.com/gpu=all --ipc=host "
        f"  -p {port}:{port} "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT}:ro "
        f"  -v {lfr.REMOTE_HOME}/nemotron-rsi-work:{lfr.REMOTE_HOME}/nemotron-rsi-work:ro "
        f"  -v {lfr.REMOTE_HOME}/.cache/vllm:/root/.cache/vllm "
        f"  -v {lfr.REMOTE_HOME}/.cache/flashinfer:/root/.cache/flashinfer "
        f"  {lfr.VLLM_IMAGE} "
        f"  --model {base_model_dir} "
        f"  --served-model-name {served_model_name} "
        f"  --host 0.0.0.0 --port {port} "
        f"  --dtype bfloat16 --gpu-memory-utilization 0.72 "
        f"  --max-model-len 16384 --max-num-seqs 16 "
        f"  --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 "
        f"  --enable-prefix-caching"
        f"{lora_args}"
    )
    lfr._ssh(host, launch, timeout=180)
    t0 = time.perf_counter()
    url = f"http://{host.split('@')[-1]}:{port}/v1/models"
    expected = set(lora_modules.keys()) | {served_model_name}
    while time.perf_counter() - t0 < wait_timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ids = [str(m["id"]) for m in data.get("data", [])]
                if expected.issubset(set(ids)):
                    return ids
        except Exception:
            pass
        # Fast-fail if container exited instead of burning 1200s!
        if time.perf_counter() - t0 > 12.0:
            st = lfr._ssh(host, f"docker inspect -f '{{{{.State.Running}}}}' {container_name} 2>/dev/null || echo false", timeout=15).strip()
            if st != "true":
                logs = lfr._ssh(host, f"docker logs --tail 40 {container_name} 2>&1 || true", timeout=30)
                raise rsr.RoutedSkillError("E_VLLM_LORA_BOOT_FAIL", f"Container {container_name} exited early: {logs[-800:]}")
        time.sleep(5.0)
    logs = lfr._ssh(host, f"docker logs --tail 40 {container_name} 2>&1 || true", timeout=30)
    raise rsr.RoutedSkillError("E_VLLM_LORA_BOOT_FAIL", f"vLLM multi-LoRA failed to load {sorted(expected)}: {logs[-500:]}")


def _run_remote_multi_cluster_trainer(
    ws: Path,
    *,
    tag: str,
    manifest: Mapping[str, Any],
    ssh_timeout_s: int = 7200,
) -> dict[str, Any]:
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS} {REMOTE_ADAPTERS_ROOT}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_routed_skill/")
    local_m = ws / f"train_{tag}_manifest.json"
    _write_json(local_m, manifest)
    lfr._rsync_to(local_m, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/train_{tag}_manifest.json")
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
        f"    python3 /workspace/nemotron-rsi-work/code_routed_skill/nemotron-rsi/routed_skill_trainer.py "
        f"      --manifest {REMOTE_WORK_RS}/train_{tag}_manifest.json && "
        f"    chmod -R a+rX {REMOTE_ADAPTERS_ROOT}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {manifest['out_receipt']}")
    rcpt = json.loads(raw)
    _write_json(ws / f"train_{tag}_receipt.json", rcpt)
    return rcpt


def _eval_split_routed(
    endpoint: str,
    base_model_id: str,
    tasks: Sequence[sst.SleepScaleTask],
    *,
    router: rsr.UnsupervisedSkillRouter | None = None,
    ignore_admitted_filter: bool = False,
    cyclic_shift_admitted: bool = False,
    seed: int = 20261206,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Zero-shot single-turn routed evaluation (ZERO retrieved helpers, ZERO family labels!)."""
    prompts = [t.format_prompt() for t in tasks]
    decisions = [
        router.route(
            p,
            ignore_admitted_filter=ignore_admitted_filter,
            cyclic_shift_admitted=cyclic_shift_admitted,
        )
        if router is not None
        else rsr.RouteDecision(cluster_id=None, max_cosine=0.0, all_cosines=(), adapter_name="base_model")
        for p in prompts
    ]
    model_ids = [
        base_model_id if d.adapter_name == "base_model" else d.adapter_name
        for d in decisions
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resps = list(
            pool.map(
                lambda it: sss._vllm_generate(
                    endpoint,
                    model_ids[it[0]],
                    it[1],
                    temperature=0.0,
                    seed=seed + it[0],
                    model_arch="nemotron_moe_surgical",
                ),
                enumerate(prompts),
            )
        )
    truncs = sum(1 for r in resps if r.finish_reason == "length")
    think_hits = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch="nemotron_moe_surgical") for r in resps)
    verdicts = sst.verify_python_batch_fast(
        [(r.text, t.fn_name, t.test_cases) for r, t in zip(resps, tasks)],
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
    }


def _eval_chat_routed(
    endpoint: str,
    base_model_id: str,
    tasks: Sequence[sst.ChatAnchorTask],
    *,
    router: rsr.UnsupervisedSkillRouter | None = None,
    seed: int = 20261206,
    max_workers: int = 12,
    model_arch: str = sss.DEFAULT_MODEL_ARCH,
) -> dict[str, Any]:
    decisions = [
        router.route(t.prompt) if router is not None else rsr.RouteDecision(None, 0.0, (), "base_model")
        for t in tasks
    ]
    model_ids = [base_model_id if d.adapter_name == "base_model" else d.adapter_name for d in decisions]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resps = list(
            pool.map(
                lambda it: sss._vllm_generate(
                    endpoint,
                    model_ids[it[0]],
                    it[1].prompt,
                    temperature=0.0,
                    seed=seed + it[0],
                    max_tokens=sst.SS_UNIFIED_MAX_TOKENS,
                    model_arch=model_arch,
                ),
                enumerate(tasks),
            )
        )
    truncs = sum(1 for r in resps if r.finish_reason == "length")
    think_hits = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch=model_arch) for r in resps)
    ok_list = [sst.grade_chat_anchor(t, r.text) for t, r in zip(tasks, resps)]
    routed_count = sum(1 for d in decisions if d.cluster_id is not None)
    return {
        "total": len(tasks),
        "passed": sum(ok_list),
        "ok": ok_list,
        "routed_count": routed_count,
        "routed_rate": round(routed_count / max(1, len(tasks)), 6),
        "trunc_rate": round(truncs / max(1, len(tasks)), 6),
        "raw_think_hits": think_hits,
    }


def _track_budget(ws: Path, *, pool: str, stage: str, secs: float) -> dict[str, Any]:
    path = ws / "budget_ledger.json"
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"dev_secs": 0.0, "val_secs": 0.0, "entries": []}
    ledger["entries"].append({"pool": pool, "stage": stage, "worker_secs": round(secs, 2)})
    if pool == "DEV":
        ledger["dev_secs"] = round(float(ledger["dev_secs"]) + secs, 2)
    else:
        ledger["val_secs"] = round(float(ledger["val_secs"]) + secs, 2)
    _write_json(path, ledger)
    return ledger


# ---------------------------------------------------------------------------
# CLI Subcommands
# ---------------------------------------------------------------------------

def cmd_prepare_corpus(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    corpus = build_routed_skill_corpus()
    # Positive control + rule-kill check strictly on DEV_GUARD_64
    pos_vrs = sst.verify_python_batch_fast(
        [(t.reference_code, t.fn_name, t.test_cases) for t in corpus.dev_guard_64],
        max_workers=8,
    )
    pos_rate = sum(1 for v in pos_vrs if v.ok) / len(corpus.dev_guard_64)
    if pos_rate < 1.0:
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Positive control={pos_rate:.4f} < 1.0")
    rk_res = sst.run_rule_kill_control(corpus.dev_guard_64)
    rk_rate = float(rk_res["pass_rate"]) if isinstance(rk_res, Mapping) else float(rk_res)
    if rk_rate > 0.25:
        raise rsr.RoutedSkillError("VOID_RULE_SOLVABLE", f"Rule-kill={rk_rate:.4f} > 0.25")

    # Export data-lab manifests
    sst.export_datalab_manifest(corpus.dev_search_g1_72, ws / "dev_search_g1_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(corpus.dev_search_g2_48, ws / "dev_search_g2_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(corpus.dev_cluster_gate_g1_32 + corpus.dev_cluster_gate_g2_32 + corpus.dev_guard_64, ws / "dev_guard_all_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.eval_confirm_160, ws / "eval_confirm_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.ret_coding_48, ws / "ret_coding_manifest.jsonl", include_teacher_calls=False)

    # Fit preliminary Router_1 on DEV_SEARCH_G1 + DEV_OOD_CAL to verify non-vacuous routing BEFORE GPU!
    r1 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_72],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
    )
    g1_purity = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_search_g1_72], [t.family for t in corpus.dev_search_g1_72])
    guard_purity = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_guard_64], [t.family for t in corpus.dev_guard_64])
    proxy_routed = sum(1 for t in corpus.dev_ood_proxy_24 if r1.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None)
    proxy_rate = proxy_routed / len(corpus.dev_ood_proxy_24)
    cal_chat_routed = sum(1 for p in corpus.dev_ood_cal_prompts[: corpus.dev_ood_cal_chat_count] if r1.route(p, ignore_admitted_filter=True).cluster_id is not None)
    cal_chat_rate = cal_chat_routed / corpus.dev_ood_cal_chat_count

    r1_sha = r1.save(ws / "router_g1_prelim.json")
    summary = {
        "schema": "nemotron_routed_skill.corpus_summary.v1",
        "positive_control_rate": pos_rate,
        "rule_kill_rate": rk_rate,
        "router_g1_sha256": r1_sha,
        "threshold_tau": r1.threshold_tau,
        "g1_cluster_purity": g1_purity,
        "dev_guard_64_routing": guard_purity,
        "dev_ood_proxy_24_routed_rate": round(proxy_rate, 6),
        "dev_ood_cal_chat_false_route_rate": round(cal_chat_rate, 6),
        "counts": {
            "dev_ood_cal": len(corpus.dev_ood_cal_prompts),
            "dev_ood_proxy": len(corpus.dev_ood_proxy_24),
            "dev_search_g1": len(corpus.dev_search_g1_72),
            "dev_search_g2": len(corpus.dev_search_g2_48),
            "dev_cluster_gate_g1": len(corpus.dev_cluster_gate_g1_32),
            "dev_cluster_gate_g2": len(corpus.dev_cluster_gate_g2_32),
            "dev_guard_64": len(corpus.dev_guard_64),
            "eval_in_family_128": len(corpus.eval_in_family_128),
            "eval_ood_32": len(corpus.eval_ood_32),
            "oof_chat_64": len(corpus.oof_chat_64),
            "ret_coding_48": len(corpus.ret_coding_48),
        },
    }
    _write_json(ws / "corpus_summary.json", summary)
    if guard_purity["routed_rate"] < MIN_IN_FAMILY_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_GUARD_64 routed_rate={guard_purity['routed_rate']} < {MIN_IN_FAMILY_ROUTE_RATE}")
    if cal_chat_rate > MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_OOD_CAL chat false-route={cal_chat_rate} > {MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE}")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_smoke_gpu(args: argparse.Namespace) -> int:
    """Mandatory G0 live GPU smoke verifying vLLM multi-LoRA, shared_experts effect, reload parity, & budget projection."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    corpus = build_routed_skill_corpus()
    smoke_rows = [
        {"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"```python\n{t.reference_code}\n```", "teacher_calls": 0}
        for t in corpus.dev_search_g1_72[:8]
    ]
    smoke_jsonl = ws / "smoke_sft.jsonl"
    with smoke_jsonl.open("w", encoding="utf-8") as f:
        for r in smoke_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS} {REMOTE_ADAPTERS_ROOT}/smoke")
    lfr._rsync_to(smoke_jsonl, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/smoke_sft.jsonl")

    if getattr(args, "skip_train", False) and (ws / "train_smoke_full_receipt.json").is_file() and (ws / "train_smoke_shared_receipt.json").is_file():
        rcpt_full = json.loads((ws / "train_smoke_full_receipt.json").read_text(encoding="utf-8"))
        rcpt_shared = json.loads((ws / "train_smoke_shared_receipt.json").read_text(encoding="utf-8"))
    else:
        # 1. Train full locked-targets smoke adapter (4 steps)
        rcpt_full = _run_remote_multi_cluster_trainer(
            ws,
            tag="smoke_full",
            manifest={
                "base_model_dir": args.base_model_dir,
                "out_receipt": f"{REMOTE_WORK_RS}/train_smoke_full_receipt.json",
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "learning_rate": 3.0e-4,
                "kl_beta": 0.05,
                "grad_accum": 2,
                "max_epochs": 4.0,
                "shared_experts_only": False,
                "jobs": [
                    {
                        "adapter_name": "smoke_full",
                        "out_adapter_dir": f"{REMOTE_ADAPTERS_ROOT}/smoke/smoke_full",
                        "sft_jsonl": f"{REMOTE_WORK_RS}/smoke_sft.jsonl",
                        "replay_jsonl": f"{REMOTE_WORK_RS}/smoke_sft.jsonl",
                        "max_steps": 4,
                        "seed": 20261206,
                    }
                ],
            },
            ssh_timeout_s=1800,
        )
        # 2. Train shared_experts-ONLY probe (2 steps) to prove vLLM applies shared_experts LoRA (`#570` #3)
        rcpt_shared = _run_remote_multi_cluster_trainer(
            ws,
            tag="smoke_shared",
            manifest={
                "base_model_dir": args.base_model_dir,
                "out_receipt": f"{REMOTE_WORK_RS}/train_smoke_shared_receipt.json",
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "learning_rate": 5.0e-4,
                "kl_beta": 0.01,
                "grad_accum": 2,
                "max_epochs": 4.0,
                "shared_experts_only": True,
                "jobs": [
                    {
                        "adapter_name": "smoke_shared",
                        "out_adapter_dir": f"{REMOTE_ADAPTERS_ROOT}/smoke/smoke_shared",
                        "sft_jsonl": f"{REMOTE_WORK_RS}/smoke_sft.jsonl",
                        "replay_jsonl": f"{REMOTE_WORK_RS}/smoke_sft.jsonl",
                        "max_steps": 2,
                        "seed": 20261207,
                    }
                ],
            },
            ssh_timeout_s=1800,
        )

    lora_map = {
        "smoke_full": f"{REMOTE_ADAPTERS_ROOT}/smoke/smoke_full",
        "smoke_shared": f"{REMOTE_ADAPTERS_ROOT}/smoke/smoke_shared",
    }
    loaded_ids = _restart_vllm_lora_server(lora_map, base_model_dir=args.base_model_dir)
    probe_prompt = corpus.dev_guard_64[0].format_prompt()

    def _probe_logprob(mid: str) -> tuple[tuple[int, ...], list[float], str]:
        req = urllib.request.Request(
            f"{FORK_ENDPOINT_DEFAULT}/chat/completions",
            data=json.dumps(
                {
                    "model": mid,
                    "messages": [{"role": "user", "content": probe_prompt}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 32,
                    "logprobs": True,
                    "return_token_ids": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "logit_bias": {str(sst.NEMOTRON_THINK_OPEN_ID): -100.0, str(sst.NEMOTRON_THINK_CLOSE_ID): -100.0},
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
        return tids, lps, str(ch["message"].get("content") or "")

    base_tids, base_lps, base_txt = _probe_logprob(BASE_MODEL_ID_DEFAULT)
    full_tids, full_lps, full_txt = _probe_logprob("smoke_full")
    sh_tids, sh_lps, sh_txt = _probe_logprob("smoke_shared")
    # Time warm 12-worker batch eval for empirical secs_per_eval
    t_ev0 = time.perf_counter()
    _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_guard_64[:12], max_workers=12)
    secs_per_eval = (time.perf_counter() - t_ev0) / 12.0

    # Fresh OS process reload determinism check on vLLM!
    _restart_vllm_lora_server(lora_map, base_model_dir=args.base_model_dir)
    full_tids_reload, _, _ = _probe_logprob("smoke_full")
    reload_exact_match = (full_tids == full_tids_reload)
    reload_max_diff = 0.0 if reload_exact_match else 1.0

    def _max_lp_diff(a: Sequence[float], b: Sequence[float]) -> float:
        n = min(len(a), len(b))
        return max((abs(a[i] - b[i]) for i in range(n)), default=0.0)

    full_lp_diff = _max_lp_diff(base_lps, full_lps)
    shared_lp_diff = _max_lp_diff(base_lps, sh_lps)
    full_changed = (full_tids != base_tids) or (full_txt != base_txt) or (full_lp_diff > 1e-5)
    shared_changed = (sh_tids != base_tids) or (sh_txt != base_txt) or (shared_lp_diff > 1e-5)
    emp_secs_per_step = float(rcpt_full["mean_secs_per_step"])
    proj = project_budget_from_smoke(
        secs_per_step=emp_secs_per_step,
        secs_per_eval=secs_per_eval,
        secs_per_search_call=max(secs_per_eval * 1.5, 6.0),
        load_secs=float(rcpt_full["load_secs"]),
    )
    smoke_receipt = {
        "schema": "nemotron_routed_skill.smoke_gpu_receipt.v1",
        "loaded_models": loaded_ids,
        "step0_max_lp_diff": rcpt_full["step0_max_lp_diff"],
        "full_target_count": rcpt_full["target_module_count"],
        "shared_only_target_count": rcpt_shared["target_module_count"],
        "full_frob": rcpt_full["jobs"][0]["delta_frob"],
        "shared_frob": rcpt_shared["jobs"][0]["delta_frob"],
        "full_adapter_bytes": rcpt_full["jobs"][0]["weights_bytes"],
        "full_diverged_from_base": full_changed,
        "full_max_lp_diff": round(full_lp_diff, 6),
        "shared_experts_diverged_from_base": shared_changed,
        "shared_experts_max_lp_diff": round(shared_lp_diff, 6),
        "reload_exact_match": reload_exact_match,
        "reload_max_diff": reload_max_diff,
        "empirical_secs_per_step": emp_secs_per_step,
        "empirical_secs_per_eval": round(secs_per_eval, 3),
        "load_secs": rcpt_full["load_secs"],
        "budget_projection": proj,
    }
    _write_json(ws / "smoke_gpu_receipt.json", smoke_receipt)
    print(json.dumps(smoke_receipt, indent=2), flush=True)
    if not reload_exact_match:
        raise rsr.RoutedSkillError("E_RELOAD_PARITY_MISMATCH", "Fresh vLLM multi-LoRA reload changed greedy token IDs!")
    if not full_changed:
        raise rsr.RoutedSkillError("VOID_LORA_NOOP", "Trained smoke_full LoRA did not alter vLLM generation vs base!")
    if not shared_changed:
        raise rsr.RoutedSkillError("VOID_SHARED_EXPERTS_LORA_IGNORED", "shared_experts-only LoRA did not alter vLLM output!")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    t0 = time.perf_counter()
    g0_cgate1 = _eval_split_routed(args.endpoint, args.model_id, corpus.dev_cluster_gate_g1_32)
    g0_cgate2 = _eval_split_routed(args.endpoint, args.model_id, corpus.dev_cluster_gate_g2_32)
    g0_guard = _eval_split_routed(args.endpoint, args.model_id, corpus.dev_guard_64)
    g0_chat = _eval_chat_routed(args.endpoint, args.model_id, corpus.oof_chat_64)
    g0_ret = _eval_split_routed(args.endpoint, args.model_id, corpus.ret_coding_48)
    elapsed = round(time.perf_counter() - t0, 2)
    _track_budget(ws, pool="DEV", stage="baseline", secs=elapsed)
    payload = {
        "arm": "G0_raw",
        "dev_cluster_gate_g1_32": g0_cgate1,
        "dev_cluster_gate_g2_32": g0_cgate2,
        "dev_guard_64": g0_guard,
        "oof_chat_64": g0_chat,
        "ret_coding_48": g0_ret,
        "eval_confirm_peeked": False,
        "worker_secs": elapsed,
    }
    _write_json(ws / "stage_baseline.json", payload)
    if not (0.15 <= g0_guard["pass_rate"] <= 0.70):
        raise rsr.RoutedSkillError("E_DEV_BAND_OUT_OF_RANGE", f"G0_raw DEV_GUARD_64={g0_guard['pass_rate']} outside [0.15, 0.70]")
    max_trunc = max(
        float(g0_cgate1["trunc_rate"]),
        float(g0_cgate2["trunc_rate"]),
        float(g0_guard["trunc_rate"]),
        float(g0_chat["trunc_rate"]),
        float(g0_ret["trunc_rate"]),
    )
    total_think = (
        int(g0_cgate1["raw_think_hits"])
        + int(g0_cgate2["raw_think_hits"])
        + int(g0_guard["raw_think_hits"])
        + int(g0_chat["raw_think_hits"])
        + int(g0_ret["raw_think_hits"])
    )
    if max_trunc > MAX_TRUNC_RATE or total_think > 0:
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"baseline max_trunc={max_trunc} think={total_think}")
    return 0


def cmd_search_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    t0 = time.perf_counter()
    res = sss.run_inner_search_loop(
        corpus.dev_search_g1_72,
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
        with (ws / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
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


def _partition_rows_by_router(
    router: rsr.UnsupervisedSkillRouter,
    rows: Sequence[Mapping[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    buckets: dict[int, list[dict[str, Any]]] = {c: [] for c in range(router.k)}
    for r in rows:
        dec = router.route(str(r["prompt"]), ignore_admitted_filter=True)
        cid = dec.cluster_id if dec.cluster_id is not None else max(range(router.k), key=lambda i: dec.all_cosines[i])
        buckets[cid].append(dict(r))
    return buckets


def cmd_train_and_gate_g1(args: argparse.Namespace) -> int:
    """Fit Router_1, single-load train K=4 cluster adapters, gate on DEV_CLUSTER_GATE_G1, eval binding DEV_GUARD_64."""
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    r1 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_72],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
    )
    pos_rows = [json.loads(l) for l in (ws / "sft_verified_g1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rep_rows = [json.loads(l) for l in (ws / "in_domain_replay_g1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_by_c = _partition_rows_by_router(r1, pos_rows)
    rep_by_c = _partition_rows_by_router(r1, rep_rows)

    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS}/g1_data {REMOTE_ADAPTERS_ROOT}/g1")
    jobs: list[dict[str, Any]] = []
    adapter_map: dict[str, str] = {}
    adapter_names_by_c: dict[int, str] = {}
    for cid in range(r1.k):
        aname = f"g1_c{cid}"
        adapter_names_by_c[cid] = aname
        p_local = ws / f"g1_c{cid}_pos.jsonl"
        r_local = ws / f"g1_c{cid}_rep.jsonl"
        p_local.write_text("\n".join(json.dumps(x, sort_keys=True) for x in pos_by_c[cid]) + ("\n" if pos_by_c[cid] else ""), encoding="utf-8")
        r_local.write_text("\n".join(json.dumps(x, sort_keys=True) for x in rep_by_c[cid]) + ("\n" if rep_by_c[cid] else ""), encoding="utf-8")
        lfr._rsync_to(p_local, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/g1_data/g1_c{cid}_pos.jsonl")
        lfr._rsync_to(r_local, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/g1_data/g1_c{cid}_rep.jsonl")
        if len(pos_by_c[cid]) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
            rdir = f"{REMOTE_ADAPTERS_ROOT}/g1/{aname}"
            adapter_map[aname] = rdir
            jobs.append(
                {
                    "adapter_name": aname,
                    "out_adapter_dir": rdir,
                    "sft_jsonl": f"{REMOTE_WORK_RS}/g1_data/g1_c{cid}_pos.jsonl",
                    "replay_jsonl": f"{REMOTE_WORK_RS}/g1_data/g1_c{cid}_rep.jsonl",
                    "max_steps": int(args.max_steps),
                    "seed": 20261206 + cid * 101,
                }
            )

    t_tr0 = time.perf_counter()
    train_rcpt = _run_remote_multi_cluster_trainer(
        ws,
        tag="G1",
        manifest={
            "base_model_dir": args.base_model_dir,
            "out_receipt": f"{REMOTE_WORK_RS}/train_G1_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.lr),
            "kl_beta": float(args.kl_beta),
            "grad_accum": 1,
            "max_epochs": 2.0,
            "jobs": jobs,
        },
    )
    _track_budget(ws, pool="DEV", stage="train_g1", secs=time.perf_counter() - t_tr0)

    # Boot vLLM multi-LoRA with trained G1 candidate adapters
    t_ev0 = time.perf_counter()
    _restart_vllm_lora_server(adapter_map, base_model_dir=args.base_model_dir)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    search_g1 = json.loads((ws / "stage_search_g1.json").read_text(encoding="utf-8"))

    # Per-cluster admission gate strictly on DEV_CLUSTER_GATE_G1 (disjoint from DEV_GUARD_64!)
    r1_cand = r1.with_admitted(
        admitted_clusters=[cid for cid in range(r1.k) if adapter_names_by_c[cid] in adapter_map],
        adapter_names=adapter_names_by_c,
    )
    cgate_eval = _eval_split_routed(
        FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g1_32, router=r1_cand
    )
    g0_cgate_ok = base["dev_cluster_gate_g1_32"]["ok"]
    admitted: list[int] = []
    cluster_gate_details: dict[str, Any] = {}
    for cid in range(r1.k):
        idxs = [i for i, rc in enumerate(cgate_eval["routed_clusters"]) if rc == cid]
        if adapter_names_by_c[cid] not in adapter_map or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
            cluster_gate_details[str(cid)] = {"routed_n": len(idxs), "admitted": False, "reason": "insufficient_samples_or_not_trained"}
            continue
        w, l, net = sss.paired_discordant_counts([g0_cgate_ok[i] for i in idxs], [cgate_eval["ok"][i] for i in idxs])
        ok_adm = net >= 0
        if ok_adm:
            admitted.append(cid)
        cluster_gate_details[str(cid)] = {"routed_n": len(idxs), "wins": w, "losses": l, "net": net, "admitted": ok_adm}

    r1_final = r1.with_admitted(admitted_clusters=admitted, adapter_names=adapter_names_by_c)
    r1_sha = r1_final.save(ws / "skillbank_g1" / "router.json")
    _write_json(ws / "skillbank_g1" / "cluster_gate_g1.json", cluster_gate_details)

    # Binding g1-dev-gate strictly on DEV_GUARD_64 + OOF_CHAT_64 + RET_CODING_48 (ZERO EVAL_CONFIRM peek!)
    g1_guard = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_guard_64, router=r1_final)
    g1_chat = _eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r1_final, max_workers=1)
    g1_ret = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r1_final, max_workers=1)
    pre_guard_routed = sum(
        1 for t in corpus.dev_guard_64 if r1_final.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(corpus.dev_guard_64))
    eval_secs = round(time.perf_counter() - t_ev0, 2)
    _track_budget(ws, pool="DEV", stage="gate_g1", secs=eval_secs)

    decision, details = evaluate_g1_routed_dev_gate(
        g0_guard_ok=base["dev_guard_64"]["ok"],
        g1_guard_ok=g1_guard["ok"],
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
            "cluster_gate_g1": cluster_gate_details,
            "g1_guard_64": g1_guard,
            "g1_chat_64": g1_chat,
            "g1_ret_48": g1_ret,
            "train_g1_summary": {k: v for k, v in train_rcpt.items() if k != "jobs"},
            "eval_worker_secs": eval_secs,
        },
    )
    print(decision, flush=True)
    return 0


def cmd_search_stage_b(args: argparse.Namespace) -> int:
    """Run matched Tier-2 DEV_SEARCH_G2 (48 tasks) on BOTH G1 (SkillBank_1) and frozen_G0 (G0_raw)."""
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    t0 = time.perf_counter()

    def _gen_g1_routed(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        dec = r1.route(prompt)
        mid = BASE_MODEL_ID_DEFAULT if dec.adapter_name == "base_model" else dec.adapter_name
        return sss._vllm_generate(FORK_ENDPOINT_DEFAULT, mid, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

    def _gen_g0(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        return sss._vllm_generate(PARENT_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, prompt, temperature=temp, seed=sd, model_arch="nemotron_moe_surgical")

    res_g2 = sss.run_inner_search_loop(
        corpus.dev_search_g2_48, _gen_g1_routed, max_repair_turns=int(args.repair_turns), model_arch="nemotron_moe_surgical"
    )
    res_fr = sss.run_inner_search_loop(
        corpus.dev_search_g2_48, _gen_g0, max_repair_turns=int(args.repair_turns), model_arch="nemotron_moe_surgical"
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
        with (ws / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    _write_json(
        ws / "stage_search_stage_b.json",
        {
            "g2_solved_turn0": res_g2["g0_solved_count"],
            "g2_recovered": res_g2["recovered_misses_count"],
            "g2_trunc_rate": res_g2["trunc_rate"],
            "g2_think_hits": res_g2["raw_think_hits"],
            "frozen_solved_turn0": res_fr["g0_solved_count"],
            "frozen_recovered": res_fr["recovered_misses_count"],
            "frozen_trunc_rate": res_fr["trunc_rate"],
            "frozen_think_hits": res_fr["raw_think_hits"],
            "worker_secs": elapsed,
        },
    )
    return 0


def cmd_train_stage_b(args: argparse.Namespace) -> int:
    """Single-load train G2 (stacked on SkillBank_1), frozen_G0 (36 steps from G0), and placebo_shuffled."""
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    # Warm-start Router_2 from Router_1 + exact Hungarian alignment (fail-closed < 0.85!)
    all_dev_prompts = [t.format_prompt() for t in (corpus.dev_search_g1_72 + corpus.dev_search_g2_48)]
    r2 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=all_dev_prompts,
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
        warm_start_from=r1,
        min_alignment_cos=0.85,
    )
    r2.save(ws / "skillbank_g2" / "router_prelim.json")

    def _load_jsonl(name: str) -> list[dict[str, Any]]:
        p = ws / name
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    g1_pos = _load_jsonl("sft_verified_g1.jsonl")
    g1_rep = _load_jsonl("in_domain_replay_g1.jsonl")
    g2_pos = _load_jsonl("sft_verified_g2.jsonl")
    g2_rep = _load_jsonl("in_domain_replay_g2.jsonl")
    fr_pos_all = g1_pos + _load_jsonl("sft_verified_frozen_g2.jsonl")
    fr_rep_all = g1_rep + _load_jsonl("in_domain_replay_frozen_g2.jsonl")

    g2_pos_c = _partition_rows_by_router(r2, g2_pos)
    g2_rep_c = _partition_rows_by_router(r2, g1_pos + g2_rep)
    fr_pos_c = _partition_rows_by_router(r2, fr_pos_all)
    fr_rep_c = _partition_rows_by_router(r2, fr_rep_all)

    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_RS}/sb_data {REMOTE_ADAPTERS_ROOT}/g2 {REMOTE_ADAPTERS_ROOT}/frozen {REMOTE_ADAPTERS_ROOT}/placebo")
    jobs: list[dict[str, Any]] = []
    for cid in range(r2.k):
        g1_init = f"{REMOTE_ADAPTERS_ROOT}/g1/g1_c{cid}" if cid in r1.admitted_clusters else None
        for tag, p_rows, r_rows, max_st, init_dir, out_sub, shuf in (
            (f"g2_c{cid}", g2_pos_c[cid], g2_rep_c[cid], int(args.g2_steps), g1_init, "g2", False),
            (f"frozen_c{cid}", fr_pos_c[cid], fr_rep_c[cid], int(args.frozen_steps), None, "frozen", False),
            (f"placebo_c{cid}", g2_pos_c[cid], g2_rep_c[cid], int(args.g2_steps), g1_init, "placebo", True),
        ):
            pl = ws / f"{tag}_pos.jsonl"
            rl = ws / f"{tag}_rep.jsonl"
            pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in p_rows) + ("\n" if p_rows else ""), encoding="utf-8")
            rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in r_rows) + ("\n" if r_rows else ""), encoding="utf-8")
            lfr._rsync_to(pl, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/sb_data/{tag}_pos.jsonl")
            lfr._rsync_to(rl, lfr.FORK_HOST, f"{REMOTE_WORK_RS}/sb_data/{tag}_rep.jsonl")
            if len(p_rows) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
                jobs.append(
                    {
                        "adapter_name": tag,
                        "out_adapter_dir": f"{REMOTE_ADAPTERS_ROOT}/{out_sub}/{tag}",
                        "init_adapter_dir": init_dir,
                        "sft_jsonl": f"{REMOTE_WORK_RS}/sb_data/{tag}_pos.jsonl",
                        "replay_jsonl": f"{REMOTE_WORK_RS}/sb_data/{tag}_rep.jsonl",
                        "max_steps": max_st,
                        "placebo_shuffled": shuf,
                        "seed": 20261206 + cid * 131 + (7 if shuf else 0),
                    }
                )

    t0 = time.perf_counter()
    rcpt = _run_remote_multi_cluster_trainer(
        ws,
        tag="StageB",
        manifest={
            "base_model_dir": args.base_model_dir,
            "out_receipt": f"{REMOTE_WORK_RS}/train_StageB_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.lr),
            "kl_beta": float(args.kl_beta),
            "grad_accum": 1,
            "max_epochs": 2.0,
            "jobs": jobs,
        },
        ssh_timeout_s=7200,
    )
    _track_budget(ws, pool="DEV", stage="train_stage_b", secs=time.perf_counter() - t0)
    return 0


def cmd_eval_stage_b(args: argparse.Namespace) -> int:
    """Gate G2 & frozen_G0 on disjoint DEV_CLUSTER_GATE_G2, then run single-pass 6-arm EVAL_CONFIRM_160."""
    ws = Path(args.ws_dir).resolve()
    corpus = build_routed_skill_corpus()
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    g1_gate = json.loads((ws / "gen1_dev_gate.json").read_text(encoding="utf-8"))
    sb_rcpt = json.loads((ws / "train_StageB_receipt.json").read_text(encoding="utf-8"))
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2_pre = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router_prelim.json")

    trained_dirs = {j["adapter_name"]: j["adapter_dir"] for j in sb_rcpt["jobs"] if not j.get("skipped")}
    g1_dirs = {f"g1_c{c}": f"{REMOTE_ADAPTERS_ROOT}/g1/g1_c{c}" for c in r1.admitted_clusters}

    # 1. DEV_CLUSTER_GATE_G2 for G2 & frozen_G0 (strictly DEV, same-host G0_raw + G1 reference!)
    t_dev0 = time.perf_counter()
    _restart_vllm_lora_server(trained_dirs | g1_dirs, base_model_dir=args.base_model_dir, max_loras=16)
    g0_cg2_ev = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g2_32)
    g1_cg2_ev = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g2_32, router=r1)
    g0_ok = g0_cg2_ev["ok"]
    g1_ok = g1_cg2_ev["ok"]

    def _gate_arm(prefix: str, fallback_g1: bool) -> tuple[rsr.UnsupervisedSkillRouter, dict[str, Any]]:
        anames = {}
        active = []
        for c in range(r2_pre.k):
            k_name = f"{prefix}_c{c}"
            if k_name in trained_dirs:
                anames[c] = k_name
                active.append(c)
            elif fallback_g1 and c in r1.admitted_clusters:
                anames[c] = f"g1_c{c}"
                active.append(c)
        r_cand = r2_pre.with_admitted(admitted_clusters=active, adapter_names=anames)
        ev = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.dev_cluster_gate_g2_32, router=r_cand)
        adm: list[int] = []
        det: dict[str, Any] = {}
        final_names = dict(anames)
        for c in range(r2_pre.k):
            idxs = [i for i, rc in enumerate(ev["routed_clusters"]) if rc == c]
            if c not in active or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
                det[str(c)] = {"routed_n": len(idxs), "admitted": False}
                continue
            w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [ev["ok"][i] for i in idxs])
            if fallback_g1 and c in r1.admitted_clusters:
                w1, l1, net1 = sss.paired_discordant_counts([g1_ok[i] for i in idxs], [ev["ok"][i] for i in idxs])
                if net1 >= 0 and net0 >= 0:
                    adm.append(c)
                    det[str(c)] = {"routed_n": len(idxs), "wins_vs_g0": w0, "losses_vs_g0": l0, "net_vs_g0": net0, "net_vs_g1": net1, "admitted": True, "selected": final_names[c]}
                else:
                    # Preserve G1's admitted adapter if G2 candidate regressed on DEV_CLUSTER_GATE_G2
                    final_names[c] = f"g1_c{c}"
                    adm.append(c)
                    det[str(c)] = {"routed_n": len(idxs), "wins_vs_g0": w0, "losses_vs_g0": l0, "net_vs_g0": net0, "net_vs_g1": net1, "admitted": True, "selected": f"g1_c{c}_preserved"}
            else:
                ok = net0 >= 0
                if ok:
                    adm.append(c)
                det[str(c)] = {"routed_n": len(idxs), "wins_vs_g0": w0, "losses_vs_g0": l0, "net_vs_g0": net0, "admitted": ok, "selected": final_names[c] if ok else "base_model"}
        return r2_pre.with_admitted(admitted_clusters=adm, adapter_names=final_names), det

    r_g2, det_g2 = _gate_arm("g2", fallback_g1=True)
    r_fr, det_fr = _gate_arm("frozen", fallback_g1=False)
    # placebo_shuffled inherits G2's EXACT admitted cluster mask without gate rejection!
    pl_names = {c: (f"placebo_c{c}" if f"placebo_c{c}" in trained_dirs else r_g2.adapter_names[c]) for c in r_g2.admitted_clusters}
    r_pl_shuf = r2_pre.with_admitted(admitted_clusters=r_g2.admitted_clusters, adapter_names=pl_names)
    r_g2.save(ws / "skillbank_g2" / "router.json")
    r_fr.save(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf.save(ws / "skillbank_placebo_shuffled" / "router.json")
    _track_budget(ws, pool="DEV", stage="gate_stage_b", secs=time.perf_counter() - t_dev0)

    # 2. Single-pass 6-arm EVAL_CONFIRM_160 (IN_FAMILY_128 + OOD_32) + B=1 Deterministic Retention (VAL pool!)
    t_val0 = time.perf_counter()
    can_cyclic = len(r_g2.admitted_clusters) >= MIN_ADMITTED_CLUSTERS
    arm_specs: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2 if can_cyclic else None, can_cyclic),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    eval_in_res: dict[str, Any] = {}
    eval_ood_res: dict[str, Any] = {}
    for arm_name, rtr, cyc in arm_specs:
        eval_in_res[arm_name] = _eval_split_routed(
            FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.eval_in_family_128, router=rtr, cyclic_shift_admitted=cyc
        )
        eval_ood_res[arm_name] = _eval_split_routed(
            FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.eval_ood_32, router=rtr, cyclic_shift_admitted=cyc
        )
    # Deterministic B=1 same-host retention checks (zero dynamic-batching jitter!)
    g0_chat_b1 = _eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=None, max_workers=1)
    g1_chat_b1 = _eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r1, max_workers=1)
    g2_chat_b1 = _eval_chat_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.oof_chat_64, router=r_g2, max_workers=1)
    g0_ret_b1 = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=None, max_workers=1)
    g1_ret_b1 = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r1, max_workers=1)
    g2_ret_b1 = _eval_split_routed(FORK_ENDPOINT_DEFAULT, BASE_MODEL_ID_DEFAULT, corpus.ret_coding_48, router=r_g2, max_workers=1)
    val_secs = round(time.perf_counter() - t_val0, 2)
    _track_budget(ws, pool="VAL", stage="eval_stage_b", secs=val_secs)

    pl_corrs = [float(j.get("verdict_corr", 0.0)) for j in sb_rcpt["jobs"] if str(j.get("adapter_name", "")).startswith("placebo_") and not j.get("skipped")]
    max_pl_corr = max((abs(x) for x in pl_corrs), default=0.0)
    pre_in_routed = sum(
        1 for t in corpus.eval_in_family_128 if r_g2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(corpus.eval_in_family_128))

    decision, details = evaluate_routed_confirm_gate(
        arm_in_family_ok={a: eval_in_res[a]["ok"] for a, _, _ in arm_specs},
        arm_ood_ok={a: eval_ood_res[a]["ok"] for a, _, _ in arm_specs},
        arm_chat_ok={"G0_raw": g0_chat_b1["ok"], "G1": g1_chat_b1["ok"], "G2": g2_chat_b1["ok"]},
        arm_ret_ok={"G0_raw": g0_ret_b1["ok"], "G1": g1_ret_b1["ok"], "G2": g2_ret_b1["ok"]},
        arm_trunc_rates={a: max(eval_in_res[a]["trunc_rate"], eval_ood_res[a]["trunc_rate"]) for a, _, _ in arm_specs},
        arm_think_hits={a: eval_in_res[a]["raw_think_hits"] + eval_ood_res[a]["raw_think_hits"] for a, _, _ in arm_specs},
        in_family_routed_rate=pre_in_routed,
        g2_admitted_clusters=r_g2.admitted_clusters,
        placebo_shuffled_verdict_corr=max_pl_corr,
    )
    _write_json(
        ws / "stage_b_eval_confirm.json",
        details
        | {
            "cluster_gate_g2": det_g2,
            "cluster_gate_frozen": det_fr,
            "in_family_128": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_in_res.items()},
            "ood_32": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_ood_res.items()},
            "val_worker_secs": val_secs,
        },
    )
    print(decision, flush=True)
    return 0


def cmd_blind_lockbox(args: argparse.Namespace) -> int:
    """Invoke independent single-use 48-task `environment-lab` `python-algo` blind lockbox across ALL 6 arms."""
    ws = Path(args.ws_dir).resolve()
    eval_sb = json.loads((ws / "stage_b_eval_confirm.json").read_text(encoding="utf-8"))
    if eval_sb.get("decision") != "PROMOTE":
        raise rsr.RoutedSkillError("E_LOCKBOX_GATE_CLOSED", f"Refusing lockbox spend because eval decision={eval_sb.get('decision')!r} != 'PROMOTE'")

    envlab_bin = Path(args.envlab_bin)
    lockbox_dir = ws / "blind_lockbox"
    lockbox_id = f"routed-skill-rsi-v1-{int(time.time())}"
    export_info = sss.seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        subcommand_prefix="python-algo",
    )
    public_tasks = json.loads(Path(export_info["public_tasks_path"]).read_text(encoding="utf-8"))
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
    arm_specs: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    arm_codes: dict[str, dict[str, str]] = {}
    arm_route_rates: dict[str, float] = {}
    for arm_name, rtr, cyc in arm_specs:
        prompts = [_format_envlab_prompt(t) for t in public_tasks]
        decs = [
            rtr.route(p, cyclic_shift_admitted=cyc)
            if rtr is not None
            else rsr.RouteDecision(None, 0.0, (), "base_model")
            for p in prompts
        ]
        mids = [BASE_MODEL_ID_DEFAULT if d.adapter_name == "base_model" else d.adapter_name for d in decs]
        with ThreadPoolExecutor(max_workers=12) as pool:
            resps = list(
                pool.map(
                    lambda it: sss._vllm_generate(
                        FORK_ENDPOINT_DEFAULT, mids[it[0]], it[1], temperature=0.0, seed=20261206 + it[0], model_arch="nemotron_moe_surgical"
                    ),
                    enumerate(prompts),
                )
            )
        arm_codes[arm_name] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, resps)}
        arm_route_rates[arm_name] = round(sum(1 for d in decs if d.cluster_id is not None) / max(1, len(decs)), 6)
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
    _write_json(ws / "blind_lockbox_receipt.json", lb_rcpt | {"arm_route_rates": arm_route_rates, "val_worker_secs": elapsed})
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ledger = json.loads((ws / "budget_ledger.json").read_text(encoding="utf-8")) if (ws / "budget_ledger.json").is_file() else {}
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Nemotron-RoutedSkill-RSI-v1",
            "verdict": "HOLD_STAY_DEV",
            "existing_campaign_alpha_spent": 0.0,
            "eval_confirm_peeked": False,
            "lockbox_calls": 0,
            "dev_worker_secs": ledger.get("dev_secs", 0.0),
            "val_worker_secs": ledger.get("val_secs", 0.0),
        },
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Nemotron-RoutedSkill-RSI-v1 Stage Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-corpus")
    p_prep.add_argument("--ws-dir", required=True)
    p_prep.set_defaults(func=cmd_prepare_corpus)

    p_smk = sub.add_parser("smoke-gpu")
    p_smk.add_argument("--ws-dir", required=True)
    p_smk.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_smk.add_argument("--skip-train", action="store_true")
    p_smk.set_defaults(func=cmd_smoke_gpu)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--ws-dir", required=True)
    p_base.add_argument("--endpoint", default=PARENT_ENDPOINT_DEFAULT)
    p_base.add_argument("--model-id", default=BASE_MODEL_ID_DEFAULT)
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
    p_tg1.add_argument("--max-steps", type=int, default=16)
    p_tg1.add_argument("--lr", type=float, default=2.0e-4)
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
    p_tsb.add_argument("--g2-steps", type=int, default=10)
    p_tsb.add_argument("--frozen-steps", type=int, default=26)
    p_tsb.add_argument("--lr", type=float, default=2.0e-4)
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
