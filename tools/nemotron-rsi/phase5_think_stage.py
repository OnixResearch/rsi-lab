#!/usr/bin/env python3
"""Atomic single-stage handlers for `workflows/nemotron-think-rlvr-v1.ncl` (`Nemotron-Think-RLVR-v1`).

Implements Stage-0 v2 Preregistration (`docs/prereg/nemotron_think_rlvr_v1.md`,
incorporating all M1-M6 & R1-R5 adversarial review fixes):
  - Untouched public HF root `G0_raw` (`nemotron-3.5-lightning-30b-a3b-bf16`).
  - Structured `// PLAN` CoT (`PLAN_COT_SYSTEM_PROMPT`, `enable_thinking=False`,
    unified `max_tokens=1024`, `extract_plan_cot_ssa`) with exact raw `token_ids`
    (`12`/`13` == 0) and `<= 5%` length-stop enforcement on EVERY split (M3/M4).
  - High-SNR matched-denominator Dr. GRPO (`dr_grpo_norm_len=384.0`, std-free
    advantages, unweighted Schulman KL `beta=0.015`, `lora_rank=32`, whole-group
    accumulation, gradient checkpointing, IS ESS guard; M2/M3/M6/R2).
  - Binding `G1` early-stop DEV gate (`net >= +3 AND p1 < 0.15` on `P5_DEV_GUARD 32`,
    `retention_ok`, zero `EVAL_CONFIRM` peek; R1) before spending Stage-B or EVAL!
  - Strict `p1 < 0.05` IUT confirmatory bar (`G2 > G0`, `G2 > G1`, `G2 > frozen_G0`,
    `G2 > placebo`, `G2_OOF >= G0_OOF`, `|r_adv| <= 0.15`; M5/M6) + 4-arm single-use
    blind external `environment-lab` lockbox (M1/R3).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges"), str(_THIS_DIR / "weight_editor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import grpo_trainer as gt  # noqa: E402
import held_out_retention as hor  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import phase5_think_tasks as p5  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"
FORK_ENDPOINT = "http://192.0.2.11:8102/v1"
G0_RAW_MODEL_DIR = "/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16"
G1_CLONE_DIR = "/workspace/models/nemotron-p5-g1-think"
G2_CLONE_DIR = "/workspace/models/nemotron-p5-g2-think"
FROZEN_CLONE_DIR = "/workspace/models/nemotron-p5-frozen-g0-think"
PLACEBO_CLONE_DIR = "/workspace/models/nemotron-p5-placebo-think"
REMOTE_WORK_P5 = "/workspace/nemotron-rsi-work/phase5_think"

GROUP_SIZE_G = 6
DEFAULT_SAMPLING_TEMP = 1.05
DEFAULT_KL_BETA = 0.015
DEFAULT_CLIP_EPS = 0.2
DEFAULT_IS_CAP = 2.0
DEFAULT_DR_GRPO_NORM_LEN = 384.0
DEFAULT_LORA_RANK = 32
DEFAULT_LORA_ALPHA = 64.0
DEFAULT_EXACT_S1 = 20
DEFAULT_EXACT_S2 = 16
MIN_G1_MIXED_GROUPS = 8
MIN_G2_MIXED_GROUPS = 8
MIN_FROZEN_MIXED_GROUPS = 4
MIN_DISTINCT_RATIO = 0.90  # AGENTS.md §7.2 (M4)
MAX_PLACEBO_ABS_CORR = 0.15  # M5
MIN_IS_ESS_RATIO = 0.25  # M6
MIN_G1_GUARD_NET_GAIN = 3  # R1
MAX_G1_GUARD_P1 = 0.15  # R1
MAX_SEQ_LEN = 2048  # M3
DEV_BUDGET_CAP_S = 7200.0
VAL_BUDGET_CAP_S = 7200.0


class Phase5Error(RuntimeError):
    """Structured Phase-5 error carrying an exact `E_*` error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _alpha_ssa_sha(ssa: str) -> str:
    reg_map: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok not in reg_map:
            reg_map[tok] = f"%r{len(reg_map)}"
        return reg_map[tok]

    lines = []
    for raw in ssa.strip().splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("fn "):
            s = re.sub(r"^fn\s+[A-Za-z_][A-Za-z0-9_]*", "fn _anon", s)
        lines.append(re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", _repl, s))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _write_split_manifest(tasks: Sequence[p5.Phase5ThinkTask], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            rec = {
                "id": t.task_id,
                "record_id": t.task_id,
                "split_id": t.split_id,
                "family": t.family,
                "tier": t.tier,
                "scope": t.case.scope,
                "prompt": t.format_solo_prompt(),
                "ssa": t.case.fixed_ssa,
                "alpha_ssa_sha256": _alpha_ssa_sha(t.case.fixed_ssa),
                "semantic_fingerprint": t.semantic_fingerprint,
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return lfr._sha256_file(out_path)


def _fetch_vllm_model_id(endpoint: str) -> str:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["data"][0]["id"])


def _chat_complete_unified(
    endpoint: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    seed: int = 20261205,
    logprobs: bool = False,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Single unified decode entry point (max_tokens=1024, enable_thinking=False, return_token_ids=True, M4)."""
    url = f"{endpoint.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": p5.P5_UNIFIED_MAX_TOKENS,
        "temperature": float(temperature),
        "seed": int(seed),
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": p5.P5_UNIFIED_ENABLE_THINKING},
    }
    if logprobs:
        body["logprobs"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    ch = payload["choices"][0]
    content = str(ch["message"].get("content") or "")
    finish_reason = str(ch.get("finish_reason") or "stop")
    raw_tids = ch.get("token_ids")
    if not isinstance(raw_tids, list) or len(raw_tids) == 0:
        raise Phase5Error("E_MISSING_TOKEN_IDS", "vLLM returned empty/missing raw token_ids")
    tids = [int(x) for x in raw_tids]
    has_think_id = (p5.P5_NEMOTRON_THINK_OPEN_ID in tids) or (p5.P5_NEMOTRON_THINK_CLOSE_ID in tids)
    beh_lps: list[float] | None = None
    if logprobs:
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        beh_lps = [float(x["logprob"]) for x in lp_items]
        if len(beh_lps) != len(tids):
            raise Phase5Error("E_GRPO_SHAPE_MISMATCH", f"token_ids len {len(tids)} != logprobs len {len(beh_lps)}")
    usage = payload.get("usage") or {}
    return {
        "content": content,
        "finish_reason": finish_reason,
        "token_ids": tids,
        "behavior_logprobs": beh_lps,
        "has_raw_think_token_id": has_think_id,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": len(tids),
    }


def _length_stats(lengths: Sequence[int]) -> dict[str, Any]:
    if not lengths:
        return {"avg": 0.0, "p95": 0, "max": 0}
    s = sorted(int(x) for x in lengths)
    p95 = s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]
    return {"avg": round(sum(s) / float(len(s)), 2), "p95": p95, "max": s[-1]}


def eval_oof_36_unified(endpoint: str, *, seed: int = 20261205, max_workers: int = 12) -> dict[str, Any]:
    """In-sample `P_null` chat anchor check (`OOF_36`) under unified 1024-tok raw-token-ID cap (M4)."""
    t0 = time.perf_counter()
    model_id = _fetch_vllm_model_id(endpoint)
    anchors = ec.build_chat_anchors_36()

    def _one(idx_a: tuple[int, Mapping[str, Any]]) -> tuple[str, bool, bool, bool, int]:
        idx, a = idx_a
        r = _chat_complete_unified(
            endpoint, model_id, list(a["messages"]), temperature=0.0, seed=seed + 40_000 + idx
        )
        ok = bool(bn.grade_oof_anchor_response(a, r["content"]))
        return str(a["id"]), ok, (r["finish_reason"].lower() == "length"), bool(r["has_raw_think_token_id"]), int(r["completion_tokens"])

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, enumerate(anchors)))
    per_id_ok = {aid: ok for aid, ok, _, _, _ in rows}
    passed = sum(1 for ok in per_id_ok.values() if ok)
    len_stops = sum(1 for _, _, ls, _, _ in rows if ls)
    think_hits = sum(1 for _, _, _, th, _ in rows if th)
    n = len(anchors)
    return {
        "n_tasks": n,
        "total": n,
        "passed": passed,
        "pass_rate": round(passed / float(n), 6) if n else 0.0,
        "per_id_ok": per_id_ok,
        "in_sample_pnull_anchors": True,
        "raw_think_token_hits": think_hits,
        "completion_length_stats": _length_stats([ln for _, _, _, _, ln in rows]),
        "truncation": {
            "total_calls": n,
            "length_stops": len_stops,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": round(len_stops / float(n), 6) if n else 0.0,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def eval_ret_24_unified(endpoint: str, *, seed: int = 20261205, max_workers: int = 12) -> dict[str, Any]:
    """Disjoint `RET_24` retention eval under unified 1024-tok raw-token-ID cap (M4)."""
    t0 = time.perf_counter()
    model_id = _fetch_vllm_model_id(endpoint)
    probes = hor.build_held_out_retention_24()

    def _one(idx_p: tuple[int, hor.RetentionTask]) -> tuple[str, str, bool, bool, bool, int]:
        idx, probe = idx_p
        msgs = [
            {"role": "system", "content": "Answer concisely and follow the requested output format exactly."},
            {"role": "user", "content": probe.prompt},
        ]
        r = _chat_complete_unified(
            endpoint, model_id, msgs, temperature=0.0, seed=seed + 60_000 + idx
        )
        ok = bool(probe.checker(r["content"]))
        return probe.task_id, probe.category, ok, (r["finish_reason"].lower() == "length"), bool(r["has_raw_think_token_id"]), int(r["completion_tokens"])

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, enumerate(probes)))
    per_id_ok = {pid: ok for pid, _, ok, _, _, _ in rows}
    by_cat: dict[str, dict[str, int]] = {}
    for _, cat, ok, _, _, _ in rows:
        st = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        st["total"] += 1
        st["passed"] += int(ok)
    passed = sum(1 for ok in per_id_ok.values() if ok)
    len_stops = sum(1 for _, _, _, ls, _, _ in rows if ls)
    think_hits = sum(1 for _, _, _, _, th, _ in rows if th)
    n = len(probes)
    return {
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(passed / float(n), 6) if n else 0.0,
        "by_category": by_cat,
        "per_id_ok": per_id_ok,
        "raw_think_token_hits": think_hits,
        "completion_length_stats": _length_stats([ln for _, _, _, _, _, ln in rows]),
        "truncation": {
            "total_calls": n,
            "length_stops": len_stops,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": round(len_stops / float(n), 6) if n else 0.0,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _eval_synth_split(
    endpoint: str,
    tasks: Sequence[p5.Phase5ThinkTask],
    *,
    max_workers: int = 16,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Deterministic `temp=0.0` `// PLAN` CoT synthesis evaluation with raw token-ID audit (M3/M4)."""
    t0 = time.perf_counter()
    model_id = _fetch_vllm_model_id(endpoint)

    def _one(task: p5.Phase5ThinkTask) -> tuple[str, int, str, bool, str, bool, bool, int]:
        r = _chat_complete_unified(
            endpoint,
            model_id,
            [
                {"role": "system", "content": p5.PLAN_COT_SYSTEM_PROMPT},
                {"role": "user", "content": task.format_solo_prompt()},
            ],
            temperature=0.0,
            seed=seed,
        )
        ssa = p5.extract_plan_cot_ssa(r["content"])
        v = verify_noble_ssa(
            ssa,
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        return (
            task.task_id,
            task.tier,
            task.family,
            bool(v.ok),
            str(v.err_code),
            (r["finish_reason"].lower() == "length"),
            bool(r["has_raw_think_token_id"]),
            int(r["completion_tokens"]),
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_task_ok = {tid: ok for tid, _, _, ok, _, _, _, _ in rows}
    err_counts: dict[str, int] = {}
    by_family: dict[str, dict[str, int]] = {}
    for _, _, fam, ok, code, _, _, _ in rows:
        err_counts[code] = err_counts.get(code, 0) + 1
        st = by_family.setdefault(fam, {"passed": 0, "total": 0})
        st["total"] += 1
        st["passed"] += int(ok)
    by_tier = {
        f"tier{tr}": {
            "passed": sum(1 for _, t_tr, _, ok, _, _, _, _ in rows if t_tr == tr and ok),
            "total": sum(1 for _, t_tr, _, _, _, _, _, _ in rows if t_tr == tr),
        }
        for tr in (2, 3)
    }
    oof_set = set(p5.P5_OOF_FAMILIES)
    in_fam_passed = sum(1 for _, _, fam, ok, _, _, _, _ in rows if fam not in oof_set and ok)
    in_fam_total = sum(1 for _, _, fam, _, _, _, _, _ in rows if fam not in oof_set)
    oof_fam_passed = sum(1 for _, _, fam, ok, _, _, _, _ in rows if fam in oof_set and ok)
    oof_fam_total = sum(1 for _, _, fam, _, _, _, _, _ in rows if fam in oof_set)
    passed = sum(1 for ok in per_task_ok.values() if ok)
    len_stops = sum(1 for _, _, _, _, _, ls, _, _ in rows if ls)
    think_hits = sum(1 for _, _, _, _, _, _, th, _ in rows if th)
    n = len(tasks)
    return {
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(passed / float(n), 6) if n else 0.0,
        "by_tier": by_tier,
        "by_family": by_family,
        "in_family": {"passed": in_fam_passed, "total": in_fam_total},
        "out_of_family_transfer": {"passed": oof_fam_passed, "total": oof_fam_total},
        "error_counts": err_counts,
        "raw_think_token_hits": think_hits,
        "completion_length_stats": _length_stats([ln for _, _, _, _, _, _, _, ln in rows]),
        "per_task_ok": per_task_ok,
        "truncation": {
            "total_calls": n,
            "length_stops": len_stops,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": round(len_stops / float(n), 6) if n else 0.0,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _paired_subset_mcnemar(
    cand_ok: Mapping[str, bool],
    base_ok: Mapping[str, bool],
    task_ids: Sequence[str],
) -> dict[str, Any]:
    n10 = sum(1 for k in task_ids if cand_ok.get(k, False) and not base_ok.get(k, False))
    n01 = sum(1 for k in task_ids if base_ok.get(k, False) and not cand_ok.get(k, False))
    n11 = sum(1 for k in task_ids if cand_ok.get(k, False) and base_ok.get(k, False))
    n00 = sum(1 for k in task_ids if not cand_ok.get(k, False) and not base_ok.get(k, False))
    return {
        "n_tasks": len(task_ids),
        "baseline_passed": n11 + n01,
        "candidate_passed": n11 + n10,
        "net_gain": n10 - n01,
        "n10_wins": n10,
        "n01_losses": n01,
        "n11_both": n11,
        "n00_neither": n00,
        "mcnemar_p1": rg.exact_mcnemar_one_sided(n10, n01),
    }


def _paired_mcnemar(cand_ok: Mapping[str, bool], base_ok: Mapping[str, bool]) -> dict[str, Any]:
    return _paired_subset_mcnemar(cand_ok, base_ok, sorted(base_ok.keys()))


def _gross_losses(cand_ok: Mapping[str, bool], base_ok: Mapping[str, bool]) -> int:
    return sum(1 for k, was_ok in base_ok.items() if was_ok and not cand_ok.get(k, False))


def _retention_check(
    cand_ret24: Mapping[str, Any],
    base_ret24: Mapping[str, Any],
    cand_oof: Mapping[str, Any],
    base_oof: Mapping[str, Any],
) -> dict[str, Any]:
    r24_losses = _gross_losses(cand_ret24["per_id_ok"], base_ret24["per_id_ok"])
    r24_net = int(cand_ret24["passed"]) - int(base_ret24["passed"])
    oof_losses = _gross_losses(cand_oof["per_id_ok"], base_oof["per_id_ok"])
    ok = (r24_net >= 0) and (r24_losses <= 1) and (oof_losses == 0)
    return {
        "ret24_disjoint_baseline": int(base_ret24["passed"]),
        "ret24_disjoint_candidate": int(cand_ret24["passed"]),
        "ret24_disjoint_net": r24_net,
        "ret24_disjoint_gross_losses": r24_losses,
        "oof36_insample_anchor_baseline": int(base_oof["passed"]),
        "oof36_insample_anchor_candidate": int(cand_oof["passed"]),
        "oof36_insample_anchor_gross_losses": oof_losses,
        "retention_ok": ok,
    }


def _sample_grpo_rollouts_split(
    endpoint: str,
    tasks: Sequence[p5.Phase5ThinkTask],
    *,
    out_rollouts_jsonl: Path,
    out_positive_lineage_jsonl: Path,
    gen_tag: str,
    group_size: int = GROUP_SIZE_G,
    sampling_temperature: float = DEFAULT_SAMPLING_TEMP,
    seed: int = 20261205,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Sample `N x G` `// PLAN` CoT rollouts capturing exact raw `token_ids` & `behavior_logprobs`."""
    t0 = time.perf_counter()
    model_id = _fetch_vllm_model_id(endpoint)

    def _one_rollout(job: tuple[int, p5.Phase5ThinkTask, int]) -> dict[str, Any]:
        t_idx, task, k = job
        prompt = task.format_solo_prompt()
        msgs = [
            {"role": "system", "content": p5.PLAN_COT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        roll_seed = int(seed) + t_idx * 1009 + k * 97
        r = _chat_complete_unified(
            endpoint, model_id, msgs, temperature=sampling_temperature, seed=roll_seed, logprobs=True
        )
        raw_content = str(r["content"])
        ssa = p5.extract_plan_cot_ssa(raw_content)
        v = verify_noble_ssa(
            ssa,
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        reward = 1.0 if bool(v.ok) else 0.0
        return {
            "id": f"p5-{gen_tag}-{task.task_id}-r{k}",
            "record_id": f"p5-{gen_tag}-{task.task_id}-r{k}",
            "group_id": task.task_id,
            "task_id": task.task_id,
            "rollout_index": k,
            "family": task.family,
            "tier": task.tier,
            "scope": task.case.scope,
            "prompt": prompt,
            "ssa": ssa.strip(),
            "alpha_ssa_sha256": _alpha_ssa_sha(ssa) if ssa.strip() else "",
            "raw_content": raw_content,
            "sampled_token_ids": r["token_ids"],
            "behavior_logprobs": r["behavior_logprobs"],
            "finish_reason": r["finish_reason"],
            "has_raw_think_token_id": r["has_raw_think_token_id"],
            "reward": reward,
            "err_code": str(v.err_code),
            "prompt_tokens": int(r["prompt_tokens"]),
            "completion_tokens": int(r["completion_tokens"]),
            "provenance": f"phase5_{gen_tag}_plan_cot_dr_grpo_rollout",
            "teacher_calls": 0,
            "messages": [
                {"role": "system", "content": p5.PLAN_COT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": raw_content},
            ],
        }

    jobs = [(idx, task, k) for idx, task in enumerate(tasks) for k in range(group_size)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        raw_rollouts = list(pool.map(_one_rollout, jobs))

    think_tok_hits = sum(1 for r in raw_rollouts if r["has_raw_think_token_id"])
    if think_tok_hits > 0:
        raise Phase5Error(
            "E_RAW_THINK_TOKEN_LEAK",
            f"{gen_tag}: {think_tok_hits}/{len(raw_rollouts)} rollouts emitted raw think ID 12/13",
        )

    # M2: Dr. GRPO std-free group advantages (`r_i - mean(r)`).
    kept_rollouts, adv_stats = gt.filter_and_attach_grpo_advantages(raw_rollouts, std_normalize=False)

    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in raw_rollouts:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    per_task_any_pass = {tid: any(float(x["reward"]) == 1.0 for x in rs) for tid, rs in by_task.items()}
    distinct_raw_outputs = sum(len({str(x["raw_content"]) for x in rs}) for rs in by_task.values())
    total_rollouts = len(raw_rollouts)
    distinct_ratio = round(distinct_raw_outputs / float(total_rollouts), 6) if total_rollouts else 0.0
    length_stops = sum(1 for r in raw_rollouts if str(r["finish_reason"]).lower() == "length")
    trunc_rate = round(length_stops / float(total_rollouts), 6) if total_rollouts else 0.0

    out_rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_rollouts_jsonl.open("w", encoding="utf-8") as f:
        for rec in kept_rollouts:
            clean = {k: v for k, v in rec.items() if k != "raw_content"}
            f.write(json.dumps(clean, sort_keys=True) + "\n")
    ds_sha = lfr._sha256_file(out_rollouts_jsonl)

    seen_alpha: set[str] = set()
    pos_lineage: list[dict[str, Any]] = []
    for rec in kept_rollouts:
        if float(rec["reward"]) == 1.0:
            asha = str(rec["alpha_ssa_sha256"])
            if asha and asha not in seen_alpha:
                seen_alpha.add(asha)
                pos_lineage.append(
                    {
                        "id": rec["id"],
                        "record_id": rec["record_id"],
                        "task_id": rec["task_id"],
                        "family": rec["family"],
                        "tier": rec["tier"],
                        "scope": rec["scope"],
                        "prompt": rec["prompt"],
                        "ssa": rec["ssa"],
                        "alpha_ssa_sha256": asha,
                        "teacher_calls": 0,
                        "provenance": rec["provenance"],
                    }
                )
    out_positive_lineage_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_positive_lineage_jsonl.open("w", encoding="utf-8") as f:
        for row in pos_lineage:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    mixed_families = sorted({str(r["family"]) for r in kept_rollouts})
    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "gen_tag": gen_tag,
        "n_tasks": len(tasks),
        "group_size": group_size,
        "sampling_temperature": float(sampling_temperature),
        "total_rollouts": total_rollouts,
        "distinct_raw_outputs": distinct_raw_outputs,
        "distinct_ratio": distinct_ratio,
        "pass_at_g_tasks": sum(1 for ok in per_task_any_pass.values() if ok),
        "per_task_any_pass": per_task_any_pass,
        "raw_think_token_hits": think_tok_hits,
        "completion_length_stats": _length_stats([int(r["completion_tokens"]) for r in raw_rollouts]),
        "truncation": {
            "total_calls": total_rollouts,
            "length_stops": length_stops,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": trunc_rate,
        },
        "mixed_variance_groups": adv_stats["mixed_variance_groups"],
        "all_pass_groups": adv_stats["all_pass_groups"],
        "all_fail_groups": adv_stats["all_fail_groups"],
        "excluded_length_rollouts": adv_stats["excluded_length_rollouts"],
        "kept_rollouts": adv_stats["kept_rollouts"],
        "positive_rollouts": adv_stats["positive_rollouts"],
        "negative_rollouts": adv_stats["negative_rollouts"],
        "distinct_mixed_families": len(mixed_families),
        "mixed_families": mixed_families,
        "unique_positive_lineage_count": len(pos_lineage),
        "dataset_path": str(out_rollouts_jsonl),
        "dataset_sha256": ds_sha,
        "positive_lineage_path": str(out_positive_lineage_jsonl),
        "worker_secs": wall_s,
    }


def _update_budget(ws: Path, stage_name: str, secs: float, *, bucket: str) -> dict[str, Any]:
    path = ws / "budget_ledger.json"
    if path.exists():
        ledger = _read_json(path)
    else:
        ledger = {
            "dev_cap_s": DEV_BUDGET_CAP_S,
            "val_cap_s": VAL_BUDGET_CAP_S,
            "dev_secs": 0.0,
            "val_secs": 0.0,
            "stages": {},
        }
    ledger["stages"][stage_name] = {"bucket": bucket, "secs": round(float(secs), 2), "ts_utc": _now_utc()}
    ledger["dev_secs"] = round(sum(float(v["secs"]) for v in ledger["stages"].values() if v["bucket"] == "dev"), 2)
    ledger["val_secs"] = round(sum(float(v["secs"]) for v in ledger["stages"].values() if v["bucket"] == "val"), 2)
    _write_json(path, ledger)
    return ledger


def _check_budget_headroom(ws: Path, *, bucket: str, min_remaining_s: float) -> None:
    path = ws / "budget_ledger.json"
    if not path.exists():
        return
    ledger = _read_json(path)
    used = float(ledger[f"{bucket}_secs"])
    cap = float(ledger[f"{bucket}_cap_s"])
    if (cap - used) < min_remaining_s:
        raise Phase5Error(
            "E_BUDGET_FAIL_FAST",
            f"Fail-fast {bucket.upper()} headroom check: used={used:.1f}s cap={cap:.1f}s need>={min_remaining_s:.1f}s",
        )


def _write_anchors(ws_dir: Path) -> tuple[Path, str]:
    anchors_path = ws_dir / "anchors_oof36.jsonl"
    if not anchors_path.exists():
        anchors = ec.build_chat_anchors_36()
        anchors_path.parent.mkdir(parents=True, exist_ok=True)
        with anchors_path.open("w", encoding="utf-8") as f:
            for a in anchors:
                f.write(json.dumps(a, sort_keys=True) + "\n")
    return anchors_path, lfr._sha256_file(anchors_path)


def _run_remote_grpo_manifest(
    ws: Path,
    manifest: Mapping[str, Any],
    *,
    manifest_name: str,
    receipt_name: str,
    clone_dirs_chmod: Sequence[str],
    files_to_sync: Sequence[tuple[Path, str]],
    ssh_timeout_s: int = 4200,
) -> dict[str, Any]:
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_P5}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_phase5/")
    for local_p, remote_rel in files_to_sync:
        lfr._rsync_to(local_p, lfr.FORK_HOST, f"{REMOTE_WORK_P5}/{remote_rel}")

    local_manifest = ws / manifest_name
    _write_json(local_manifest, manifest)
    lfr._rsync_to(local_manifest, lfr.FORK_HOST, f"{REMOTE_WORK_P5}/{manifest_name}")

    chmod_str = " ".join(clone_dirs_chmod)
    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --init --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT} "
        f"  -v /workspace/nemotron-rsi-work:/work "
        f"  --entrypoint bash "
        f"  {lfr.VLLM_IMAGE} -c '"
        f"    python3 /work/code_phase5/nemotron-rsi/weight_editor/grpo_trainer.py "
        f"      --manifest /work/phase5_think/{manifest_name} "
        f"      > /work/phase5_think/{receipt_name} && "
        f"    chmod -R a+rX {chmod_str}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_P5}/{receipt_name}")
    return json.loads(raw)


def _assert_clean_arm(tag: str, res: Mapping[str, Any]) -> None:
    if int(res.get("raw_think_token_hits", 0)) > 0:
        raise Phase5Error("E_RAW_THINK_TOKEN_LEAK", f"{tag}: raw_think_token_hits={res['raw_think_token_hits']}")
    if float(res["truncation"]["answer_trunc_rate"]) > 0.05:
        raise Phase5Error("VOID_HARNESS_DEFECT", f"{tag}: trunc={res['truncation']['answer_trunc_rate']} > 0.05")


# ---------------------------------------------------------------------------
# Lattice Stage Handlers
# ---------------------------------------------------------------------------

def cmd_baseline(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    out = ws / "stage_baseline.json"
    if out.exists() and not args.force:
        print(f"[phase5:baseline] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    dev_guard = p5.build_p5_dev_guard(32)
    eval_confirm = p5.build_p5_eval_confirm(96)
    _write_split_manifest(dev_guard, ws / "dev_guard_manifest.jsonl")
    _write_split_manifest(eval_confirm, ws / "eval_confirm_manifest.jsonl")
    _write_anchors(ws)

    rk_guard = p5.run_rule_kill_control(dev_guard)
    rk_eval = p5.run_rule_kill_control(eval_confirm)
    if not (rk_guard["rule_kill_ok"] and rk_eval["rule_kill_ok"]):
        raise Phase5Error("VOID_RULE_SOLVABLE", f"guard={rk_guard} eval={rk_eval}")

    # Reuse live nemotron-parent if already serving G0_raw, else start it cleanly!
    try:
        _fetch_vllm_model_id(PARENT_ENDPOINT)
        parent_pid = "existing_live"
    except Exception:
        pinfo = lfr._restart_vllm_container(
            lfr.PARENT_HOST, "nemotron-parent", 8101, G0_RAW_MODEL_DIR, wait_timeout_s=1200
        )
        parent_pid = str(pinfo["pid"])

    g0_index_sha = lfr._remote_model_index_sha(lfr.PARENT_HOST, G0_RAW_MODEL_DIR)
    g0_guard = _eval_synth_split(PARENT_ENDPOINT, dev_guard)
    _assert_clean_arm("g0_guard", g0_guard)
    if not (0.15 <= g0_guard["pass_rate"] <= 0.70):
        raise Phase5Error("E_DEV_BAND_OUT_OF_RANGE", f"G0_raw P5_DEV_GUARD pass_rate={g0_guard['pass_rate']} outside [0.15, 0.70]")

    g0_confirm = _eval_synth_split(PARENT_ENDPOINT, eval_confirm)
    _assert_clean_arm("g0_confirm", g0_confirm)
    g0_ret24 = eval_ret_24_unified(PARENT_ENDPOINT)
    _assert_clean_arm("g0_ret24", g0_ret24)
    g0_oof = eval_oof_36_unified(PARENT_ENDPOINT)
    _assert_clean_arm("g0_oof", g0_oof)

    payload = {
        "evaluated_at_utc": _now_utc(),
        "g0_model_dir": G0_RAW_MODEL_DIR,
        "g0_index_sha": g0_index_sha,
        "g0_pid": parent_pid,
        "rule_kill_control": {"dev_guard": rk_guard, "eval_confirm": rk_eval},
        "g0_guard": g0_guard,
        "g0_confirm": g0_confirm,
        "g0_ret24": g0_ret24,
        "g0_oof": g0_oof,
    }
    _write_json(out, payload)
    _update_budget(ws, "baseline", time.perf_counter() - t0, bucket="val")
    print(
        f"[phase5:baseline] G0_raw guard={g0_guard['passed']}/32 ({g0_guard['pass_rate']:.3f}, avg_tok={g0_guard['completion_length_stats']['avg']}) "
        f"confirm={g0_confirm['passed']}/96 (in={g0_confirm['in_family']['passed']}/72, oof={g0_confirm['out_of_family_transfer']['passed']}/24) "
        f"ret24={g0_ret24['passed']}/24 oof={g0_oof['passed']}/36",
        flush=True,
    )
    return 0


def cmd_rollout_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_g1.json"
    if out.exists() and not args.force:
        print(f"[phase5:rollout-g1] reusing {out}", flush=True)
        return 0

    dev_g1 = p5.build_p5_dev_grpo_g1(32)
    res = _sample_grpo_rollouts_split(
        PARENT_ENDPOINT,
        dev_g1,
        out_rollouts_jsonl=ws / "g1_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "g1_positive_lineage.jsonl",
        gen_tag="g1",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261205,
    )
    _write_json(out, res)
    _update_budget(ws, "rollout-g1", res["worker_secs"], bucket="dev")
    print(
        f"[phase5:rollout-g1] G0_raw 32x{GROUP_SIZE_G}=192 rollouts: mixed={res['mixed_variance_groups']}/32 "
        f"kept={res['kept_rollouts']} pass@G={res['pass_at_g_tasks']}/32 distinct={res['distinct_ratio']:.3f} "
        f"trunc={res['truncation']['answer_trunc_rate']:.3f} avg_tok={res['completion_length_stats']['avg']} secs={res['worker_secs']}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_G1_MIXED_GROUPS or res["distinct_mixed_families"] < 2:
        raise Phase5Error("E_G1_MIXED_FLOOR_FAIL", f"G1 mixed_groups={res['mixed_variance_groups']} (<{MIN_G1_MIXED_GROUPS})")
    if res["distinct_ratio"] < MIN_DISTINCT_RATIO:
        raise Phase5Error("E_LOW_DISTINCTNESS", f"G1 distinct_ratio={res['distinct_ratio']} < {MIN_DISTINCT_RATIO}")
    if float(res["truncation"]["answer_trunc_rate"]) > 0.05:
        raise Phase5Error("VOID_HARNESS_DEFECT", f"G1 rollout trunc={res['truncation']['answer_trunc_rate']} > 0.05")
    return 0


def cmd_train_guard_g1(args: argparse.Namespace) -> int:
    """Train G1_GRPO, evaluate strictly on DEV_GUARD(32)+RET24+OOF36 (ZERO EVAL peek), emit CONTINUE or STOP_DEV."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "gen1_dev_gate.json"
    if out.exists() and not args.force:
        dec = str(_read_json(out)["g1_dev_decision"])
        print(dec, end="", flush=True)
        return 0

    t0 = time.perf_counter()
    base = _read_json(ws / "stage_baseline.json")
    roll_g1 = _read_json(ws / "stage_rollout_g1.json")
    anchors_path, anchor_sha = _write_anchors(ws)
    plan_g1_path = ws / "plan_g1.json"
    g0_fork_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G0_RAW_MODEL_DIR)

    plan_g1 = lfr.author_autonomous_edit_plan(
        PARENT_ENDPOINT,
        plan_id="p5-gen1-plan-cot-dr-grpo",
        parent_model_sha256=g0_fork_sha,
        dataset_sha256=roll_g1["dataset_sha256"],
        anchor_set_sha256=anchor_sha,
        merge_scale=float(args.merge_scale),
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
        out_path=plan_g1_path,
    )
    manifest = {
        "parent_dir": G0_RAW_MODEL_DIR,
        "anchors": "/work/phase5_think/anchors_oof36.jsonl",
        "exact_steps": int(args.exact_steps),
        "lr": float(args.lr),
        "grad_accum": GROUP_SIZE_G,
        "clip_eps": DEFAULT_CLIP_EPS,
        "kl_beta": float(args.kl_beta),
        "is_weight_cap": DEFAULT_IS_CAP,
        "sampling_temperature": float(roll_g1["sampling_temperature"]),
        "max_seq_len": MAX_SEQ_LEN,
        "dr_grpo_norm_len": DEFAULT_DR_GRPO_NORM_LEN,
        "whole_group_accum": True,
        "gradient_checkpointing": True,
        "seed": 20261205,
        "max_gpu_seconds": 2400.0,
        "forbid_train_truncation": True,
        "overwrite_clone": True,
        "arms": [
            {
                "arm_id": "g1_grpo",
                "plan": "/work/phase5_think/plan_g1.json",
                "dataset": "/work/phase5_think/g1_grpo_rollouts.jsonl",
                "clone_dir": G1_CLONE_DIR,
                "is_off_policy": False,
            }
        ],
    }
    batch_rec = _run_remote_grpo_manifest(
        ws,
        manifest,
        manifest_name="stage_a_g1_manifest.json",
        receipt_name="stage_a_g1_receipt.json",
        clone_dirs_chmod=[G1_CLONE_DIR],
        files_to_sync=[
            (anchors_path, "anchors_oof36.jsonl"),
            (plan_g1_path, "plan_g1.json"),
            (Path(roll_g1["dataset_path"]), "g1_grpo_rollouts.jsonl"),
        ],
        ssh_timeout_s=2700,
    )
    train_s = time.perf_counter() - t0
    _update_budget(ws, "train-g1-grpo", train_s, bucket="dev")

    t_eval = time.perf_counter()
    fork_info = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200
    )
    g1_index_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G1_CLONE_DIR)
    dev_guard = p5.build_p5_dev_guard(32)
    g1_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    g1_ret24 = eval_ret_24_unified(FORK_ENDPOINT)
    g1_oof = eval_oof_36_unified(FORK_ENDPOINT)
    eval_s = time.perf_counter() - t_eval
    _update_budget(ws, "eval-g1-guard", eval_s, bucket="val")

    guard_mc = _paired_mcnemar(g1_guard["per_task_ok"], base["g0_guard"]["per_task_ok"])
    ret = _retention_check(g1_ret24, base["g0_ret24"], g1_oof, base["g0_oof"])
    clean_ok = (
        int(g1_guard["raw_think_token_hits"]) == 0
        and int(g1_ret24["raw_think_token_hits"]) == 0
        and int(g1_oof["raw_think_token_hits"]) == 0
        and float(g1_guard["truncation"]["answer_trunc_rate"]) <= 0.05
        and float(g1_ret24["truncation"]["answer_trunc_rate"]) <= 0.05
        and float(g1_oof["truncation"]["answer_trunc_rate"]) <= 0.05
    )
    g1_pass = (
        int(guard_mc["net_gain"]) >= MIN_G1_GUARD_NET_GAIN
        and float(guard_mc["mcnemar_p1"]) < MAX_G1_GUARD_P1
        and bool(ret["retention_ok"])
        and clean_ok
    )
    decision = "CONTINUE" if g1_pass else "STOP_DEV"

    payload = {
        "evaluated_at_utc": _now_utc(),
        "g1_dev_decision": decision,
        "g1_clone_dir": G1_CLONE_DIR,
        "g1_index_sha": g1_index_sha,
        "g1_pid": fork_info["pid"],
        "plan_g1": plan_g1,
        "train_receipt": batch_rec["arms"]["g1_grpo"],
        "g1_guard": g1_guard,
        "g1_guard_vs_g0": guard_mc,
        "g1_ret24": g1_ret24,
        "g1_oof": g1_oof,
        "retention": ret,
        "clean_ok": clean_ok,
    }
    _write_json(out, payload)
    print(
        f"[phase5:train-guard-g1] G1_GRPO guard={g1_guard['passed']}/32 vs G0={base['g0_guard']['passed']}/32 "
        f"({guard_mc['n10_wins']}W:{guard_mc['n01_losses']}L net={guard_mc['net_gain']:+d} p1={guard_mc['mcnemar_p1']:.4f}) "
        f"ret_ok={ret['retention_ok']} frob={batch_rec['arms']['g1_grpo']['total_delta_frob']:.3f} "
        f"kl={batch_rec['arms']['g1_grpo']['mean_final_kl']:.5f} -> {decision}",
        file=sys.stderr,
        flush=True,
    )
    print(decision, end="", flush=True)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    g1_gate = _read_json(ws / "gen1_dev_gate.json")
    base = _read_json(ws / "stage_baseline.json")
    ledger = _read_json(ws / "budget_ledger.json")
    final_rec = {
        "wave": "Nemotron-Think-RLVR-v1",
        "sealed_at_utc": _now_utc(),
        "verdict": "HOLD_STAY_DEV",
        "line_status": "PHASE5_THINK_RLVR_DEV_HOLD",
        "g1_dev_decision": "STOP_DEV",
        "stage_b_spent": False,
        "blind_lockbox_spent": False,
        "g0_guard_passed": base["g0_guard"]["passed"],
        "g1_guard_passed": g1_gate["g1_guard"]["passed"],
        "g1_guard_vs_g0": g1_gate["g1_guard_vs_g0"],
        "g1_retention": g1_gate["retention"],
        "budget_ledger": ledger,
    }
    _write_json(ws / "final_wave_receipt.json", final_rec)
    print(f"[phase5:dev-hold-seal] Sealed HOLD_STAY_DEV (0 Stage-B / 0 lockbox spend)", flush=True)
    return 0


def cmd_eval_g1_confirm(args: argparse.Namespace) -> int:
    """Evaluate ALREADY-HOT G1_GRPO on P5_EVAL_CONFIRM (96) only after passing g1-dev-gate."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "g1_confirm_eval.json"
    if out.exists() and not args.force:
        print(f"[phase5:eval-g1-confirm] reusing {out}", flush=True)
        return 0
    t0 = time.perf_counter()
    eval_confirm = p5.build_p5_eval_confirm(96)
    g1_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
    _assert_clean_arm("g1_confirm", g1_confirm)
    _write_json(out, {"evaluated_at_utc": _now_utc(), "g1_confirm": g1_confirm})
    _update_budget(ws, "eval-g1-confirm", time.perf_counter() - t0, bucket="val")
    print(
        f"[phase5:eval-g1-confirm] G1_GRPO confirm={g1_confirm['passed']}/96 "
        f"(in={g1_confirm['in_family']['passed']}/72, oof={g1_confirm['out_of_family_transfer']['passed']}/24)",
        flush=True,
    )
    return 0


def cmd_rollout_g2(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_g2.json"
    if out.exists() and not args.force:
        print(f"[phase5:rollout-g2] reusing {out}", flush=True)
        return 0
    dev_g2 = p5.build_p5_dev_grpo_g2(32)
    res = _sample_grpo_rollouts_split(
        FORK_ENDPOINT,
        dev_g2,
        out_rollouts_jsonl=ws / "g2_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "g2_positive_lineage.jsonl",
        gen_tag="g2",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261206,
    )
    _write_json(out, res)
    _update_budget(ws, "rollout-g2", res["worker_secs"], bucket="dev")
    print(
        f"[phase5:rollout-g2] G1_GRPO 32x{GROUP_SIZE_G}=192 Tier-3 rollouts: mixed={res['mixed_variance_groups']}/32 "
        f"kept={res['kept_rollouts']} pass@G={res['pass_at_g_tasks']}/32 distinct={res['distinct_ratio']:.3f} secs={res['worker_secs']}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_G2_MIXED_GROUPS or res["distinct_mixed_families"] < 2:
        raise Phase5Error("E_G2_MIXED_FLOOR_FAIL", f"G2 mixed_groups={res['mixed_variance_groups']} (<{MIN_G2_MIXED_GROUPS})")
    if res["distinct_ratio"] < MIN_DISTINCT_RATIO:
        raise Phase5Error("E_LOW_DISTINCTNESS", f"G2 distinct_ratio={res['distinct_ratio']} < {MIN_DISTINCT_RATIO}")
    if float(res["truncation"]["answer_trunc_rate"]) > 0.05:
        raise Phase5Error("VOID_HARNESS_DEFECT", f"G2 rollout trunc={res['truncation']['answer_trunc_rate']} > 0.05")
    return 0


def cmd_rollout_frozen_g0(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_frozen_g0.json"
    if out.exists() and not args.force:
        print(f"[phase5:rollout-frozen-g0] reusing {out}", flush=True)
        return 0
    dev_g2 = p5.build_p5_dev_grpo_g2(32)
    res = _sample_grpo_rollouts_split(
        PARENT_ENDPOINT,
        dev_g2,
        out_rollouts_jsonl=ws / "frozen_g0_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "frozen_g0_positive_lineage.jsonl",
        gen_tag="frozen_g0",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261206,  # Identical seed as G2!
    )
    _write_json(out, res)
    _update_budget(ws, "rollout-frozen-g0", res["worker_secs"], bucket="dev")
    print(
        f"[phase5:rollout-frozen-g0] G0_raw 32x{GROUP_SIZE_G}=192 Tier-3 rollouts: mixed={res['mixed_variance_groups']}/32 "
        f"kept={res['kept_rollouts']} pass@G={res['pass_at_g_tasks']}/32 distinct={res['distinct_ratio']:.3f} secs={res['worker_secs']}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_FROZEN_MIXED_GROUPS:
        raise Phase5Error("E_FROZEN_MIXED_FLOOR_FAIL", f"frozen_G0 mixed_groups={res['mixed_variance_groups']} (<{MIN_FROZEN_MIXED_GROUPS})")
    if float(res["truncation"]["answer_trunc_rate"]) > 0.05:
        raise Phase5Error("VOID_HARNESS_DEFECT", f"frozen_G0 rollout trunc={res['truncation']['answer_trunc_rate']} > 0.05")
    return 0


def cmd_prepare_stage_b(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_prep.json"
    if out.exists() and not args.force:
        print(f"[phase5:prepare-stage-b] reusing {out}", flush=True)
        return 0

    g1_gate = _read_json(ws / "gen1_dev_gate.json")
    roll_g2 = _read_json(ws / "stage_rollout_g2.json")
    roll_f0 = _read_json(ws / "stage_rollout_frozen_g0.json")
    _, anchor_sha = _write_anchors(ws)

    # Deduplicate Gen-2 positive lineage against Gen-1 for data-lab cross-gen audit
    g1_alpha = {
        json.loads(ln)["alpha_ssa_sha256"]
        for ln in (ws / "g1_positive_lineage.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    for src_name, dst_name in (
        ("g2_positive_lineage.jsonl", "g2_positive_lineage_clean.jsonl"),
        ("frozen_g0_positive_lineage.jsonl", "frozen_g0_positive_lineage_clean.jsonl"),
    ):
        clean_rows = []
        for ln in (ws / src_name).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["alpha_ssa_sha256"] not in g1_alpha:
                clean_rows.append(r)
        with (ws / dst_name).open("w", encoding="utf-8") as f:
            for r in clean_rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")

    # Build deterministic unbiased uniform reward-shuffled placebo with |r_adv| <= 0.15 (M5!)
    g2_recs = [json.loads(ln) for ln in (ws / "g2_grpo_rollouts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    placebo_recs, placebo_meta = gt.build_reward_shuffled_placebo_rollouts(
        g2_recs,
        seed=20261206,
        min_mixed_groups=MIN_FROZEN_MIXED_GROUPS,
        std_normalize=False,
        max_abs_corr=MAX_PLACEBO_ABS_CORR,
        max_seed_tries=32,
        provenance="phase5_dr_grpo_uniform_reward_placebo",
    )
    placebo_path = ws / "placebo_grpo_rollouts.jsonl"
    with placebo_path.open("w", encoding="utf-8") as f:
        for r in placebo_recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    placebo_sha = lfr._sha256_file(placebo_path)

    g1_index_sha = str(g1_gate["g1_index_sha"])
    plans = {}
    for arm_id, plan_id, ds_sha, plan_file in (
        ("g2_grpo", "p5-g2-think-stageB", roll_g2["dataset_sha256"], ws / "plan_g2.json"),
        ("frozen_g0_grpo", "p5-frozen-g0-think-stageB", roll_f0["dataset_sha256"], ws / "plan_frozen_g0.json"),
        ("placebo_grpo", "p5-placebo-think-stageB", placebo_sha, ws / "plan_placebo.json"),
    ):
        plans[arm_id] = lfr.author_autonomous_edit_plan(
            PARENT_ENDPOINT,
            plan_id=plan_id,
            parent_model_sha256=g1_index_sha,
            dataset_sha256=ds_sha,
            anchor_set_sha256=anchor_sha,
            merge_scale=float(args.merge_scale),
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            out_path=plan_file,
        )

    prep = {
        "prepared_at_utc": _now_utc(),
        "g1_index_sha": g1_index_sha,
        "placebo_meta": placebo_meta,
        "placebo_dataset_sha256": placebo_sha,
        "plans": {k: v["plan_id"] for k, v in plans.items()},
    }
    _write_json(out, prep)
    print(
        f"[phase5:prepare-stage-b] placebo seed={placebo_meta['permutation_seed']} "
        f"tries={placebo_meta['seed_tries_used']} r_adv={placebo_meta['realized_advantage_pearson_corr']:+.4f}",
        flush=True,
    )
    return 0


def cmd_train_stage_b(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_batch_receipt.json"
    if out.exists() and not args.force:
        print(f"[phase5:train-stage-b] reusing {out}", flush=True)
        return 0

    _check_budget_headroom(ws, bucket="dev", min_remaining_s=1500.0)
    t0 = time.perf_counter()
    roll_g2 = _read_json(ws / "stage_rollout_g2.json")
    anchors_path, _ = _write_anchors(ws)

    manifest = {
        "parent_dir": G1_CLONE_DIR,
        "anchors": "/work/phase5_think/anchors_oof36.jsonl",
        "exact_steps": int(args.exact_steps),
        "lr": float(args.lr),
        "grad_accum": GROUP_SIZE_G,
        "clip_eps": DEFAULT_CLIP_EPS,
        "kl_beta": float(args.kl_beta),
        "is_weight_cap": DEFAULT_IS_CAP,
        "sampling_temperature": float(roll_g2["sampling_temperature"]),
        "max_seq_len": MAX_SEQ_LEN,
        "dr_grpo_norm_len": DEFAULT_DR_GRPO_NORM_LEN,
        "whole_group_accum": True,
        "gradient_checkpointing": True,
        "seed": 20261206,
        "max_gpu_seconds": 3600.0,
        "forbid_train_truncation": True,
        "overwrite_clone": True,
        "arms": [
            {
                "arm_id": "g2_grpo",
                "plan": "/work/phase5_think/plan_g2.json",
                "dataset": "/work/phase5_think/g2_grpo_rollouts.jsonl",
                "clone_dir": G2_CLONE_DIR,
                "is_off_policy": False,
            },
            {
                "arm_id": "placebo_grpo",
                "plan": "/work/phase5_think/plan_placebo.json",
                "dataset": "/work/phase5_think/placebo_grpo_rollouts.jsonl",
                "clone_dir": PLACEBO_CLONE_DIR,
                "is_off_policy": False,
            },
            {
                "arm_id": "frozen_g0_grpo",
                "plan": "/work/phase5_think/plan_frozen_g0.json",
                "dataset": "/work/phase5_think/frozen_g0_grpo_rollouts.jsonl",
                "clone_dir": FROZEN_CLONE_DIR,
                "is_off_policy": True,
            },
        ],
    }
    batch_rec = _run_remote_grpo_manifest(
        ws,
        manifest,
        manifest_name="stage_b_manifest.json",
        receipt_name="stage_b_batch_receipt.json",
        clone_dirs_chmod=[G2_CLONE_DIR, PLACEBO_CLONE_DIR, FROZEN_CLONE_DIR],
        files_to_sync=[
            (anchors_path, "anchors_oof36.jsonl"),
            (ws / "plan_g2.json", "plan_g2.json"),
            (ws / "plan_placebo.json", "plan_placebo.json"),
            (ws / "plan_frozen_g0.json", "plan_frozen_g0.json"),
            (ws / "g2_grpo_rollouts.jsonl", "g2_grpo_rollouts.jsonl"),
            (ws / "placebo_grpo_rollouts.jsonl", "placebo_grpo_rollouts.jsonl"),
            (ws / "frozen_g0_grpo_rollouts.jsonl", "frozen_g0_grpo_rollouts.jsonl"),
        ],
        ssh_timeout_s=3900,
    )
    _write_json(out, batch_rec)
    _update_budget(ws, "train-stage-b-grpo-batch", time.perf_counter() - t0, bucket="dev")
    for aid, ar in batch_rec["arms"].items():
        print(
            f"[phase5:train-stage-b] {aid}: steps={ar['optimizer_updates']} frob={ar['total_delta_frob']:.4f} "
            f"kl={ar['mean_final_kl']:.5f} is_ess={ar['is_diagnostics']['is_ess_ratio']:.3f} "
            f"step0_diff={ar['step0_max_lp_diff']} secs={ar['elapsed_seconds']}",
            flush=True,
        )
    return 0


def cmd_eval_stage_b(args: argparse.Namespace) -> int:
    """Evaluate placebo -> frozen_G0 -> G2_GRPO LAST (keeping G2_GRPO HOT for lockbox, M1!)."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_evals.json"
    if out.exists() and not args.force:
        print(f"[phase5:eval-stage-b] reusing {out}", flush=True)
        return 0

    eval_confirm = p5.build_p5_eval_confirm(96)
    results: dict[str, Any] = {}
    # Order matters (M1): G2_GRPO LAST so it remains hot on gb10-node-2:8102 into blind lockbox!
    for arm_id, clone_dir in (
        ("placebo_grpo", PLACEBO_CLONE_DIR),
        ("frozen_g0_grpo", FROZEN_CLONE_DIR),
        ("g2_grpo", G2_CLONE_DIR),
    ):
        t0 = time.perf_counter()
        lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, clone_dir, wait_timeout_s=1200)
        c_res = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
        r_res = eval_ret_24_unified(FORK_ENDPOINT)
        o_res = eval_oof_36_unified(FORK_ENDPOINT)
        wall = round(time.perf_counter() - t0, 2)
        _update_budget(ws, f"eval-{arm_id}", wall, bucket="val")
        clone_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, clone_dir)
        results[arm_id] = {
            "clone_dir": clone_dir,
            "clone_sha256": clone_sha,
            "confirm": c_res,
            "ret24": r_res,
            "oof": o_res,
            "wall_s": wall,
        }
        print(
            f"[phase5:eval-stage-b] {arm_id}: confirm={c_res['passed']}/96 "
            f"(in={c_res['in_family']['passed']}/72, oof={c_res['out_of_family_transfer']['passed']}/24) "
            f"ret24={r_res['passed']}/24 oof={o_res['passed']}/36 "
            f"trunc={c_res['truncation']['answer_trunc_rate']:.3f} avg_tok={c_res['completion_length_stats']['avg']} wall={wall}s",
            flush=True,
        )
    _write_json(out, {"evaluated_at_utc": _now_utc(), "arms": results})
    return 0


def cmd_decision_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    base = _read_json(ws / "stage_baseline.json")
    g1_gate = _read_json(ws / "gen1_dev_gate.json")
    g1_conf = _read_json(ws / "g1_confirm_eval.json")["g1_confirm"]
    sb_prep = _read_json(ws / "stage_b_prep.json")
    sb_batch = _read_json(ws / "stage_b_batch_receipt.json")
    sb_evals = _read_json(ws / "stage_b_evals.json")["arms"]
    ledger = _read_json(ws / "budget_ledger.json")

    g0_ok = base["g0_confirm"]["per_task_ok"]
    g1_ok = g1_conf["per_task_ok"]
    g2_ok = sb_evals["g2_grpo"]["confirm"]["per_task_ok"]
    fr_ok = sb_evals["frozen_g0_grpo"]["confirm"]["per_task_ok"]
    pl_ok = sb_evals["placebo_grpo"]["confirm"]["per_task_ok"]

    eval_tasks = p5.build_p5_eval_confirm(96)
    oof_ids = [t.task_id for t in eval_tasks if t.family in set(p5.P5_OOF_FAMILIES)]
    in_ids = [t.task_id for t in eval_tasks if t.family not in set(p5.P5_OOF_FAMILIES)]
    t2_ids = [t.task_id for t in eval_tasks if t.tier == 2]
    t3_ids = [t.task_id for t in eval_tasks if t.tier == 3]

    mc_g2_g0 = _paired_mcnemar(g2_ok, g0_ok)
    mc_g2_g1 = _paired_mcnemar(g2_ok, g1_ok)
    mc_g2_fr = _paired_mcnemar(g2_ok, fr_ok)
    mc_g2_pl = _paired_mcnemar(g2_ok, pl_ok)
    mc_g2_oof = _paired_subset_mcnemar(g2_ok, g0_ok, oof_ids)
    mc_g2_in = _paired_subset_mcnemar(g2_ok, g0_ok, in_ids)
    mc_g2_t2 = _paired_subset_mcnemar(g2_ok, g0_ok, t2_ids)
    mc_g2_t3 = _paired_subset_mcnemar(g2_ok, g0_ok, t3_ids)

    ret_g1 = g1_gate["retention"]
    ret_g2 = _retention_check(sb_evals["g2_grpo"]["ret24"], base["g0_ret24"], sb_evals["g2_grpo"]["oof"], base["g0_oof"])

    # M6: check IS collapse confound on frozen_G0_GRPO
    fr_ess = float(sb_batch["arms"]["frozen_g0_grpo"]["is_diagnostics"]["is_ess_ratio"])
    is_collapse_confounded = (
        int(sb_evals["frozen_g0_grpo"]["confirm"]["passed"]) < int(g1_conf["passed"])
        and fr_ess < MIN_IS_ESS_RATIO
    )

    # M4/M5: check trunc <= 5% and raw think hits == 0 across ALL 5 arms
    all_5_clean = True
    for arm_res in (
        base["g0_confirm"],
        g1_conf,
        sb_evals["g2_grpo"]["confirm"],
        sb_evals["frozen_g0_grpo"]["confirm"],
        sb_evals["placebo_grpo"]["confirm"],
    ):
        if int(arm_res["raw_think_token_hits"]) > 0 or float(arm_res["truncation"]["answer_trunc_rate"]) > 0.05:
            all_5_clean = False

    placebo_r_ok = abs(float(sb_prep["placebo_meta"]["realized_advantage_pearson_corr"])) <= MAX_PLACEBO_ABS_CORR
    budgets_ok = float(ledger["dev_secs"]) <= DEV_BUDGET_CAP_S and float(ledger["val_secs"]) <= VAL_BUDGET_CAP_S

    clauses = {
        "g2_beats_g0_p05": mc_g2_g0["net_gain"] > 0 and mc_g2_g0["mcnemar_p1"] < 0.05,
        "g2_beats_g1_p05": mc_g2_g1["net_gain"] > 0 and mc_g2_g1["mcnemar_p1"] < 0.05,
        "g2_beats_frozen_p05": mc_g2_fr["net_gain"] > 0 and mc_g2_fr["mcnemar_p1"] < 0.05 and not is_collapse_confounded,
        "g2_beats_placebo_p05": mc_g2_pl["net_gain"] > 0 and mc_g2_pl["mcnemar_p1"] < 0.05 and placebo_r_ok,
        "oof_transfer_non_regression": mc_g2_oof["net_gain"] >= 0,
        "retention_ok_g1_g2": bool(ret_g1["retention_ok"]) and bool(ret_g2["retention_ok"]),
        "all_5_arms_clean_trunc_think": all_5_clean,
        "budgets_within_cap": budgets_ok,
    }
    decision = "PROMOTE" if all(clauses.values()) else "HOLD"
    payload = {
        "decided_at_utc": _now_utc(),
        "decision": decision,
        "clauses": clauses,
        "is_collapse_confounded": is_collapse_confounded,
        "frozen_is_ess_ratio": fr_ess,
        "paired_mcnemar": {
            "g2_vs_g0": mc_g2_g0,
            "g2_vs_g1": mc_g2_g1,
            "g2_vs_frozen": mc_g2_fr,
            "g2_vs_placebo": mc_g2_pl,
            "g2_vs_g0_in_family_72": mc_g2_in,
            "g2_vs_g0_oof_24": mc_g2_oof,
            "g2_vs_g0_tier2": mc_g2_t2,
            "g2_vs_g0_tier3": mc_g2_t3,
        },
        "retention": {"g1_grpo": ret_g1, "g2_grpo": ret_g2},
        "budget_ledger": ledger,
    }
    _write_json(ws / "decision_lockbox.json", payload)
    print(f"[phase5:decision-lockbox] decision={decision} clauses={clauses}", file=sys.stderr, flush=True)
    print(decision, end="", flush=True)
    return 0


def _collect_lockbox_responses(endpoint: str, public_tasks: Sequence[Mapping[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """Collect unified 1024-tok `// PLAN` CoT lockbox responses (M4 single-cap parity)."""
    model_id = _fetch_vllm_model_id(endpoint)

    def _one(idx_pt: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
        idx, pt = idx_pt
        tid = str(pt["task_id"])
        fn_name = str(pt.get("fn_name") or pt.get("function_name") or "")
        spec = str(pt.get("spec_text") or pt.get("spec_desc") or pt.get("spec") or "")
        raw_params = pt.get("param_names") or []
        param_decls = [f"{p if str(p).startswith('%') else '%' + str(p)}: i64" for p in raw_params]
        sig = f"fn {fn_name}({', '.join(param_decls)}) -> i64"
        usr = (
            f"TASK_ID={tid}\n"
            f"Function signature: {sig}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {spec}\n"
            "Write your concise `//` reasoning plan (3-5 lines), then the complete valid `noble-ssa/0` function."
        )
        r = _chat_complete_unified(
            endpoint,
            model_id,
            [{"role": "system", "content": p5.PLAN_COT_SYSTEM_PROMPT}, {"role": "user", "content": usr}],
            temperature=0.0,
            seed=seed + idx,
        )
        if r["has_raw_think_token_id"]:
            raise Phase5Error("E_RAW_THINK_TOKEN_LEAK", f"Lockbox task {tid} emitted raw think token ID")
        return {"task_id": tid, "ssa_source": p5.extract_plan_cot_ssa(r["content"]), "claimed_pass": False}

    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(_one, enumerate(public_tasks)))


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    """Single-use 4-arm blind external `environment-lab` lockbox (`G0`, `G2`, `frozen_G0`, `placebo`, M1/R3)."""
    ws = Path(args.ws_dir).resolve()
    sentinel = ws / "lockbox_minted.json"
    if sentinel.exists():
        raise Phase5Error("E_REFUSED_REROLL", f"lockbox sentinel already exists: {sentinel}")
    dec = _read_json(ws / "decision_lockbox.json")
    if dec.get("decision") != "PROMOTE":
        raise Phase5Error("E_REFUSED_LOCKBOX_ON_HOLD", f"decision={dec.get('decision')!r}")

    t0 = time.perf_counter()
    lockbox_root = ws / "external_lockbox"
    lockbox_id = f"envlab-noble-ssa0-p5-think-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    minted = elb.mint_lockbox(lockbox_root, lockbox_id=lockbox_id)
    _write_json(sentinel, {"minted_at_utc": _now_utc(), "lockbox_id": lockbox_id, "ledger_path": str(minted.ledger_path)})

    pub_tasks = list(minted.public_tasks["tasks"])
    g0_rec = _read_json(ws / "stage_baseline.json")
    ev = _read_json(ws / "stage_b_evals.json")["arms"]

    # M1: G0_raw is ALREADY hot on gb10-node-1:8101 AND G2_GRPO is ALREADY hot on gb10-node-2:8102!
    resp_g0 = _collect_lockbox_responses(PARENT_ENDPOINT, pub_tasks, seed=91_000)
    resp_g2 = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, seed=92_000)

    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, FROZEN_CLONE_DIR, wait_timeout_s=1200)
    resp_fr = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, seed=93_000)

    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, PLACEBO_CLONE_DIR, wait_timeout_s=1200)
    resp_pl = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, seed=94_000)

    sub_payload = elb.build_submission_payload(
        lockbox_id=lockbox_id,
        attempt_id="p5-think-g2-vs-g0-frozen-placebo-4arm",
        model_label="nemotron-3.5-lightning-30b-a3b-bf16",
        candidate_arm_id="g2_grpo",
        candidate_sha256=str(ev["g2_grpo"]["clone_sha256"]),
        root_arm_id="g0_raw",
        root_sha256=str(g0_rec["g0_index_sha"]),
        arms={"g0_raw": resp_g0, "g2_grpo": resp_g2},
        extra_arms=[
            {"arm_id": "frozen_g0_grpo", "model_sha256": str(ev["frozen_g0_grpo"]["clone_sha256"]), "responses": resp_fr},
            {"arm_id": "placebo_grpo", "model_sha256": str(ev["placebo_grpo"]["clone_sha256"]), "responses": resp_pl},
        ],
    )
    sub_path = lockbox_root / "submission_p5_4arm.json"
    _write_json(sub_path, sub_payload)
    graded = elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_1")
    replay_refused = False
    try:
        elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_2_refused")
    except elb.LockboxReplayRefusedError:
        replay_refused = True
    if not replay_refused:
        raise Phase5Error("VOID_LOCKBOX_REPLAY_NOT_REFUSED", "2nd replay was not refused!")

    _update_budget(ws, "envlab-blind-lockbox", time.perf_counter() - t0, bucket="val")
    ledger = _read_json(ws / "budget_ledger.json")

    # R3: strict p1 < 0.05 vs G0_raw, frozen_G0_GRPO, AND placebo_grpo + replay refused + budgets <= 7200s!
    extra_cmps = {c["arm_id"]: c for c in graded.aggregate_verdict.get("extra_arm_comparisons", [])}
    fr_cmp = extra_cmps.get("frozen_g0_grpo", {})
    pl_cmp = extra_cmps.get("placebo_grpo", {})
    p_fr = rg.exact_mcnemar_one_sided(int(fr_cmp.get("candidate_only_win", 0)), int(fr_cmp.get("arm_only_win", 0)))
    p_pl = rg.exact_mcnemar_one_sided(int(pl_cmp.get("candidate_only_win", 0)), int(pl_cmp.get("arm_only_win", 0)))
    confirmed = (
        bool(graded.passed)
        and replay_refused
        and p_fr < 0.05
        and p_pl < 0.05
        and float(ledger["val_secs"]) <= VAL_BUDGET_CAP_S
    )
    verdict = "WEIGHT_RSI_CONFIRMED" if confirmed else "HOLD_LOCKBOX_NOT_CONFIRMED"
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Nemotron-Think-RLVR-v1",
            "sealed_at_utc": _now_utc(),
            "verdict": verdict,
            "blind_lockbox_spent": True,
            "lockbox_id": lockbox_id,
            "lockbox_decision": graded.decision,
            "lockbox_passed_vs_g0": bool(graded.passed),
            "lockbox_p1_vs_frozen": p_fr,
            "lockbox_p1_vs_placebo": p_pl,
            "second_replay_refused": replay_refused,
            "aggregate_verdict": graded.aggregate_verdict,
            "budget_ledger": ledger,
        },
    )
    print(
        f"[phase5:envlab-blind-lockbox] verdict={verdict} g0_pass={graded.passed} "
        f"p_fr={p_fr:.4f} p_pl={p_pl:.4f} replay_refused={replay_refused}",
        flush=True,
    )
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dec = _read_json(ws / "decision_lockbox.json")
    ledger = _read_json(ws / "budget_ledger.json")
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Nemotron-Think-RLVR-v1",
            "sealed_at_utc": _now_utc(),
            "verdict": "HOLD_STAY_DEV",
            "line_status": "PHASE5_THINK_RLVR_HELD_PRE_LOCKBOX",
            "blind_lockbox_spent": False,
            "decision_lockbox": dec,
            "budget_ledger": ledger,
        },
    )
    print("[phase5:lockbox-held] Preserved blind 4-arm environment-lab lockbox 100% unspent", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nemotron-Think-RLVR-v1 Lattice Stage Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("baseline", "dev-hold-seal", "eval-g1-confirm", "eval-stage-b", "decision-lockbox", "envlab-blind-lockbox", "lockbox-held"):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")

    for name in ("rollout-g1", "rollout-g2", "rollout-frozen-g0"):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--sampling-temp", type=float, default=DEFAULT_SAMPLING_TEMP)
        p.add_argument("--force", action="store_true")

    p_g1 = sub.add_parser("train-guard-g1")
    p_g1.add_argument("--ws-dir", required=True)
    p_g1.add_argument("--merge-scale", type=float, default=1.0)
    p_g1.add_argument("--exact-steps", type=int, default=DEFAULT_EXACT_S1)
    p_g1.add_argument("--lr", type=float, default=3.0e-4)
    p_g1.add_argument("--kl-beta", type=float, default=DEFAULT_KL_BETA)
    p_g1.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    p_g1.add_argument("--lora-alpha", type=float, default=DEFAULT_LORA_ALPHA)
    p_g1.add_argument("--force", action="store_true")

    p_pb = sub.add_parser("prepare-stage-b")
    p_pb.add_argument("--ws-dir", required=True)
    p_pb.add_argument("--merge-scale", type=float, default=1.0)
    p_pb.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    p_pb.add_argument("--lora-alpha", type=float, default=DEFAULT_LORA_ALPHA)
    p_pb.add_argument("--force", action="store_true")

    p_sb = sub.add_parser("train-stage-b")
    p_sb.add_argument("--ws-dir", required=True)
    p_sb.add_argument("--exact-steps", type=int, default=DEFAULT_EXACT_S2)
    p_sb.add_argument("--lr", type=float, default=2.5e-4)
    p_sb.add_argument("--kl-beta", type=float, default=DEFAULT_KL_BETA)
    p_sb.add_argument("--force", action="store_true")

    ns = ap.parse_args(argv)
    dispatch = {
        "baseline": cmd_baseline,
        "rollout-g1": cmd_rollout_g1,
        "train-guard-g1": cmd_train_guard_g1,
        "dev-hold-seal": cmd_dev_hold_seal,
        "eval-g1-confirm": cmd_eval_g1_confirm,
        "rollout-g2": cmd_rollout_g2,
        "rollout-frozen-g0": cmd_rollout_frozen_g0,
        "prepare-stage-b": cmd_prepare_stage_b,
        "train-stage-b": cmd_train_stage_b,
        "eval-stage-b": cmd_eval_stage_b,
        "decision-lockbox": cmd_decision_lockbox,
        "envlab-blind-lockbox": cmd_envlab_blind_lockbox,
        "lockbox-held": cmd_lockbox_held,
    }
    return dispatch[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())
