#!/usr/bin/env python3
"""Atomic single-stage handlers for `workflows/nemotron-phase4-grpo-rlvr.ncl`.

Implements Stage-0 v2 Preregistration (`docs/prereg/nemotron35_phase4_grpo_rlvr.md`,
incorporating all independent adversarial review fixes `p4-rev-claude` `#533` M1-M7 & R1-R5):
  - Untouched public HF base root `G0_raw` (`nemotron-3.5-lightning-30b-a3b-bf16`).
  - Pure binary environment-verifier RLVR / GRPO (`r = all_correct in {0, 1}`,
    `teacher_calls = 0`, zero hand-set dense reward weights, Schulman KL `beta = 0.04`).
  - Exact raw vLLM `token_ids` (`sampled_token_ids`) & `behavior_logprobs` capture (M6),
    raw think token ID verification (`12 = <think>`, `13 = </think>` == 0), and
    step-0 on-policy parity check (`max|lp_new - lp_ref| < 1e-3`).
  - Decoupled PPO/GRPO with truncated IS (`cap = 2.0`) for off-policy `frozen_G0_GRPO` (M1).
  - Unbiased uniform within-group reward permutation placebo (`E[corr] == 0.0`, M2).
  - Strict fail-fast rollout floors (`>= 8` mixed groups for G1/G2, `>= 4` for frozen_G0, M3).
  - Hard-capped GPU step budgets (`S_1 = 24`, `S_2 = 20`) + shared `G2`/placebo ref logprobs (M4).
  - Brand-new strictly unseen OOF transfer families (`p4_oof_clamp_mux`, `p4_oof_bit_perm`)
    with explicit `G2_GRPO_OOF >= G0_raw_OOF` non-regression gate (M5).
  - Zero `EVAL_CONFIRM` peek during G1 promotion (`train-eval-g1` gates strictly on
    `P4_DEV_GUARD` + retention BEFORE evaluating `G1_GRPO` on `P4_EVAL_CONFIRM`, M7).
  - 4-arm single-use blind external `environment-lab @ e2a873d` lockbox with 2nd replay refusal.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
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
import phase4_rlvr_tasks as p4  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"
FORK_ENDPOINT = "http://192.0.2.11:8102/v1"
G0_RAW_MODEL_DIR = "/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16"
G1_CLONE_DIR = "/workspace/models/nemotron-p4-g1-grpo"
G2_CLONE_DIR = "/workspace/models/nemotron-p4-g2-grpo"
FROZEN_CLONE_DIR = "/workspace/models/nemotron-p4-frozen-g0-grpo"
PLACEBO_CLONE_DIR = "/workspace/models/nemotron-p4-placebo-grpo"
REMOTE_WORK_P4 = "/workspace/nemotron-rsi-work/phase4"

GROUP_SIZE_G = 6
DEFAULT_SAMPLING_TEMP = 1.1
DEFAULT_KL_BETA = 0.04
DEFAULT_CLIP_EPS = 0.2
DEFAULT_IS_CAP = 2.0
DEFAULT_EXACT_S1 = 24
DEFAULT_EXACT_S2 = 20
MIN_G1_MIXED_GROUPS = 8
MIN_G2_MIXED_GROUPS = 8
MIN_FROZEN_MIXED_GROUPS = 4
MIN_G1_GUARD_NET_GAIN = 3
MAX_SEQ_LEN = 2048
DEV_BUDGET_CAP_S = 7200.0
VAL_BUDGET_CAP_S = 7200.0


class Phase4Error(RuntimeError):
    """Structured Phase-4 error carrying an exact `E_*` error code."""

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

    lines: list[str] = []
    for raw in ssa.strip().splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("fn "):
            s = re.sub(r"^fn\s+[A-Za-z_][A-Za-z0-9_]*", "fn _anon", s)
        lines.append(re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", _repl, s))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _write_split_manifest(tasks: Sequence[p4.Phase4RlvrTask], out_path: Path) -> str:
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


def _complete_unified(
    client: bn.LiveNemotronClient,
    role: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    seed: int = 20261204,
) -> bn.CompletionResponse:
    """Single unified deterministic eval decode entry point (768 tokens, no_think)."""
    return client.complete(
        role,
        messages,
        max_tokens=p4.P4_UNIFIED_MAX_TOKENS,
        temperature=temperature,
        seed=seed,
    )


def eval_oof_36_unified(endpoint: str, *, seed: int = 20261204, max_workers: int = 8) -> dict[str, Any]:
    """In-sample `P_null` chat anchor check (`OOF_36`) under the exact unified 768-token cap."""
    t0 = time.perf_counter()
    anchors = ec.build_chat_anchors_36()
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=120.0,
        enable_thinking=p4.P4_UNIFIED_ENABLE_THINKING,
    )

    def _one(idx_a: tuple[int, Mapping[str, Any]]) -> tuple[str, bool]:
        idx, a = idx_a
        aid = str(a["id"])
        msgs = list(a["messages"])
        r = _complete_unified(client, "p4_oof36_anchor", msgs, temperature=0.0, seed=seed + 40_000 + idx)
        ok = bool(bn.grade_oof_anchor_response(a, r.content))
        return aid, ok

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, enumerate(anchors)))
    per_id_ok = {aid: ok for aid, ok in rows}
    passed = sum(1 for ok in per_id_ok.values() if ok)
    return {
        "n_tasks": len(anchors),
        "total": len(anchors),
        "passed": passed,
        "pass_rate": round(passed / len(anchors), 6) if anchors else 0.0,
        "per_id_ok": per_id_ok,
        "in_sample_pnull_anchors": True,
        "truncation": client.truncation.to_dict(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _eval_synth_split(
    endpoint: str,
    tasks: Sequence[p4.Phase4RlvrTask],
    *,
    max_workers: int = 12,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Deterministic `temp=0.0` from-scratch `noble-ssa/0` synthesis evaluation."""
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=180.0,
        enable_thinking=p4.P4_UNIFIED_ENABLE_THINKING,
    )

    def _one(task: p4.Phase4RlvrTask) -> tuple[str, int, str, bool, str, bool]:
        r = _complete_unified(
            client,
            "p4_solo",
            [
                {"role": "system", "content": p4.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": task.format_solo_prompt()},
            ],
            temperature=0.0,
            seed=seed,
        )
        ssa = bn.extract_noble_ssa_function(r.content)
        v = verify_noble_ssa(
            ssa,
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        return task.task_id, task.tier, task.family, bool(v.ok), str(v.err_code), ("<think>" in r.content)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_task_ok = {tid: ok for tid, _, _, ok, _, _ in rows}
    err_counts: dict[str, int] = {}
    by_family: dict[str, dict[str, int]] = {}
    for _, _, fam, ok, code, _ in rows:
        err_counts[code] = err_counts.get(code, 0) + 1
        st = by_family.setdefault(fam, {"passed": 0, "total": 0})
        st["total"] += 1
        st["passed"] += int(ok)
    by_tier = {
        f"tier{tr}": {
            "passed": sum(1 for _, t_tr, _, ok, _, _ in rows if t_tr == tr and ok),
            "total": sum(1 for _, t_tr, _, _, _, _ in rows if t_tr == tr),
        }
        for tr in (2, 3)
    }
    oof_set = set(p4.P4_OOF_FAMILIES)
    in_fam_passed = sum(1 for _, _, fam, ok, _, _ in rows if fam not in oof_set and ok)
    in_fam_total = sum(1 for _, _, fam, _, _, _ in rows if fam not in oof_set)
    oof_fam_passed = sum(1 for _, _, fam, ok, _, _ in rows if fam in oof_set and ok)
    oof_fam_total = sum(1 for _, _, fam, _, _, _ in rows if fam in oof_set)
    passed = sum(1 for ok in per_task_ok.values() if ok)
    think_leaks = sum(1 for _, _, _, _, _, leak in rows if leak)
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "by_tier": by_tier,
        "by_family": by_family,
        "in_family": {"passed": in_fam_passed, "total": in_fam_total},
        "out_of_family_transfer": {"passed": oof_fam_passed, "total": oof_fam_total},
        "error_code_counts": err_counts,
        "think_tag_leaks": think_leaks,
        "per_task_ok": per_task_ok,
        "truncation": client.truncation.to_dict(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _paired_subset_mcnemar(
    cand_ok: Mapping[str, bool],
    base_ok: Mapping[str, bool],
    task_ids: Sequence[str],
) -> dict[str, Any]:
    n10 = sum(1 for tid in task_ids if cand_ok.get(tid, False) and not base_ok.get(tid, False))
    n01 = sum(1 for tid in task_ids if not cand_ok.get(tid, False) and base_ok.get(tid, False))
    n11 = sum(1 for tid in task_ids if cand_ok.get(tid, False) and base_ok.get(tid, False))
    n00 = sum(1 for tid in task_ids if not cand_ok.get(tid, False) and not base_ok.get(tid, False))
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


def _fetch_vllm_model_id(endpoint: str) -> str:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["data"][0]["id"])


def _sample_grpo_rollouts_split(
    endpoint: str,
    tasks: Sequence[p4.Phase4RlvrTask],
    *,
    out_rollouts_jsonl: Path,
    out_positive_lineage_jsonl: Path,
    gen_tag: str,
    group_size: int = GROUP_SIZE_G,
    sampling_temperature: float = DEFAULT_SAMPLING_TEMP,
    seed: int = 20261204,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Sample `N x G` GRPO rollouts capturing exact `sampled_token_ids` & `behavior_logprobs` (M6)."""
    t0 = time.perf_counter()
    model_id = _fetch_vllm_model_id(endpoint)
    url = f"{endpoint.rstrip('/')}/chat/completions"

    def _one_rollout(job: tuple[int, p4.Phase4RlvrTask, int]) -> dict[str, Any]:
        t_idx, task, k = job
        prompt = task.format_solo_prompt()
        msgs = [
            {"role": "system", "content": p4.SOLO_SYNTH_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        roll_seed = int(seed) + t_idx * 1009 + k * 97
        body = {
            "model": model_id,
            "messages": msgs,
            "max_tokens": p4.P4_UNIFIED_MAX_TOKENS,
            "temperature": float(sampling_temperature),
            "seed": roll_seed,
            "logprobs": True,
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": p4.P4_UNIFIED_ENABLE_THINKING},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        ch = payload["choices"][0]
        raw_content = str(ch["message"].get("content") or "")
        finish_reason = str(ch.get("finish_reason") or "stop")
        raw_tids = ch.get("token_ids")
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        beh_lps = [float(x["logprob"]) for x in lp_items]

        if not isinstance(raw_tids, list) or len(raw_tids) == 0:
            raise Phase4Error("E_MISSING_TOKEN_IDS", f"vLLM returned empty/missing token_ids for {task.task_id}#{k}")
        if len(raw_tids) != len(beh_lps):
            raise Phase4Error(
                "E_GRPO_SHAPE_MISMATCH",
                f"vLLM token_ids len {len(raw_tids)} != logprobs len {len(beh_lps)} for {task.task_id}#{k}",
            )
        tids = [int(x) for x in raw_tids]
        has_think_tok = (p4.P4_NEMOTRON_THINK_OPEN_ID in tids) or (p4.P4_NEMOTRON_THINK_CLOSE_ID in tids)

        ssa = bn.extract_noble_ssa_function(raw_content)
        v = verify_noble_ssa(
            ssa,
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        reward = 1.0 if bool(v.ok) else 0.0
        usage = payload.get("usage") or {}
        return {
            "id": f"p4-{gen_tag}-{task.task_id}-r{k}",
            "record_id": f"p4-{gen_tag}-{task.task_id}-r{k}",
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
            "sampled_token_ids": tids,
            "behavior_logprobs": beh_lps,
            "finish_reason": finish_reason,
            "has_raw_think_token_id": has_think_tok,
            "reward": reward,
            "err_code": str(v.err_code),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", len(tids))),
            "provenance": f"phase4_{gen_tag}_binary_rlvr_rollout",
            "teacher_calls": 0,
            "messages": [
                {"role": "system", "content": p4.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": raw_content},
            ],
        }

    jobs = [(idx, task, k) for idx, task in enumerate(tasks) for k in range(group_size)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        raw_rollouts = list(pool.map(_one_rollout, jobs))

    think_tok_hits = sum(1 for r in raw_rollouts if r["has_raw_think_token_id"])
    if think_tok_hits > 0:
        raise Phase4Error("E_RAW_THINK_TOKEN_LEAK", f"{gen_tag}: {think_tok_hits}/{len(raw_rollouts)} rollouts emitted raw think ID 12/13")

    kept_rollouts, adv_stats = gt.filter_and_attach_grpo_advantages(raw_rollouts)

    # Per-task pass@G and distinctness stats
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in raw_rollouts:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    per_task_any_pass = {tid: any(float(x["reward"]) == 1.0 for x in rs) for tid, rs in by_task.items()}
    distinct_raw_outputs = sum(len({str(x["raw_content"]) for x in rs}) for rs in by_task.values())
    total_rollouts = len(raw_rollouts)
    distinct_ratio = round(distinct_raw_outputs / float(total_rollouts), 6) if total_rollouts else 0.0
    length_stops = sum(1 for r in raw_rollouts if str(r["finish_reason"]).lower() == "length")
    trunc_rate = round(length_stops / float(total_rollouts), 6) if total_rollouts else 0.0

    # Write GRPO training JSONL (kept mixed-variance rollouts with exact advantages + token IDs + behavior_logprobs)
    out_rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_rollouts_jsonl.open("w", encoding="utf-8") as f:
        for rec in kept_rollouts:
            # Drop verbose raw_content duplicate (already in messages[-1]['content']) to keep JSONL tidy
            clean = {k: v for k, v in rec.items() if k != "raw_content"}
            f.write(json.dumps(clean, sort_keys=True) + "\n")
    ds_sha = lfr._sha256_file(out_rollouts_jsonl)

    # Write positive-SSA lineage file (unique alpha_ssa_sha256) for Rust `data-lab audit-multigen-lineage`
    seen_alpha: set[str] = set()
    pos_lineage: list[dict[str, Any]] = []
    mixed_fams: dict[str, int] = {}
    for rec in kept_rollouts:
        fam = str(rec["family"])
        mixed_fams[fam] = mixed_fams.get(fam, 0) + 1
    for rec in raw_rollouts:
        if float(rec["reward"]) != 1.0 or not rec["ssa"]:
            continue
        a_sha = str(rec["alpha_ssa_sha256"])
        if a_sha in seen_alpha:
            continue
        seen_alpha.add(a_sha)
        pos_lineage.append(
            {
                "id": rec["id"],
                "record_id": rec["record_id"],
                "family": rec["family"],
                "tier": rec["tier"],
                "scope": rec["scope"],
                "prompt": rec["prompt"],
                "ssa": rec["ssa"],
                "alpha_ssa_sha256": a_sha,
                "teacher_calls": 0,
            }
        )
    out_positive_lineage_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_positive_lineage_jsonl.open("w", encoding="utf-8") as f:
        for rec in pos_lineage:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "gen_tag": gen_tag,
        "split_id": tasks[0].split_id if tasks else "",
        "n_tasks": len(tasks),
        "group_size": group_size,
        "sampling_temperature": float(sampling_temperature),
        "total_rollouts": total_rollouts,
        "total_passed_rollouts": sum(1 for r in raw_rollouts if float(r["reward"]) == 1.0),
        "pass_at_g_tasks": sum(1 for ok in per_task_any_pass.values() if ok),
        "distinct_raw_outputs": distinct_raw_outputs,
        "distinct_ratio": distinct_ratio,
        "raw_think_token_hits": think_tok_hits,
        "truncation": {
            "total_calls": total_rollouts,
            "length_stops": length_stops,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": trunc_rate,
        },
        "advantage_stats": adv_stats,
        "mixed_variance_groups": int(adv_stats["mixed_variance_groups"]),
        "kept_rollouts": int(adv_stats["kept_rollouts"]),
        "distinct_mixed_families": len(mixed_fams),
        "mixed_rollouts_by_family": mixed_fams,
        "positive_unique_ssa_count": len(pos_lineage),
        "per_task_pass_at_g": per_task_any_pass,
        "dataset_path": str(out_rollouts_jsonl),
        "dataset_sha256": ds_sha,
        "positive_lineage_path": str(out_positive_lineage_jsonl),
        "positive_lineage_sha256": lfr._sha256_file(out_positive_lineage_jsonl),
        "total_prompt_tokens": sum(int(r["prompt_tokens"]) for r in raw_rollouts),
        "total_completion_tokens": sum(int(r["completion_tokens"]) for r in raw_rollouts),
        "teacher_calls": 0,
        "worker_secs": round(time.perf_counter() - t0, 2),
    }


def _update_budget(ws_dir: Path, stage_name: str, secs: float, *, bucket: str) -> dict[str, Any]:
    path = ws_dir / "budget_ledger.json"
    ledger = _read_json(path) if path.exists() else {
        "dev_cap_s": DEV_BUDGET_CAP_S,
        "val_cap_s": VAL_BUDGET_CAP_S,
        "dev_secs": 0.0,
        "val_secs": 0.0,
        "stages": {},
    }
    ledger["stages"][stage_name] = {"bucket": bucket, "secs": round(secs, 2), "ts_utc": _now_utc()}
    ledger["dev_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "dev"), 2)
    ledger["val_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "val"), 2)
    _write_json(path, ledger)
    if ledger["dev_secs"] > ledger["dev_cap_s"]:
        raise Phase4Error("E_DEV_CAP_EXCEEDED", f"DEV compute cap exceeded: {ledger['dev_secs']}s > {ledger['dev_cap_s']}s")
    if ledger["val_secs"] > ledger["val_cap_s"]:
        raise Phase4Error("E_VAL_CAP_EXCEEDED", f"VAL compute cap exceeded: {ledger['val_secs']}s > {ledger['val_cap_s']}s")
    return ledger


def _check_budget_headroom(ws_dir: Path, *, bucket: str, min_remaining_s: float) -> None:
    path = ws_dir / "budget_ledger.json"
    if not path.exists():
        return
    ledger = _read_json(path)
    used = float(ledger[f"{bucket}_secs"])
    cap = float(ledger[f"{bucket}_cap_s"])
    if (cap - used) < min_remaining_s:
        raise Phase4Error(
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
    """Sync code/inputs to `gb10-node-2`, run `grpo_trainer.py --manifest` under `--network none`, fetch receipt."""
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_P4}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_phase4/")
    for local_p, remote_rel in files_to_sync:
        lfr._rsync_to(local_p, lfr.FORK_HOST, f"{REMOTE_WORK_P4}/{remote_rel}")

    local_manifest = ws / manifest_name
    _write_json(local_manifest, manifest)
    lfr._rsync_to(local_manifest, lfr.FORK_HOST, f"{REMOTE_WORK_P4}/{manifest_name}")

    chmod_str = " ".join(clone_dirs_chmod)
    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT} "
        f"  -v /workspace/nemotron-rsi-work:/work "
        f"  --entrypoint bash "
        f"  {lfr.VLLM_IMAGE} -c '"
        f"    python3 /work/code_phase4/nemotron-rsi/weight_editor/grpo_trainer.py "
        f"      --manifest /work/phase4/{manifest_name} "
        f"      > /work/phase4/{receipt_name} && "
        f"    chmod -R a+rX {chmod_str}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_P4}/{receipt_name}")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Stage handlers (invoked 1-to-1 by Lattice Nickel DAG nodes)
# ---------------------------------------------------------------------------

def cmd_baseline(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    out = ws / "stage_baseline.json"
    if out.exists() and not args.force:
        print(f"[phase4:baseline] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    dev_guard = p4.build_p4_dev_guard(48)
    eval_confirm = p4.build_p4_eval_confirm(128)
    _write_split_manifest(dev_guard, ws / "dev_guard_manifest.jsonl")
    _write_split_manifest(eval_confirm, ws / "eval_confirm_manifest.jsonl")
    _write_anchors(ws)

    rk_guard = p4.run_rule_kill_control(dev_guard)
    rk_eval = p4.run_rule_kill_control(eval_confirm)
    if not (rk_guard["rule_kill_ok"] and rk_eval["rule_kill_ok"]):
        raise Phase4Error("VOID_RULE_SOLVABLE", f"guard={rk_guard} eval={rk_eval}")

    parent_info = lfr._restart_vllm_container(
        lfr.PARENT_HOST, "nemotron-parent", 8101, G0_RAW_MODEL_DIR, wait_timeout_s=1200
    )
    g0_index_sha = lfr._remote_model_index_sha(lfr.PARENT_HOST, G0_RAW_MODEL_DIR)
    g0_guard = _eval_synth_split(PARENT_ENDPOINT, dev_guard)
    if not (0.15 <= g0_guard["pass_rate"] <= 0.70):
        raise Phase4Error("E_DEV_BAND_OUT_OF_RANGE", f"G0_raw DEV_GUARD pass_rate={g0_guard['pass_rate']} outside [0.15, 0.70]")
    g0_confirm = _eval_synth_split(PARENT_ENDPOINT, eval_confirm)
    g0_ret24 = hor.eval_held_out_retention_24(PARENT_ENDPOINT)
    g0_oof = eval_oof_36_unified(PARENT_ENDPOINT)

    payload = {
        "evaluated_at_utc": _now_utc(),
        "g0_model_dir": G0_RAW_MODEL_DIR,
        "g0_index_sha": g0_index_sha,
        "g0_pid": parent_info["pid"],
        "rule_kill_control": {"dev_guard": rk_guard, "eval_confirm": rk_eval},
        "g0_guard": g0_guard,
        "g0_confirm": g0_confirm,
        "g0_ret24": g0_ret24,
        "g0_oof": g0_oof,
    }
    _write_json(out, payload)
    _update_budget(ws, "baseline", time.perf_counter() - t0, bucket="val")
    print(
        f"[phase4:baseline] G0_raw guard={g0_guard['passed']}/48 ({g0_guard['pass_rate']:.3f}) "
        f"confirm={g0_confirm['passed']}/128 (in={g0_confirm['in_family']['passed']}/96, "
        f"oof_transfer={g0_confirm['out_of_family_transfer']['passed']}/32) "
        f"ret24={g0_ret24['passed']}/24 oof={g0_oof['passed']}/36",
        flush=True,
    )
    return 0


def cmd_rollout_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_g1.json"
    if out.exists() and not args.force:
        print(f"[phase4:rollout-g1] reusing {out}", flush=True)
        return 0

    dev_g1 = p4.build_p4_dev_grpo_g1(40)
    res = _sample_grpo_rollouts_split(
        PARENT_ENDPOINT,
        dev_g1,
        out_rollouts_jsonl=ws / "g1_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "g1_positive_lineage.jsonl",
        gen_tag="g1",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261204,
    )
    _write_json(out, res)
    _update_budget(ws, "rollout-g1", res["worker_secs"], bucket="dev")
    print(
        f"[phase4:rollout-g1] G0_raw on 40x{GROUP_SIZE_G}=240 rollouts (temp={args.sampling_temp}): "
        f"mixed={res['mixed_variance_groups']}/40 kept={res['kept_rollouts']} "
        f"pass@G={res['pass_at_g_tasks']}/40 distinct={res['distinct_ratio']:.3f} "
        f"trunc={res['truncation']['answer_trunc_rate']:.3f} secs={res['worker_secs']}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_G1_MIXED_GROUPS or res["distinct_mixed_families"] < 2:
        raise Phase4Error(
            "E_G1_MIXED_FLOOR_FAIL",
            f"G1 mixed_groups={res['mixed_variance_groups']} (<{MIN_G1_MIXED_GROUPS}) or families={res['distinct_mixed_families']} (<2)",
        )
    if res["distinct_ratio"] < 0.80:
        raise Phase4Error("E_LOW_DISTINCTNESS", f"G1 distinct_ratio={res['distinct_ratio']} < 0.80")
    return 0


def cmd_train_eval_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "gen1_receipt.json"
    if out.exists() and not args.force:
        print(f"[phase4:train-eval-g1] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    base = _read_json(ws / "stage_baseline.json")
    roll_g1 = _read_json(ws / "stage_rollout_g1.json")
    anchors_path, anchor_sha = _write_anchors(ws)
    plan_g1_path = ws / "plan_g1.json"
    g0_fork_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G0_RAW_MODEL_DIR)

    plan_g1 = lfr.author_autonomous_edit_plan(
        PARENT_ENDPOINT,
        plan_id="p4-gen1-grpo-rlvr",
        parent_model_sha256=g0_fork_sha,
        dataset_sha256=roll_g1["dataset_sha256"],
        anchor_set_sha256=anchor_sha,
        merge_scale=float(args.merge_scale),
        out_path=plan_g1_path,
    )
    exact_s1 = int(args.exact_steps)
    manifest = {
        "parent_dir": G0_RAW_MODEL_DIR,
        "anchors": "/work/phase4/anchors_oof36.jsonl",
        "exact_steps": exact_s1,
        "lr": float(args.lr),
        "grad_accum": GROUP_SIZE_G,
        "clip_eps": DEFAULT_CLIP_EPS,
        "kl_beta": float(args.kl_beta),
        "is_weight_cap": DEFAULT_IS_CAP,
        "sampling_temperature": float(roll_g1["sampling_temperature"]),
        "max_seq_len": MAX_SEQ_LEN,
        "seed": 20261204,
        "max_gpu_seconds": 2400.0,
        "forbid_train_truncation": True,
        "overwrite_clone": True,
        "arms": [
            {
                "arm_id": "g1_grpo",
                "plan": "/work/phase4/plan_g1.json",
                "dataset": "/work/phase4/g1_grpo_rollouts.jsonl",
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
        ssh_timeout_s=3000,
    )
    g1_arm_rec = batch_rec["arms"]["g1_grpo"]
    g1_arm_rec["clone_sha256"] = lfr._remote_dir_manifest_sha(lfr.FORK_HOST, G1_CLONE_DIR)
    if int(g1_arm_rec["optimizer_updates"]) != exact_s1:
        raise Phase4Error("E_EXACT_STEPS_MISMATCH", f"G1 updates={g1_arm_rec['optimizer_updates']} != {exact_s1}")
    if float(g1_arm_rec["step0_max_lp_diff"]) >= 1e-3:
        raise Phase4Error("E_GRPO_ON_POLICY_SKEW", f"G1 step0_max_lp_diff={g1_arm_rec['step0_max_lp_diff']} >= 1e-3")

    train_s = float(batch_rec["total_batch_seconds"])
    _update_budget(ws, "train-g1-grpo", train_s, bucket="dev")

    t_eval = time.perf_counter()
    reload_g1 = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200
    )

    # M7: Gate G1 promotion STRICTLY on DEV_GUARD + retention BEFORE touching P4_EVAL_CONFIRM!
    dev_guard = p4.build_p4_dev_guard(48)
    g1_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    g1_ret24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
    g1_oof = eval_oof_36_unified(FORK_ENDPOINT)

    guard_cmp = _paired_mcnemar(g1_guard["per_task_ok"], base["g0_guard"]["per_task_ok"])
    ret_chk = _retention_check(g1_ret24, base["g0_ret24"], g1_oof, base["g0_oof"])
    g1_promoted = bool(guard_cmp["net_gain"] >= MIN_G1_GUARD_NET_GAIN and ret_chk["retention_ok"])

    # Only evaluate G1 on P4_EVAL_CONFIRM AFTER promotion decision is locked (zero eval peek, M7)!
    g1_confirm: dict[str, Any] | None = None
    confirm_cmp: dict[str, Any] | None = None
    if g1_promoted:
        eval_confirm = p4.build_p4_eval_confirm(128)
        g1_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
        confirm_cmp = _paired_mcnemar(g1_confirm["per_task_ok"], base["g0_confirm"]["per_task_ok"])

    receipt = {
        "created_at_utc": _now_utc(),
        "plan_g1": plan_g1,
        "batch_g1": batch_rec,
        "build_g1": g1_arm_rec,
        "reload_g1": reload_g1,
        "g1_optimizer_updates": int(g1_arm_rec["optimizer_updates"]),
        "g0_guard": base["g0_guard"],
        "g0_confirm": base["g0_confirm"],
        "g0_ret24": base["g0_ret24"],
        "g0_oof": base["g0_oof"],
        "g1_guard": g1_guard,
        "g1_confirm": g1_confirm,
        "g1_ret24": g1_ret24,
        "g1_oof": g1_oof,
        "g1_vs_g0_guard": guard_cmp,
        "g1_vs_g0_confirm": confirm_cmp,
        "retention": ret_chk,
        "g1_promoted": g1_promoted,
    }
    _write_json(out, receipt)
    _update_budget(ws, "eval-g1-grpo", time.perf_counter() - t_eval, bucket="val")
    cnf_str = (
        f"confirm={g1_confirm['passed']}/128 (in={g1_confirm['in_family']['passed']}/96, "
        f"oof_tr={g1_confirm['out_of_family_transfer']['passed']}/32, "
        f"+{confirm_cmp['n10_wins']}W:{confirm_cmp['n01_losses']}L p={confirm_cmp['mcnemar_p1']:.4g})"
        if g1_confirm is not None and confirm_cmp is not None
        else "confirm=SKIPPED_ON_DEV_HOLD"
    )
    print(
        f"[phase4:train-eval-g1] guard={g1_guard['passed']}/48 (vs G0_raw {base['g0_guard']['passed']}/48, "
        f"+{guard_cmp['n10_wins']}W:{guard_cmp['n01_losses']}L) {cnf_str} "
        f"ret24={g1_ret24['passed']}/24 oof={g1_oof['passed']}/36 steps={receipt['g1_optimizer_updates']} "
        f"kl={g1_arm_rec['mean_final_kl']:.5f} step0_diff={g1_arm_rec['step0_max_lp_diff']:.2e} "
        f"promoted={g1_promoted} wall={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if not g1_promoted:
        raise Phase4Error(
            "E_G1_NOT_PROMOTED",
            f"G1_GRPO failed +{MIN_G1_GUARD_NET_GAIN} DEV_GUARD / retention gate: {guard_cmp} {ret_chk}",
        )
    return 0


def cmd_rollout_g2(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_g2.json"
    if out.exists() and not args.force:
        print(f"[phase4:rollout-g2] reusing {out}", flush=True)
        return 0

    _check_budget_headroom(ws, bucket="dev", min_remaining_s=3600.0)
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200)
    dev_g2 = p4.build_p4_dev_grpo_g2(40)
    res = _sample_grpo_rollouts_split(
        FORK_ENDPOINT,
        dev_g2,
        out_rollouts_jsonl=ws / "g2_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "g2_positive_lineage.jsonl",
        gen_tag="g2",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261205,
    )
    _write_json(out, res)
    _update_budget(ws, "rollout-g2", res["worker_secs"], bucket="dev")
    print(
        f"[phase4:rollout-g2] G1_GRPO on 40x{GROUP_SIZE_G}=240 Tier-3 rollouts: "
        f"mixed={res['mixed_variance_groups']}/40 kept={res['kept_rollouts']} "
        f"pass@G={res['pass_at_g_tasks']}/40 distinct={res['distinct_ratio']:.3f} secs={res['worker_secs']}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_G2_MIXED_GROUPS or res["distinct_mixed_families"] < 2:
        raise Phase4Error(
            "E_G2_MIXED_FLOOR_FAIL",
            f"G2 mixed_groups={res['mixed_variance_groups']} (<{MIN_G2_MIXED_GROUPS}) or families={res['distinct_mixed_families']} (<2)",
        )
    if res["distinct_ratio"] < 0.80:
        raise Phase4Error("E_LOW_DISTINCTNESS", f"G2 distinct_ratio={res['distinct_ratio']} < 0.80")
    return 0


def cmd_rollout_frozen_g0(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_rollout_frozen_g0.json"
    if out.exists() and not args.force:
        print(f"[phase4:rollout-frozen-g0] reusing {out}", flush=True)
        return 0

    roll_g2 = _read_json(ws / "stage_rollout_g2.json")
    dev_g2 = p4.build_p4_dev_grpo_g2(40)
    # EXACT same seed (20261205), temperature, group size, and token cap as rollout-g2!
    res = _sample_grpo_rollouts_split(
        PARENT_ENDPOINT,
        dev_g2,
        out_rollouts_jsonl=ws / "frozen_g0_grpo_rollouts.jsonl",
        out_positive_lineage_jsonl=ws / "frozen_g0_positive_lineage.jsonl",
        gen_tag="frozen_g0_g2",
        group_size=GROUP_SIZE_G,
        sampling_temperature=float(args.sampling_temp),
        seed=20261205,
    )
    res["g1_vs_g0_rollout_mcnemar"] = _paired_mcnemar(roll_g2["per_task_pass_at_g"], res["per_task_pass_at_g"])
    _write_json(out, res)
    _update_budget(ws, "rollout-frozen-g0", res["worker_secs"], bucket="dev")
    mc = res["g1_vs_g0_rollout_mcnemar"]
    print(
        f"[phase4:rollout-frozen-g0] immutable G0_raw on 40x{GROUP_SIZE_G}=240 Tier-3 rollouts: "
        f"mixed={res['mixed_variance_groups']}/40 kept={res['kept_rollouts']} pass@G={res['pass_at_g_tasks']}/40; "
        f"G1 vs G0_raw pass@G: {mc['n10_wins']}W:{mc['n01_losses']}L p={mc['mcnemar_p1']:.4g}",
        flush=True,
    )
    if res["mixed_variance_groups"] < MIN_FROZEN_MIXED_GROUPS:
        raise Phase4Error(
            "E_FROZEN_MIXED_FLOOR_FAIL",
            f"frozen_G0 mixed_groups={res['mixed_variance_groups']} (<{MIN_FROZEN_MIXED_GROUPS})",
        )
    return 0


def _dedup_lineage_against_g1(g1_pos_path: Path, g2_pos_path: Path, out_clean_path: Path) -> int:
    """Drop any alpha-SSA already seen in G1 positive lineage so `data-lab audit-multigen-lineage` checks unique G2."""
    g1_rows = [json.loads(ln) for ln in g1_pos_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    g2_rows = [json.loads(ln) for ln in g2_pos_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen = {str(r["alpha_ssa_sha256"]) for r in g1_rows}
    kept = [r for r in g2_rows if str(r["alpha_ssa_sha256"]) not in seen]
    with out_clean_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return len(kept)


def cmd_prepare_stage_b(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_prep.json"
    if out.exists() and not args.force:
        print(f"[phase4:prepare-stage-b] reusing {out}", flush=True)
        return 0

    roll_g2 = _read_json(ws / "stage_rollout_g2.json")
    roll_frz = _read_json(ws / "stage_rollout_frozen_g0.json")

    g2_rows = [
        json.loads(ln)
        for ln in Path(roll_g2["dataset_path"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Unbiased uniform within-group reward permutation placebo (M2: E[corr] == 0.0 exact!)
    placebo_rows, placebo_meta = gt.build_reward_shuffled_placebo_rollouts(
        g2_rows, seed=20261206, min_mixed_groups=MIN_FROZEN_MIXED_GROUPS
    )
    placebo_path = ws / "placebo_grpo_rollouts.jsonl"
    with placebo_path.open("w", encoding="utf-8") as f:
        for rec in placebo_rows:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    placebo_sha = lfr._sha256_file(placebo_path)

    # Cross-gen deduped positive-SSA lineage files for Rust `data-lab audit-multigen-lineage`
    g2_lin_n = _dedup_lineage_against_g1(
        ws / "g1_positive_lineage.jsonl", ws / "g2_positive_lineage.jsonl", ws / "g2_positive_lineage_clean.jsonl"
    )
    frz_lin_n = _dedup_lineage_against_g1(
        ws / "g1_positive_lineage.jsonl", ws / "frozen_g0_positive_lineage.jsonl", ws / "frozen_g0_positive_lineage_clean.jsonl"
    )

    exact_s2 = int(args.exact_steps)
    anchors_path, anchor_sha = _write_anchors(ws)
    g1_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G1_CLONE_DIR)

    plan_g2 = lfr.author_autonomous_edit_plan(
        PARENT_ENDPOINT,
        plan_id="p4-gen2-grpo-stageB",
        parent_model_sha256=g1_sha,
        dataset_sha256=roll_g2["dataset_sha256"],
        anchor_set_sha256=anchor_sha,
        merge_scale=float(args.merge_scale),
        out_path=ws / "plan_g2.json",
    )
    plan_frz = dict(plan_g2)
    plan_frz["plan_id"] = "p4-frozen-g0-grpo-stageB"
    plan_frz["dataset_sha256"] = roll_frz["dataset_sha256"]
    _write_json(ws / "plan_frozen_g0.json", plan_frz)

    plan_pl = dict(plan_g2)
    plan_pl["plan_id"] = "p4-placebo-grpo-stageB"
    plan_pl["dataset_sha256"] = placebo_sha
    _write_json(ws / "plan_placebo.json", plan_pl)

    payload = {
        "prepared_at_utc": _now_utc(),
        "exact_s2": exact_s2,
        "sampling_temperature": float(roll_g2["sampling_temperature"]),
        "g2_dataset_path": roll_g2["dataset_path"],
        "g2_dataset_sha256": roll_g2["dataset_sha256"],
        "g2_kept_rollouts": int(roll_g2["kept_rollouts"]),
        "g2_clean_positive_lineage_count": g2_lin_n,
        "frozen_dataset_path": roll_frz["dataset_path"],
        "frozen_dataset_sha256": roll_frz["dataset_sha256"],
        "frozen_kept_rollouts": int(roll_frz["kept_rollouts"]),
        "frozen_clean_positive_lineage_count": frz_lin_n,
        "placebo_meta": {**placebo_meta, "dataset_path": str(placebo_path), "dataset_sha256": placebo_sha},
    }
    _write_json(out, payload)
    print(
        f"[phase4:prepare-stage-b] exact_s2={exact_s2} g2_rollouts={roll_g2['kept_rollouts']} "
        f"frozen_rollouts={roll_frz['kept_rollouts']} placebo_corr={placebo_meta['realized_pearson_corr']:.4f} "
        f"placebo_match={placebo_meta['reward_match_rate']:.3f}",
        flush=True,
    )
    return 0


def cmd_train_stage_b_grpo_batch(args: argparse.Namespace) -> int:
    """Single-load Stage-B GRPO batch trainer (`G2_GRPO`, decoupled-IS `frozen_G0_GRPO`, unbiased `placebo_GRPO`)."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_batch_receipt.json"
    if out.exists() and not args.force:
        print(f"[phase4:train-stage-b-grpo-batch] reusing {out}", flush=True)
        return 0

    _check_budget_headroom(ws, bucket="dev", min_remaining_s=2400.0)
    prep = _read_json(ws / "stage_b_prep.json")
    exact_s2 = int(prep["exact_s2"])
    anchors_path, _ = _write_anchors(ws)

    manifest = {
        "parent_dir": G1_CLONE_DIR,
        "anchors": "/work/phase4/anchors_oof36.jsonl",
        "exact_steps": exact_s2,
        "lr": float(args.lr),
        "grad_accum": GROUP_SIZE_G,
        "clip_eps": DEFAULT_CLIP_EPS,
        "kl_beta": float(args.kl_beta),
        "is_weight_cap": DEFAULT_IS_CAP,
        "sampling_temperature": float(prep["sampling_temperature"]),
        "max_seq_len": MAX_SEQ_LEN,
        "seed": 20261205,
        "max_gpu_seconds": 3600.0,
        "forbid_train_truncation": True,
        "overwrite_clone": True,
        "arms": [
            {
                "arm_id": "g2_grpo",
                "plan": "/work/phase4/plan_g2.json",
                "dataset": "/work/phase4/g2_grpo_rollouts.jsonl",
                "clone_dir": G2_CLONE_DIR,
                "is_off_policy": False,
            },
            {
                "arm_id": "frozen_g0_grpo",
                "plan": "/work/phase4/plan_frozen_g0.json",
                "dataset": "/work/phase4/frozen_g0_grpo_rollouts.jsonl",
                "clone_dir": FROZEN_CLONE_DIR,
                "is_off_policy": True,
            },
            {
                "arm_id": "placebo_grpo",
                "plan": "/work/phase4/plan_placebo.json",
                "dataset": "/work/phase4/placebo_grpo_rollouts.jsonl",
                "clone_dir": PLACEBO_CLONE_DIR,
                "is_off_policy": False,
            },
        ],
    }
    batch_rec = _run_remote_grpo_manifest(
        ws,
        manifest,
        manifest_name="stage_b_grpo_manifest.json",
        receipt_name="stage_b_grpo_receipt.json",
        clone_dirs_chmod=[G2_CLONE_DIR, FROZEN_CLONE_DIR, PLACEBO_CLONE_DIR],
        files_to_sync=[
            (anchors_path, "anchors_oof36.jsonl"),
            (ws / "plan_g2.json", "plan_g2.json"),
            (ws / "plan_frozen_g0.json", "plan_frozen_g0.json"),
            (ws / "plan_placebo.json", "plan_placebo.json"),
            (Path(prep["g2_dataset_path"]), "g2_grpo_rollouts.jsonl"),
            (Path(prep["frozen_dataset_path"]), "frozen_g0_grpo_rollouts.jsonl"),
            (Path(prep["placebo_meta"]["dataset_path"]), "placebo_grpo_rollouts.jsonl"),
        ],
        ssh_timeout_s=4200,
    )

    shared_sha = batch_rec["shared_gram_sha256"]
    for arm_id, clone_dir in (
        ("g2_grpo", G2_CLONE_DIR),
        ("frozen_g0_grpo", FROZEN_CLONE_DIR),
        ("placebo_grpo", PLACEBO_CLONE_DIR),
    ):
        arm_rec = batch_rec["arms"][arm_id]
        if int(arm_rec["optimizer_updates"]) != exact_s2:
            raise Phase4Error("E_EXACT_STEPS_MISMATCH", f"{arm_id} updates={arm_rec['optimizer_updates']} != {exact_s2}")
        if arm_rec["shared_gram_sha256"] != shared_sha:
            raise Phase4Error("E_GRAM_SHA_MISMATCH", f"{arm_id} shared_gram_sha256 mismatch")
        if float(arm_rec["step0_max_lp_diff"]) >= 1e-3:
            raise Phase4Error("E_GRPO_ON_POLICY_SKEW", f"{arm_id} step0_max_lp_diff={arm_rec['step0_max_lp_diff']} >= 1e-3")
        arm_rec["clone_sha256"] = lfr._remote_dir_manifest_sha(lfr.FORK_HOST, clone_dir)

    _write_json(out, batch_rec)
    _update_budget(ws, "train-stage-b-grpo-batch", float(batch_rec["total_batch_seconds"]), bucket="dev")
    print(
        f"[phase4:train-stage-b-grpo-batch] ALL 3 Stage-B GRPO arms trained in 1 load "
        f"({batch_rec['total_batch_seconds']}s, load+gram={batch_rec['load_and_gram_seconds']}s, "
        f"exact_steps={exact_s2}, placebo_reused_ref={batch_rec['arms']['placebo_grpo']['reused_ref_logprobs']}, "
        f"shared_gram={shared_sha[:12]})",
        flush=True,
    )
    return 0


def cmd_eval_stage_b_arms(args: argparse.Namespace) -> int:
    """Evaluate `placebo_grpo` -> `frozen_g0_grpo` -> `g2_grpo` so `G2_GRPO` stays hot for lockbox."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_b_evals.json"
    if out.exists() and not args.force:
        print(f"[phase4:eval-stage-b-arms] reusing {out}", flush=True)
        return 0

    g1_rec = _read_json(ws / "gen1_receipt.json")
    batch_rec = _read_json(ws / "stage_b_batch_receipt.json")
    dev_guard = p4.build_p4_dev_guard(48)
    eval_confirm = p4.build_p4_eval_confirm(128)
    evals: dict[str, Any] = {}

    for arm_id, clone_dir in (
        ("placebo_grpo", PLACEBO_CLONE_DIR),
        ("frozen_g0_grpo", FROZEN_CLONE_DIR),
        ("g2_grpo", G2_CLONE_DIR),
    ):
        t0 = time.perf_counter()
        rel = lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, clone_dir, wait_timeout_s=1200)
        grd = _eval_synth_split(FORK_ENDPOINT, dev_guard)
        cnf = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
        r24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
        oof = eval_oof_36_unified(FORK_ENDPOINT)
        ret_chk = _retention_check(r24, g1_rec["g0_ret24"], oof, g1_rec["g0_oof"])
        evals[arm_id] = {
            "reload": rel,
            "clone_sha256": batch_rec["arms"][arm_id]["clone_sha256"],
            "optimizer_updates": int(batch_rec["arms"][arm_id]["optimizer_updates"]),
            "guard": grd,
            "confirm": cnf,
            "ret24": r24,
            "oof": oof,
            "retention": ret_chk,
        }
        _update_budget(ws, f"eval-{arm_id}", time.perf_counter() - t0, bucket="val")
        print(
            f"[phase4:eval-{arm_id}] guard={grd['passed']}/48 confirm={cnf['passed']}/128 "
            f"(in={cnf['in_family']['passed']}/96 oof_tr={cnf['out_of_family_transfer']['passed']}/32) "
            f"ret24={r24['passed']}/24 oof={oof['passed']}/36",
            flush=True,
        )

    g2_ok = evals["g2_grpo"]["confirm"]["per_task_ok"]
    oof_ids = [t.task_id for t in eval_confirm if t.family in set(p4.P4_OOF_FAMILIES)]
    in_ids = [t.task_id for t in eval_confirm if t.family not in set(p4.P4_OOF_FAMILIES)]
    summary = {
        "evaluated_at_utc": _now_utc(),
        "arms": evals,
        "comparisons": {
            "g2_vs_g0_raw": _paired_mcnemar(g2_ok, g1_rec["g0_confirm"]["per_task_ok"]),
            "g2_vs_g1": _paired_mcnemar(g2_ok, g1_rec["g1_confirm"]["per_task_ok"]),
            "g2_vs_placebo": _paired_mcnemar(g2_ok, evals["placebo_grpo"]["confirm"]["per_task_ok"]),
            "g2_vs_frozen_g0_grpo": _paired_mcnemar(g2_ok, evals["frozen_g0_grpo"]["confirm"]["per_task_ok"]),
            "g1_vs_frozen_g0_grpo": _paired_mcnemar(
                g1_rec["g1_confirm"]["per_task_ok"], evals["frozen_g0_grpo"]["confirm"]["per_task_ok"]
            ),
            "g2_vs_frozen_in_family": _paired_subset_mcnemar(g2_ok, evals["frozen_g0_grpo"]["confirm"]["per_task_ok"], in_ids),
            "g2_vs_frozen_oof_transfer": _paired_subset_mcnemar(g2_ok, evals["frozen_g0_grpo"]["confirm"]["per_task_ok"], oof_ids),
            "g2_vs_g0_oof_transfer": _paired_subset_mcnemar(g2_ok, g1_rec["g0_confirm"]["per_task_ok"], oof_ids),
        },
    }
    _write_json(out, summary)
    return 0


def cmd_decision_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    g1_rec = _read_json(ws / "gen1_receipt.json")
    roll_g2 = _read_json(ws / "stage_rollout_g2.json")
    roll_frz = _read_json(ws / "stage_rollout_frozen_g0.json")
    batch_rec = _read_json(ws / "stage_b_batch_receipt.json")
    ev = _read_json(ws / "stage_b_evals.json")
    ledger = _read_json(ws / "budget_ledger.json")
    cmps = ev["comparisons"]

    s2 = int(batch_rec["exact_steps"])
    shared_sha = batch_rec["shared_gram_sha256"]
    step_gram_skew_ok = all(
        int(batch_rec["arms"][a]["optimizer_updates"]) == s2
        and batch_rec["arms"][a]["shared_gram_sha256"] == shared_sha
        and float(batch_rec["arms"][a]["step0_max_lp_diff"]) < 1e-3
        for a in ("g2_grpo", "frozen_g0_grpo", "placebo_grpo")
    ) and float(g1_rec["build_g1"]["step0_max_lp_diff"]) < 1e-3

    trunc_list = [
        g1_rec["g0_confirm"]["truncation"],
        g1_rec["g1_confirm"]["truncation"],
        ev["arms"]["g2_grpo"]["confirm"]["truncation"],
        ev["arms"]["frozen_g0_grpo"]["confirm"]["truncation"],
        ev["arms"]["placebo_grpo"]["confirm"]["truncation"],
    ]
    trunc_ok = all(
        float(t.get("think_trunc_rate", 0.0)) <= 0.05 and float(t.get("answer_trunc_rate", 0.0)) <= 0.05
        for t in trunc_list
    )

    oof_cmp = cmps["g2_vs_g0_oof_transfer"]
    gates = {
        "g2_mixed_floor_ok": int(roll_g2["mixed_variance_groups"]) >= MIN_G2_MIXED_GROUPS,
        "g2_beats_g0_raw": float(cmps["g2_vs_g0_raw"]["mcnemar_p1"]) < 0.05 and int(cmps["g2_vs_g0_raw"]["net_gain"]) > 0,
        "g2_beats_g1": float(cmps["g2_vs_g1"]["mcnemar_p1"]) < 0.05 and int(cmps["g2_vs_g1"]["net_gain"]) > 0,
        "g2_beats_placebo": float(cmps["g2_vs_placebo"]["mcnemar_p1"]) < 0.05 and int(cmps["g2_vs_placebo"]["net_gain"]) > 0,
        "g2_beats_frozen_g0_grpo": float(cmps["g2_vs_frozen_g0_grpo"]["mcnemar_p1"]) < 0.05 and int(cmps["g2_vs_frozen_g0_grpo"]["net_gain"]) > 0,
        "g2_oof_non_regression": int(oof_cmp["net_gain"]) >= 0,
        "g1_retention_ok": bool(g1_rec["retention"]["retention_ok"]),
        "g2_retention_ok": bool(ev["arms"]["g2_grpo"]["retention"]["retention_ok"]),
        "exact_step_gram_and_onpolicy_ok": step_gram_skew_ok,
        "truncation_ok": trunc_ok,
        "budgets_within_cap": float(ledger["dev_secs"]) <= DEV_BUDGET_CAP_S and float(ledger["val_secs"]) <= VAL_BUDGET_CAP_S,
    }
    promote = all(gates.values())
    decision = "PROMOTE" if promote else "HOLD"
    payload = {
        "decided_at_utc": _now_utc(),
        "decision": decision,
        "promote_to_lockbox": promote,
        "g2_mixed_groups": int(roll_g2["mixed_variance_groups"]),
        "frozen_g0_mixed_groups": int(roll_frz["mixed_variance_groups"]),
        "g1_vs_g0_rollout_mcnemar": roll_frz.get("g1_vs_g0_rollout_mcnemar"),
        "gates": gates,
        "comparisons": cmps,
        "g2_retention": ev["arms"]["g2_grpo"]["retention"],
        "budget_ledger": {"dev_secs": ledger["dev_secs"], "val_secs": ledger["val_secs"]},
    }
    _write_json(ws / "decision_lockbox.json", payload)
    print(f"[phase4:decision-lockbox] decision={decision} gates={gates}", file=sys.stderr, flush=True)
    print(decision, end="", flush=True)
    return 0


def _collect_lockbox_responses(
    endpoint: str,
    public_tasks: Sequence[Mapping[str, Any]],
    *,
    arm_tag: str,
    max_workers: int = 12,
) -> list[dict[str, Any]]:
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=180.0,
        enable_thinking=p4.P4_UNIFIED_ENABLE_THINKING,
    )

    def _one(pt: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(pt["task_id"])
        fn_name = str(pt.get("fn_name") or pt.get("function_name") or "")
        spec = str(pt.get("spec_text") or pt.get("spec_desc") or pt.get("spec") or "")
        raw_params = pt.get("param_names")
        if isinstance(raw_params, list) and raw_params:
            param_decls = [f"{p if str(p).startswith('%') else '%' + str(p)}: i64" for p in raw_params]
        else:
            raise Phase4Error("E_LOCKBOX_SCHEMA_MISSING", f"missing param_names in {tid}")
        sig = f"fn {fn_name}({', '.join(param_decls)}) -> i64"
        prompt = (
            f"TASK_ID={tid}\n"
            f"Function signature: {sig}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {spec}\n"
            "Synthesize and return ONLY the complete valid noble-ssa/0 function implementing this specification."
        )
        r = _complete_unified(
            client,
            f"lockbox_{arm_tag}",
            [
                {"role": "system", "content": p4.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            seed=20261204,
        )
        return {
            "task_id": tid,
            "ssa_source": bn.extract_noble_ssa_function(r.content),
            "claimed_pass": False,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, public_tasks))


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    """Single-use 4-arm blind external `environment-lab @ e2a873d` lockbox (`G0_raw`, `G2_GRPO`, `frozen_G0_GRPO`, `G1_GRPO`)."""
    ws = Path(args.ws_dir).resolve()
    sentinel = ws / "lockbox_minted.json"
    if sentinel.exists():
        raise Phase4Error("E_REFUSED_REROLL", f"lockbox sentinel already exists: {sentinel}")
    dec = _read_json(ws / "decision_lockbox.json")
    if dec.get("decision") != "PROMOTE":
        raise Phase4Error("E_REFUSED_LOCKBOX_ON_HOLD", f"decision={dec.get('decision')!r}")

    t0 = time.perf_counter()
    lockbox_root = ws / "external_lockbox"
    lockbox_id = f"envlab-noble-ssa0-p4-grpo-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    minted = elb.mint_lockbox(lockbox_root, lockbox_id=lockbox_id)
    _write_json(sentinel, {"minted_at_utc": _now_utc(), "lockbox_id": lockbox_id, "ledger_path": str(minted.ledger_path)})

    pub_tasks = list(minted.public_tasks["tasks"])
    g0_rec = _read_json(ws / "stage_baseline.json")
    g1_rec = _read_json(ws / "gen1_receipt.json")
    ev = _read_json(ws / "stage_b_evals.json")

    base_resps = _collect_lockbox_responses(PARENT_ENDPOINT, pub_tasks, arm_tag="g0_raw")
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G2_CLONE_DIR, wait_timeout_s=1200)
    cand_resps = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, arm_tag="g2_grpo")
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, FROZEN_CLONE_DIR, wait_timeout_s=1200)
    frz_resps = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, arm_tag="frozen_g0_grpo")
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200)
    g1_resps = _collect_lockbox_responses(FORK_ENDPOINT, pub_tasks, arm_tag="g1_grpo")

    sub_payload = elb.build_submission_payload(
        lockbox_id=lockbox_id,
        attempt_id="p4-g2-grpo-vs-g0raw-4arm",
        model_label="nemotron-3.5-lightning-30b-a3b-bf16",
        candidate_arm_id="g2_grpo",
        candidate_sha256=str(ev["arms"]["g2_grpo"]["clone_sha256"]),
        root_arm_id="g0_raw",
        root_sha256=str(g0_rec["g0_index_sha"]),
        arms={"g0_raw": base_resps, "g2_grpo": cand_resps},
        extra_arms=[
            {"arm_id": "frozen_g0_grpo", "model_sha256": str(ev["arms"]["frozen_g0_grpo"]["clone_sha256"]), "responses": frz_resps},
            {"arm_id": "g1_grpo", "model_sha256": str(g1_rec["build_g1"]["clone_sha256"]), "responses": g1_resps},
        ],
    )
    sub_path = lockbox_root / "submission_p4_4arm.json"
    _write_json(sub_path, sub_payload)
    graded = elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_1")
    replay_refused = False
    try:
        elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_2_refused")
    except elb.LockboxReplayRefusedError:
        replay_refused = True
    if not replay_refused:
        raise Phase4Error("VOID_LOCKBOX_REPLAY_NOT_REFUSED", "2nd replay was not refused!")

    extra_cmps = {c["arm_id"]: c for c in graded.aggregate_verdict.get("extra_arm_comparisons", [])}
    frz_cmp = extra_cmps.get("frozen_g0_grpo", {})
    lockbox_non_reg_vs_frozen = bool(
        frz_cmp and int(frz_cmp.get("candidate_only_win", 0)) >= int(frz_cmp.get("arm_only_win", 0))
    )
    summary = {
        "graded_at_utc": _now_utc(),
        "lockbox_id": lockbox_id,
        "decision": graded.decision,
        "passed": graded.passed,
        "lockbox_non_reg_vs_frozen": lockbox_non_reg_vs_frozen,
        "second_replay_refused": replay_refused,
        "aggregate_verdict": graded.aggregate_verdict,
        "grade_dir": str(graded.grade_dir),
    }
    _write_json(ws / "envlab_blind_lockbox_result.json", summary)
    _update_budget(ws, "envlab-blind-lockbox", time.perf_counter() - t0, bucket="val")
    print(f"[phase4:envlab-blind-lockbox] decision={graded.decision} replay_refused={replay_refused}", flush=True)
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dec = _read_json(ws / "decision_lockbox.json")
    _write_json(ws / "lockbox_held.json", {"recorded_at_utc": _now_utc(), "status": "LOCKBOX_UNSPENT_HELD", "decision_lockbox": dec})
    print(f"[phase4:lockbox-held] blind external lockbox preserved unspent (gates={dec.get('gates')})", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Atomic stage handlers for Phase-4 GRPO/RLVR Lattice DAG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in (
        "baseline",
        "rollout-g1",
        "train-eval-g1",
        "rollout-g2",
        "rollout-frozen-g0",
        "prepare-stage-b",
        "train-stage-b-grpo-batch",
        "eval-stage-b-arms",
        "decision-lockbox",
        "envlab-blind-lockbox",
        "lockbox-held",
    ):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")
        if name in ("rollout-g1", "rollout-g2", "rollout-frozen-g0"):
            p.add_argument("--sampling-temp", type=float, default=DEFAULT_SAMPLING_TEMP)
        if name in ("train-eval-g1", "prepare-stage-b", "train-stage-b-grpo-batch"):
            p.add_argument("--merge-scale", type=float, default=1.0)
            p.add_argument("--exact-steps", type=int, default=DEFAULT_EXACT_S1 if name == "train-eval-g1" else DEFAULT_EXACT_S2)
            p.add_argument("--lr", type=float, default=1.5e-4 if name == "train-eval-g1" else 1.0e-4)
            p.add_argument("--kl-beta", type=float, default=DEFAULT_KL_BETA)

    ns = ap.parse_args(argv)
    dispatch = {
        "baseline": cmd_baseline,
        "rollout-g1": cmd_rollout_g1,
        "train-eval-g1": cmd_train_eval_g1,
        "rollout-g2": cmd_rollout_g2,
        "rollout-frozen-g0": cmd_rollout_frozen_g0,
        "prepare-stage-b": cmd_prepare_stage_b,
        "train-stage-b-grpo-batch": cmd_train_stage_b_grpo_batch,
        "eval-stage-b-arms": cmd_eval_stage_b_arms,
        "decision-lockbox": cmd_decision_lockbox,
        "envlab-blind-lockbox": cmd_envlab_blind_lockbox,
        "lockbox-held": cmd_lockbox_held,
    }
    return dispatch[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())
