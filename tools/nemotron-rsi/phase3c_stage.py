#!/usr/bin/env python3
"""Atomic single-stage handlers for `workflows/nemotron-phase3c-base-rsi.ncl`.

Follows the Lattice-First Orchestration Mandate and Stage-0 v2 Preregistration
(`docs/prereg/nemotron35_phase3c_base_rsi.md`, post-Claude Opus 5.5 review `#527`):
  - Untouched public HF root `G0_raw` (`nemotron-3.5-lightning-30b-a3b-bf16`).
  - Unified single decode cap (`max_tokens=768`, `enable_thinking=False`) across
    every phase/stage (`baseline`, mining, guard, eval, retention, lockbox).
  - Strictly public-only verifier feedback during DEV mining (`0` hidden-vector
    leakage; hidden vectors checked ONCE only after public passes).
  - 2-stage matched `frozen_G0_fork` (Stage A = `G1`, Stage B = `D2(G0_raw)` +
    byte-identical `G1_replay`, `--exact-steps S_2`, identical LR/P_null/rank).
  - Tightened `placebo_fork` (deranges ONLY `D2(G1)`, keeps `G1_replay` untouched,
    `--exact-steps S_2`).
  - Disjoint `HELD_OUT_RETENTION_24` (never passed to `P_null --anchors`) + `OOF_36`.
  - Conjunctive `decision-lockbox` gate (`G2 > G0_raw`, `G2 > G1`, `G2 > placebo`,
    `G2 > frozen_G0_fork`, `|D2(G1)| >= 8`, retention clean, exact step parity).
  - Multi-arm (`G0_raw`, `G2`, `frozen_G0_fork`, `G1`) single-use blind external
    `environment-lab` lockbox grading in one atomic session.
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

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import held_out_retention as hor  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import phase3c_synthesis_tasks as p3c  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"
FORK_ENDPOINT = "http://192.0.2.11:8102/v1"
G0_RAW_MODEL_DIR = "/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16"
G1_CLONE_DIR = "/workspace/models/nemotron-p3c-g1-clone"
G2_CLONE_DIR = "/workspace/models/nemotron-p3c-g2-clone"
FROZEN_CLONE_DIR = "/workspace/models/nemotron-p3c-frozen-g0-fork"
PLACEBO_CLONE_DIR = "/workspace/models/nemotron-p3c-placebo-fork"

MINING_ROUND_TEMPS: tuple[float, ...] = (0.0, 0.35, 0.50, 0.65, 0.80, 0.90)
MIN_D2_G1_RECORDS = 8
MAX_SEQ_LEN = 2048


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


def _write_split_manifest(tasks: Sequence[p3c.Phase3cSynthTask], out_path: Path) -> str:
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
                "content_fingerprint": t.content_fingerprint,
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return lfr._sha256_file(out_path)


def _complete_unified(
    client: bn.LiveNemotronClient,
    role: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    seed: int = 20261203,
) -> bn.CompletionResponse:
    """Single unified decode entry point enforcing the `AGENTS.md §7.2` single-cap invariant."""
    return client.complete(
        role,
        messages,
        max_tokens=p3c.P3C_UNIFIED_MAX_TOKENS,
        temperature=temperature,
        seed=seed,
    )


def _eval_synth_split(
    endpoint: str,
    tasks: Sequence[p3c.Phase3cSynthTask],
    *,
    max_workers: int = 8,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Deterministic `temp=0.0` from-scratch `noble-ssa/0` synthesis evaluation."""
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=180.0,
        enable_thinking=p3c.P3C_UNIFIED_ENABLE_THINKING,
    )

    def _one(task: p3c.Phase3cSynthTask) -> tuple[str, int, bool, str, bool]:
        r = _complete_unified(
            client,
            "p3c_solo",
            [
                {"role": "system", "content": p3c.SOLO_SYNTH_SYSTEM_PROMPT},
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
        return task.task_id, task.tier, bool(v.ok), str(v.err_code), ("<think>" in r.content)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_task_ok = {tid: ok for tid, _, ok, _, _ in rows}
    err_counts: dict[str, int] = {}
    for _, _, _, code, _ in rows:
        err_counts[code] = err_counts.get(code, 0) + 1
    by_tier = {
        f"tier{tr}": {
            "passed": sum(1 for _, t_tr, ok, _, _ in rows if t_tr == tr and ok),
            "total": sum(1 for _, t_tr, _, _, _ in rows if t_tr == tr),
        }
        for tr in (1, 2, 3)
    }
    passed = sum(1 for ok in per_task_ok.values() if ok)
    think_leaks = sum(1 for _, _, _, _, leak in rows if leak)
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "by_tier": by_tier,
        "tier1_passed": by_tier["tier1"]["passed"],
        "tier1_total": by_tier["tier1"]["total"],
        "tier2_passed": by_tier["tier2"]["passed"],
        "tier2_total": by_tier["tier2"]["total"],
        "tier3_passed": by_tier["tier3"]["passed"],
        "tier3_total": by_tier["tier3"]["total"],
        "error_code_counts": err_counts,
        "think_tag_leaks": think_leaks,
        "per_task_ok": per_task_ok,
        "truncation": client.truncation.to_dict(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _paired_mcnemar(cand_ok: Mapping[str, bool], base_ok: Mapping[str, bool]) -> dict[str, Any]:
    return _paired_subset_mcnemar(cand_ok, base_ok, sorted(base_ok.keys()))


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


def _mine_verifier_feedback_split(
    endpoint: str,
    tasks: Sequence[p3c.Phase3cSynthTask],
    *,
    out_jsonl: Path,
    gen_tag: str,
    max_workers: int = 8,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Mine verified from-scratch SSA discoveries via public-only verifier feedback.

    Stage-0 MUST-FIX #8b:
    - During repair rounds `0..len(MINING_ROUND_TEMPS)-1`, ONLY `public_vectors`
      are checked (`hidden_vectors = ()`). ZERO hidden-vector bits ever enter any prompt.
    - The instant an attempt passes `public_vectors`, the loop STOPS immediately and
      checks `hidden_vectors` ONCE. If hidden passes -> admit (`all_correct == 1`);
      if hidden fails -> discard (`0` extra retries).
    """
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=180.0,
        enable_thinking=p3c.P3C_UNIFIED_ENABLE_THINKING,
    )

    def _mine_one(task: p3c.Phase3cSynthTask) -> dict[str, Any]:
        prompt = task.format_solo_prompt()
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": p3c.SOLO_SYNTH_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        solo_ok = False
        attempts = 0
        prompt_toks = 0
        comp_toks = 0
        hidden_fail_after_pub = False

        for rd, temp in enumerate(MINING_ROUND_TEMPS):
            attempts += 1
            r = _complete_unified(
                client,
                f"p3c_mine_{gen_tag}_r{rd}",
                msgs,
                temperature=temp,
                seed=seed + rd * 97,
            )
            prompt_toks += int(r.prompt_tokens)
            comp_toks += int(r.completion_tokens)
            ssa = bn.extract_noble_ssa_function(r.content)

            # Strictly public-only check during repair rounds (`0` hidden leakage).
            v_pub = verify_noble_ssa(
                ssa,
                task.case.spec_fn,
                expected_params=task.num_params,
                public_vectors=task.pub_vecs,
                hidden_vectors=(),
            )
            if v_pub.ok:
                # Public passed -> stop repairing immediately and check hidden ONCE.
                v_full = verify_noble_ssa(
                    ssa,
                    task.case.spec_fn,
                    expected_params=task.num_params,
                    public_vectors=task.pub_vecs,
                    hidden_vectors=task.hid_vecs,
                )
                if v_full.ok:
                    if rd == 0:
                        solo_ok = True
                    return {
                        "task": task,
                        "solo_ok": solo_ok,
                        "recovered_ok": True,
                        "best_ssa": ssa.strip(),
                        "rounds_used": attempts,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "hidden_fail_after_pub": False,
                    }
                hidden_fail_after_pub = True
                break

            fb = f"VERIFIER REJECTED ({v_pub.err_code}): {v_pub.detail}"
            if v_pub.counterexample_input is not None:
                fb += (
                    f"\nPublic smoke counterexample: inputs={v_pub.counterexample_input}, "
                    f"expected={v_pub.expected}, got={v_pub.actual}"
                )
            fb += "\nFix the exact error above and return ONLY the complete valid noble-ssa/0 function."
            msgs = [
                {"role": "system", "content": p3c.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ssa or r.content.strip()},
                {"role": "user", "content": fb},
            ]

        return {
            "task": task,
            "solo_ok": False,
            "recovered_ok": False,
            "best_ssa": None,
            "rounds_used": attempts,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "hidden_fail_after_pub": hidden_fail_after_pub,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_mine_one, tasks))

    solo_passed = sum(1 for r in results if r["solo_ok"])
    total_passed = sum(1 for r in results if r["recovered_ok"])
    recoveries = total_passed - solo_passed
    hidden_discards = sum(1 for r in results if r["hidden_fail_after_pub"])
    total_attempts = sum(int(r["rounds_used"]) for r in results)
    total_prompt_tokens = sum(int(r["prompt_tokens"]) for r in results)
    total_completion_tokens = sum(int(r["completion_tokens"]) for r in results)

    seen_alpha: set[str] = set()
    sft_records: list[dict[str, Any]] = []
    for r in results:
        if r["best_ssa"] is None:
            continue
        t: p3c.Phase3cSynthTask = r["task"]
        ssa = str(r["best_ssa"]).strip()
        a_sha = _alpha_ssa_sha(ssa)
        if a_sha in seen_alpha:
            continue
        seen_alpha.add(a_sha)
        sft_records.append(
            {
                "id": f"p3c-{gen_tag}-{t.task_id}",
                "record_id": f"p3c-{gen_tag}-{t.task_id}",
                "family": t.family,
                "tier": t.tier,
                "scope": t.case.scope,
                "prompt": t.format_solo_prompt(),
                "ssa": ssa,
                "alpha_ssa_sha256": a_sha,
                "provenance": f"phase3c_{gen_tag}_self_discovery",
                "teacher_calls": 0,
                "messages": [
                    {"role": "system", "content": p3c.SOLO_SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": t.format_solo_prompt()},
                    {"role": "assistant", "content": ssa},
                ],
            }
        )

    random.Random(seed).shuffle(sft_records)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    ds_sha = lfr._sha256_file(out_jsonl)

    return {
        "gen_tag": gen_tag,
        "split_id": tasks[0].split_id if tasks else "",
        "n_tasks": len(tasks),
        "solo_passed": solo_passed,
        "total_passed": total_passed,
        "recoveries": recoveries,
        "hidden_fail_after_public_pass_discarded": hidden_discards,
        "mcnemar_p1_recovery": rg.exact_mcnemar_one_sided(recoveries, 0),
        "sft_record_count": len(sft_records),
        "dataset_path": str(out_jsonl),
        "dataset_sha256": ds_sha,
        "total_attempts": total_attempts,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "truncation": client.truncation.to_dict(),
        "teacher_calls": 0,
        "worker_secs": round(time.perf_counter() - t0, 2),
    }


def _dedup_merge_jsonl(primary_path: Path, replay_path: Path, out_path: Path, *, seed: int) -> dict[str, Any]:
    prim_rows = [json.loads(ln) for ln in primary_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rep_rows = [json.loads(ln) for ln in replay_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_alpha: set[str] = set()
    kept_replay: list[dict[str, Any]] = []
    kept_primary: list[dict[str, Any]] = []

    for r in rep_rows:
        a_sha = r.get("alpha_ssa_sha256") or _alpha_ssa_sha(r.get("ssa") or r["messages"][-1]["content"])
        if a_sha not in seen_alpha:
            seen_alpha.add(a_sha)
            kept_replay.append(r)

    dropped_cross = 0
    for r in prim_rows:
        a_sha = r.get("alpha_ssa_sha256") or _alpha_ssa_sha(r.get("ssa") or r["messages"][-1]["content"])
        if a_sha in seen_alpha:
            dropped_cross += 1
            continue
        seen_alpha.add(a_sha)
        kept_primary.append(r)

    combined = kept_primary + kept_replay
    random.Random(seed).shuffle(combined)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    clean_prim_path = primary_path.with_name(primary_path.stem + "_clean.jsonl")
    with clean_prim_path.open("w", encoding="utf-8") as f:
        for rec in kept_primary:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "combined_path": str(out_path),
        "combined_sha256": lfr._sha256_file(out_path),
        "clean_primary_path": str(clean_prim_path),
        "clean_primary_sha256": lfr._sha256_file(clean_prim_path),
        "g2_new_kept": len(kept_primary),
        "g1_replay_kept": len(kept_replay),
        "dropped_cross_gen_dups": dropped_cross,
        "total_records": len(combined),
    }


def _update_budget(ws_dir: Path, stage_name: str, secs: float, *, bucket: str) -> dict[str, Any]:
    path = ws_dir / "budget_ledger.json"
    ledger = _read_json(path) if path.exists() else {
        "dev_cap_s": 7200.0,
        "val_cap_s": 7200.0,
        "dev_secs": 0.0,
        "val_secs": 0.0,
        "stages": {},
    }
    ledger["stages"][stage_name] = {"bucket": bucket, "secs": round(secs, 2), "ts_utc": _now_utc()}
    ledger["dev_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "dev"), 2)
    ledger["val_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "val"), 2)
    _write_json(path, ledger)
    if ledger["dev_secs"] > ledger["dev_cap_s"]:
        raise RuntimeError(f"DEV compute cap exceeded: {ledger['dev_secs']}s > {ledger['dev_cap_s']}s")
    if ledger["val_secs"] > ledger["val_cap_s"]:
        raise RuntimeError(f"VAL compute cap exceeded: {ledger['val_secs']}s > {ledger['val_cap_s']}s")
    return ledger


def _write_anchors(ws_dir: Path) -> tuple[Path, str]:
    anchors_path = ws_dir / "anchors_oof36.jsonl"
    if not anchors_path.exists():
        anchors = ec.build_chat_anchors_36()
        anchors_path.parent.mkdir(parents=True, exist_ok=True)
        with anchors_path.open("w", encoding="utf-8") as f:
            for a in anchors:
                f.write(json.dumps(a, sort_keys=True) + "\n")
    return anchors_path, lfr._sha256_file(anchors_path)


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
        "ret24_baseline": int(base_ret24["passed"]),
        "ret24_candidate": int(cand_ret24["passed"]),
        "ret24_net": r24_net,
        "ret24_gross_losses": r24_losses,
        "oof36_baseline": int(base_oof["passed"]),
        "oof36_candidate": int(cand_oof["passed"]),
        "oof36_gross_losses": oof_losses,
        "retention_ok": ok,
    }


def cmd_baseline(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    out = ws / "stage_baseline.json"
    if out.exists() and not args.force:
        print(f"[phase3c:baseline] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    dev_guard = p3c.build_p3c_dev_guard(48)
    eval_confirm = p3c.build_p3c_eval_confirm(64)
    _write_split_manifest(dev_guard, ws / "dev_guard_manifest.jsonl")
    _write_split_manifest(eval_confirm, ws / "eval_confirm_manifest.jsonl")
    _write_anchors(ws)

    rk_guard = p3c.run_rule_kill_control(dev_guard)
    rk_eval = p3c.run_rule_kill_control(eval_confirm)
    if not (rk_guard["rule_kill_ok"] and rk_eval["rule_kill_ok"]):
        raise RuntimeError(f"VOID_RULE_SOLVABLE: guard={rk_guard} eval={rk_eval}")

    parent_info = lfr._restart_vllm_container(
        lfr.PARENT_HOST, "nemotron-parent", 8101, G0_RAW_MODEL_DIR, wait_timeout_s=1200
    )
    g0_index_sha = lfr._remote_model_index_sha(lfr.PARENT_HOST, G0_RAW_MODEL_DIR)
    g0_guard = _eval_synth_split(PARENT_ENDPOINT, dev_guard)
    if not (0.15 <= g0_guard["pass_rate"] <= 0.70):
        raise RuntimeError(f"G0_raw DEV_GUARD pass_rate={g0_guard['pass_rate']} outside [0.15, 0.70]")
    g0_confirm = _eval_synth_split(PARENT_ENDPOINT, eval_confirm)
    g0_ret24 = hor.eval_held_out_retention_24(PARENT_ENDPOINT)
    g0_oof = lfr.eval_oof_36(PARENT_ENDPOINT)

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
        f"[phase3c:baseline] G0_raw guard={g0_guard['passed']}/48 ({g0_guard['pass_rate']:.3f}) "
        f"confirm={g0_confirm['passed']}/64 ret24={g0_ret24['passed']}/24 oof={g0_oof['passed']}/36",
        flush=True,
    )
    return 0


def cmd_mine_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_mine_g1.json"
    if out.exists() and not args.force:
        print(f"[phase3c:mine-g1] reusing {out}", flush=True)
        return 0
    dev_g1 = p3c.build_p3c_dev_rsi_g1(64)
    res = _mine_verifier_feedback_split(
        PARENT_ENDPOINT, dev_g1, out_jsonl=ws / "g1_self_discoveries.jsonl", gen_tag="g1", seed=20261203
    )
    _write_json(out, res)
    _update_budget(ws, "mine-g1", res["worker_secs"], bucket="dev")
    print(
        f"[phase3c:mine-g1] solo={res['solo_passed']}/64 -> total={res['total_passed']}/64 "
        f"(+{res['recoveries']} recoveries, {res['sft_record_count']} unique records, "
        f"attempts={res['total_attempts']}, hidden_discards={res['hidden_fail_after_public_pass_discarded']})",
        flush=True,
    )
    return 0


def cmd_train_eval_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "gen1_receipt.json"
    if out.exists() and not args.force:
        print(f"[phase3c:train-eval-g1] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    base = _read_json(ws / "stage_baseline.json")
    mine_g1 = _read_json(ws / "stage_mine_g1.json")
    anchors_path, anchor_sha = _write_anchors(ws)
    plan_g1_path = ws / "plan_g1.json"
    g0_fork_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G0_RAW_MODEL_DIR)

    plan_g1 = lfr.author_autonomous_edit_plan(
        PARENT_ENDPOINT,
        plan_id="p3c-gen1-base-synth",
        parent_model_sha256=g0_fork_sha,
        dataset_sha256=mine_g1["dataset_sha256"],
        anchor_set_sha256=anchor_sha,
        merge_scale=args.merge_scale,
        out_path=plan_g1_path,
    )
    build_g1 = lfr.compile_fork_on_spark_a0a0(
        plan_path=plan_g1_path,
        dataset_path=Path(mine_g1["dataset_path"]),
        anchors_path=anchors_path,
        parent_remote_dir=G0_RAW_MODEL_DIR,
        clone_remote_dir=G1_CLONE_DIR,
        tag="p3c_g1",
        epochs=args.epochs,
        lr=args.lr,
        max_seq_len=MAX_SEQ_LEN,
        forbid_train_truncation=True,
    )
    reload_g1 = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200
    )

    dev_guard = p3c.build_p3c_dev_guard(48)
    eval_confirm = p3c.build_p3c_eval_confirm(64)
    g1_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    g1_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
    g1_ret24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
    g1_oof = lfr.eval_oof_36(FORK_ENDPOINT)

    guard_cmp = _paired_mcnemar(g1_guard["per_task_ok"], base["g0_guard"]["per_task_ok"])
    confirm_cmp = _paired_mcnemar(g1_confirm["per_task_ok"], base["g0_confirm"]["per_task_ok"])
    ret_chk = _retention_check(g1_ret24, base["g0_ret24"], g1_oof, base["g0_oof"])
    g1_promoted = bool(guard_cmp["net_gain"] >= 1 and ret_chk["retention_ok"])

    receipt = {
        "created_at_utc": _now_utc(),
        "plan_g1": plan_g1,
        "build_g1": build_g1,
        "reload_g1": reload_g1,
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
    train_s = float(build_g1["train_receipt"]["elapsed_seconds"])
    _update_budget(ws, "train-g1", train_s, bucket="dev")
    _update_budget(ws, "eval-g1", max(0.0, time.perf_counter() - t0 - train_s), bucket="val")
    print(
        f"[phase3c:train-eval-g1] guard={g1_guard['passed']}/48 (vs G0_raw {base['g0_guard']['passed']}/48, "
        f"+{guard_cmp['n10_wins']}W:{guard_cmp['n01_losses']}L) confirm={g1_confirm['passed']}/64 "
        f"ret24={g1_ret24['passed']}/24 oof={g1_oof['passed']}/36 promoted={g1_promoted}",
        flush=True,
    )
    if not g1_promoted:
        raise RuntimeError(f"G1 failed promotion gate: guard={guard_cmp} retention={ret_chk}")
    return 0


def cmd_mine_g2(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_mine_g2.json"
    if out.exists() and not args.force:
        print(f"[phase3c:mine-g2] reusing {out}", flush=True)
        return 0
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200)
    dev_g2 = p3c.build_p3c_dev_rsi_g2(64)
    res = _mine_verifier_feedback_split(
        FORK_ENDPOINT, dev_g2, out_jsonl=ws / "g2_self_discoveries.jsonl", gen_tag="g2", seed=20261204
    )
    _write_json(out, res)
    _update_budget(ws, "mine-g2", res["worker_secs"], bucket="dev")
    print(
        f"[phase3c:mine-g2] G1 on 64 Tier-3 tasks: solo={res['solo_passed']}/64 -> total={res['total_passed']}/64 "
        f"(+{res['recoveries']} recoveries, {res['sft_record_count']} unique records, attempts={res['total_attempts']})",
        flush=True,
    )
    return 0


def cmd_prepare_g2_replay(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_g2_replay.json"
    if out.exists() and not args.force:
        print(f"[phase3c:prepare-g2-replay] reusing {out}", flush=True)
        return 0
    meta = _dedup_merge_jsonl(
        ws / "g2_self_discoveries.jsonl",
        ws / "g1_self_discoveries.jsonl",
        ws / "g2_combined.jsonl",
        seed=20261204,
    )
    _write_json(out, meta)
    print(f"[phase3c:prepare-g2-replay] {meta}", flush=True)
    return 0


def cmd_train_eval_g2(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "gen2_receipt.json"
    if out.exists() and not args.force:
        print(f"[phase3c:train-eval-g2] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    g1_rec = _read_json(ws / "gen1_receipt.json")
    mine_g2 = _read_json(ws / "stage_mine_g2.json")
    replay_meta = _read_json(ws / "stage_g2_replay.json")
    anchors_path, anchor_sha = _write_anchors(ws)
    plan_g2_path = ws / "plan_g2.json"
    g1_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G1_CLONE_DIR)

    plan_g2 = lfr.author_autonomous_edit_plan(
        PARENT_ENDPOINT,
        plan_id="p3c-gen2-base-synth",
        parent_model_sha256=g1_sha,
        dataset_sha256=replay_meta["combined_sha256"],
        anchor_set_sha256=anchor_sha,
        merge_scale=args.merge_scale,
        out_path=plan_g2_path,
    )
    build_g2 = lfr.compile_fork_on_spark_a0a0(
        plan_path=plan_g2_path,
        dataset_path=Path(replay_meta["combined_path"]),
        anchors_path=anchors_path,
        parent_remote_dir=G1_CLONE_DIR,
        clone_remote_dir=G2_CLONE_DIR,
        tag="p3c_g2",
        epochs=args.epochs,
        lr=args.lr,
        max_seq_len=MAX_SEQ_LEN,
        forbid_train_truncation=True,
    )
    reload_g2 = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, G2_CLONE_DIR, wait_timeout_s=1200
    )

    dev_guard = p3c.build_p3c_dev_guard(48)
    eval_confirm = p3c.build_p3c_eval_confirm(64)
    g2_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    g2_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
    g2_ret24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
    g2_oof = lfr.eval_oof_36(FORK_ENDPOINT)

    ret_chk = _retention_check(g2_ret24, g1_rec["g0_ret24"], g2_oof, g1_rec["g0_oof"])
    t3_ids = [t.task_id for t in eval_confirm if t.tier == 3]
    g2_vs_g0_confirm = _paired_mcnemar(g2_confirm["per_task_ok"], g1_rec["g0_confirm"]["per_task_ok"])
    g2_vs_g1_confirm = _paired_mcnemar(g2_confirm["per_task_ok"], g1_rec["g1_confirm"]["per_task_ok"])
    g2_vs_g1_confirm_t3 = _paired_subset_mcnemar(
        g2_confirm["per_task_ok"], g1_rec["g1_confirm"]["per_task_ok"], t3_ids
    )

    receipt = {
        "created_at_utc": _now_utc(),
        "plan_g2": plan_g2,
        "build_g2": build_g2,
        "reload_g2": reload_g2,
        "mine_g2": mine_g2,
        "replay_meta": replay_meta,
        "g2_optimizer_updates": int(build_g2["train_receipt"]["optimizer_updates"]),
        "g2_guard": g2_guard,
        "g2_confirm": g2_confirm,
        "g2_ret24": g2_ret24,
        "g2_oof": g2_oof,
        "g2_vs_g0_confirm": g2_vs_g0_confirm,
        "g2_vs_g1_confirm": g2_vs_g1_confirm,
        "g2_vs_g1_confirm_t3": g2_vs_g1_confirm_t3,
        "retention": ret_chk,
    }
    _write_json(out, receipt)
    train_s = float(build_g2["train_receipt"]["elapsed_seconds"])
    _update_budget(ws, "train-g2", train_s, bucket="dev")
    _update_budget(ws, "eval-g2", max(0.0, time.perf_counter() - t0 - train_s), bucket="val")
    print(
        f"[phase3c:train-eval-g2] guard={g2_guard['passed']}/48 confirm={g2_confirm['passed']}/64 "
        f"(vs G0_raw {g2_vs_g0_confirm['n10_wins']}W:{g2_vs_g0_confirm['n01_losses']}L p={g2_vs_g0_confirm['mcnemar_p1']:.4g}; "
        f"vs G1 {g2_vs_g1_confirm['n10_wins']}W:{g2_vs_g1_confirm['n01_losses']}L T3 p={g2_vs_g1_confirm_t3['mcnemar_p1']:.4g}) "
        f"ret24={g2_ret24['passed']}/24 oof={g2_oof['passed']}/36 steps={receipt['g2_optimizer_updates']}",
        flush=True,
    )
    return 0


def cmd_mine_frozen_g0_g2(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_mine_frozen_g2.json"
    if out.exists() and not args.force:
        print(f"[phase3c:mine-frozen-g0-g2] reusing {out}", flush=True)
        return 0
    dev_g2 = p3c.build_p3c_dev_rsi_g2(64)
    # EXACT same 6-round budget, seeds, temperatures, and token cap as `mine-g2`,
    # run on immutable `G0_raw` (`PARENT_ENDPOINT`).
    res = _mine_verifier_feedback_split(
        PARENT_ENDPOINT, dev_g2, out_jsonl=ws / "frozen_g0_dev_g2.jsonl", gen_tag="frozen_g0_g2", seed=20261204
    )
    comb = _dedup_merge_jsonl(
        ws / "frozen_g0_dev_g2.jsonl",
        ws / "g1_self_discoveries.jsonl",
        ws / "frozen_g0_combined.jsonl",
        seed=20261204,
    )
    res["combined_meta"] = comb
    _write_json(out, res)
    _update_budget(ws, "mine-frozen-g0-g2", res["worker_secs"], bucket="dev")
    print(
        f"[phase3c:mine-frozen-g0-g2] immutable G0_raw on 64 Tier-3 tasks: "
        f"solo={res['solo_passed']}/64 -> total={res['total_passed']}/64 "
        f"(+{res['recoveries']} recoveries, {res['sft_record_count']} unique records, attempts={res['total_attempts']})",
        flush=True,
    )
    return 0


def cmd_train_eval_frozen_g0(args: argparse.Namespace) -> int:
    """2-Stage Matched `frozen_G0_fork` (Stage-0 MUST-FIX #1 & #2).

    Stage A = `G1` (identical parent, P_null history, rank-r stack);
    Stage B trains from `G1` on `D2(G0_raw) + byte-identical G1_replay` for
    EXACTLY `--exact-steps S_2` with identical LR/schedule/merge_scale.
    """
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_frozen_g0.json"
    if out.exists() and not args.force:
        print(f"[phase3c:train-eval-frozen-g0] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    g1_rec = _read_json(ws / "gen1_receipt.json")
    g2_rec = _read_json(ws / "gen2_receipt.json")
    mine_frz = _read_json(ws / "stage_mine_frozen_g2.json")
    comb = mine_frz["combined_meta"]
    anchors_path, anchor_sha = _write_anchors(ws)
    g1_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G1_CLONE_DIR)
    target_steps = int(g2_rec["g2_optimizer_updates"])

    # Clone Stage-B EditPlan from `plan_g2` with identical targets/rank/scale/P_null.
    plan_frz = dict(g2_rec["plan_g2"])
    plan_frz["plan_id"] = "p3c-frozen-g0-stageB"
    plan_frz["parent_model_sha256"] = g1_sha
    plan_frz["dataset_sha256"] = comb["combined_sha256"]
    plan_frz["anchor_set_sha256"] = anchor_sha
    plan_frz_path = ws / "plan_frozen_g0.json"
    _write_json(plan_frz_path, plan_frz)

    build_frz = lfr.compile_fork_on_spark_a0a0(
        plan_path=plan_frz_path,
        dataset_path=Path(comb["combined_path"]),
        anchors_path=anchors_path,
        parent_remote_dir=G1_CLONE_DIR,
        clone_remote_dir=FROZEN_CLONE_DIR,
        tag="p3c_frozen_g0",
        epochs=args.epochs,
        lr=args.lr,
        exact_steps=target_steps,
        max_seq_len=MAX_SEQ_LEN,
        forbid_train_truncation=True,
    )
    actual_steps = int(build_frz["train_receipt"]["optimizer_updates"])
    if actual_steps != target_steps:
        raise RuntimeError(f"VOID_STEP_MISMATCH: frozen_G0_fork updates={actual_steps} != G2 updates={target_steps}")

    reload_frz = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, FROZEN_CLONE_DIR, wait_timeout_s=1200
    )
    dev_guard = p3c.build_p3c_dev_guard(48)
    eval_confirm = p3c.build_p3c_eval_confirm(64)
    frz_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    frz_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
    frz_ret24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
    frz_oof = lfr.eval_oof_36(FORK_ENDPOINT)

    g2_vs_frz_confirm = _paired_mcnemar(g2_rec["g2_confirm"]["per_task_ok"], frz_confirm["per_task_ok"])
    g1_vs_frz_confirm = _paired_mcnemar(g1_rec["g1_confirm"]["per_task_ok"], frz_confirm["per_task_ok"])
    payload = {
        "created_at_utc": _now_utc(),
        "stage_a_parent": G1_CLONE_DIR,
        "target_exact_steps": target_steps,
        "actual_optimizer_updates": actual_steps,
        "plan_frozen": plan_frz,
        "build_frozen": build_frz,
        "reload_frozen": reload_frz,
        "frozen_guard": frz_guard,
        "frozen_confirm": frz_confirm,
        "frozen_ret24": frz_ret24,
        "frozen_oof": frz_oof,
        "g2_vs_frozen_confirm": g2_vs_frz_confirm,
        "g1_vs_frozen_confirm": g1_vs_frz_confirm,
    }
    _write_json(out, payload)
    train_s = float(build_frz["train_receipt"]["elapsed_seconds"])
    _update_budget(ws, "train-frozen-g0", train_s, bucket="dev")
    _update_budget(ws, "eval-frozen-g0", max(0.0, time.perf_counter() - t0 - train_s), bucket="val")
    print(
        f"[phase3c:train-eval-frozen-g0] confirm={frz_confirm['passed']}/64 steps={actual_steps}/{target_steps} "
        f"(G2 vs frozen: {g2_vs_frz_confirm['n10_wins']}W:{g2_vs_frz_confirm['n01_losses']}L "
        f"p={g2_vs_frz_confirm['mcnemar_p1']:.4g})",
        flush=True,
    )
    return 0


def cmd_train_eval_placebo(args: argparse.Namespace) -> int:
    """Tightened Placebo Control (Stage-0 MUST-FIX #5): derange ONLY `D2(G1)`, keep `G1_replay` byte-identical."""
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_controls.json"
    if out.exists() and not args.force:
        print(f"[phase3c:train-eval-placebo] reusing {out}", flush=True)
        return 0

    t0 = time.perf_counter()
    g2_rec = _read_json(ws / "gen2_receipt.json")
    replay_meta = _read_json(ws / "stage_g2_replay.json")
    anchors_path, anchor_sha = _write_anchors(ws)
    target_steps = int(g2_rec["g2_optimizer_updates"])

    g2_clean = [
        json.loads(ln)
        for ln in Path(replay_meta["clean_primary_path"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    g1_replay = [
        json.loads(ln)
        for ln in (ws / "g1_self_discoveries.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Cyclic derangement ONLY on D2(G1) targets (within Tier-3); G1_replay stays 100% unshuffled!
    placebo_d2: list[dict[str, Any]] = []
    n2 = len(g2_clean)
    for i, rec in enumerate(g2_clean):
        donor = g2_clean[(i + 1) % n2] if n2 > 1 else (g1_replay[i % len(g1_replay)] if g1_replay else rec)
        wrong_ssa = donor["messages"][-1]["content"]
        new_rec = dict(rec)
        new_rec["provenance"] = "phase3c_placebo_d2_deranged"
        new_rec["ssa"] = wrong_ssa
        new_rec["messages"] = [
            rec["messages"][0],
            rec["messages"][1],
            {"role": "assistant", "content": wrong_ssa},
        ]
        placebo_d2.append(new_rec)

    placebo_rows = placebo_d2 + g1_replay
    random.Random(20261205).shuffle(placebo_rows)
    placebo_path = ws / "placebo_combined.jsonl"
    with placebo_path.open("w", encoding="utf-8") as f:
        for rec in placebo_rows:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    placebo_sha = lfr._sha256_file(placebo_path)

    g1_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G1_CLONE_DIR)
    plan_pl = dict(g2_rec["plan_g2"])
    plan_pl["plan_id"] = "p3c-placebo-d2-deranged"
    plan_pl["parent_model_sha256"] = g1_sha
    plan_pl["dataset_sha256"] = placebo_sha
    plan_pl["anchor_set_sha256"] = anchor_sha
    plan_pl_path = ws / "plan_placebo.json"
    _write_json(plan_pl_path, plan_pl)

    build_pl = lfr.compile_fork_on_spark_a0a0(
        plan_path=plan_pl_path,
        dataset_path=placebo_path,
        anchors_path=anchors_path,
        parent_remote_dir=G1_CLONE_DIR,
        clone_remote_dir=PLACEBO_CLONE_DIR,
        tag="p3c_placebo",
        epochs=args.epochs,
        lr=args.lr,
        exact_steps=target_steps,
        max_seq_len=MAX_SEQ_LEN,
        forbid_train_truncation=True,
    )
    actual_steps = int(build_pl["train_receipt"]["optimizer_updates"])
    if actual_steps != target_steps:
        raise RuntimeError(f"VOID_STEP_MISMATCH: placebo updates={actual_steps} != G2 updates={target_steps}")

    reload_pl = lfr._restart_vllm_container(
        lfr.FORK_HOST, "nemotron-fork", 8102, PLACEBO_CLONE_DIR, wait_timeout_s=1200
    )
    dev_guard = p3c.build_p3c_dev_guard(48)
    eval_confirm = p3c.build_p3c_eval_confirm(64)
    pl_guard = _eval_synth_split(FORK_ENDPOINT, dev_guard)
    pl_confirm = _eval_synth_split(FORK_ENDPOINT, eval_confirm)
    pl_ret24 = hor.eval_held_out_retention_24(FORK_ENDPOINT)
    pl_oof = lfr.eval_oof_36(FORK_ENDPOINT)

    g2_vs_pl_confirm = _paired_mcnemar(g2_rec["g2_confirm"]["per_task_ok"], pl_confirm["per_task_ok"])
    payload = {
        "created_at_utc": _now_utc(),
        "target_exact_steps": target_steps,
        "actual_optimizer_updates": actual_steps,
        "deranged_d2_count": len(placebo_d2),
        "untouched_g1_replay_count": len(g1_replay),
        "plan_placebo": plan_pl,
        "build_placebo": build_pl,
        "reload_placebo": reload_pl,
        "placebo_guard": pl_guard,
        "placebo_confirm": pl_confirm,
        "placebo_ret24": pl_ret24,
        "placebo_oof": pl_oof,
        "g2_vs_placebo_confirm": g2_vs_pl_confirm,
    }
    _write_json(out, payload)
    train_s = float(build_pl["train_receipt"]["elapsed_seconds"])
    _update_budget(ws, "train-placebo", train_s, bucket="dev")
    _update_budget(ws, "eval-placebo", max(0.0, time.perf_counter() - t0 - train_s), bucket="val")
    print(
        f"[phase3c:train-eval-placebo] confirm={pl_confirm['passed']}/64 steps={actual_steps}/{target_steps} "
        f"(G2 vs placebo: {g2_vs_pl_confirm['n10_wins']}W:{g2_vs_pl_confirm['n01_losses']}L "
        f"p={g2_vs_pl_confirm['mcnemar_p1']:.4g})",
        flush=True,
    )
    return 0


def cmd_decision_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    g1_rec = _read_json(ws / "gen1_receipt.json")
    g2_rec = _read_json(ws / "gen2_receipt.json")
    frz_rec = _read_json(ws / "stage_frozen_g0.json")
    pl_rec = _read_json(ws / "stage_controls.json")

    d2_g1_n = int(g2_rec["mine_g2"]["sft_record_count"])
    g2_vs_g0 = g2_rec["g2_vs_g0_confirm"]
    g2_vs_g1 = g2_rec["g2_vs_g1_confirm"]
    g2_vs_g1_t3 = g2_rec["g2_vs_g1_confirm_t3"]
    g2_vs_frz = frz_rec["g2_vs_frozen_confirm"]
    g2_vs_pl = pl_rec["g2_vs_placebo_confirm"]

    s2 = int(g2_rec["g2_optimizer_updates"])
    step_parity_ok = (
        int(frz_rec["actual_optimizer_updates"]) == s2 and int(pl_rec["actual_optimizer_updates"]) == s2
    )
    trunc_checks = [
        g1_rec["g0_confirm"]["truncation"],
        g1_rec["g1_confirm"]["truncation"],
        g2_rec["g2_confirm"]["truncation"],
        frz_rec["frozen_confirm"]["truncation"],
        pl_rec["placebo_confirm"]["truncation"],
    ]
    trunc_ok = all(
        float(t.get("think_trunc_rate", 0.0)) <= 0.05 and float(t.get("answer_trunc_rate", 0.0)) <= 0.05
        for t in trunc_checks
    )

    gates = {
        "d2_g1_floor_ok": d2_g1_n >= MIN_D2_G1_RECORDS,
        "g2_beats_g0_raw": float(g2_vs_g0["mcnemar_p1"]) < 0.05 and int(g2_vs_g0["net_gain"]) > 0,
        "g2_beats_g1": (
            int(g2_vs_g1["net_gain"]) >= 0
            and (float(g2_vs_g1["mcnemar_p1"]) < 0.05 or float(g2_vs_g1_t3["mcnemar_p1"]) < 0.05)
        ),
        "g2_beats_placebo": float(g2_vs_pl["mcnemar_p1"]) < 0.05 and int(g2_vs_pl["net_gain"]) > 0,
        "g2_beats_frozen_g0_fork": float(g2_vs_frz["mcnemar_p1"]) < 0.05 and int(g2_vs_frz["net_gain"]) > 0,
        "g1_retention_ok": bool(g1_rec["retention"]["retention_ok"]),
        "g2_retention_ok": bool(g2_rec["retention"]["retention_ok"]),
        "exact_step_parity_ok": step_parity_ok,
        "truncation_ok": trunc_ok,
    }
    promote = all(gates.values())
    decision = "PROMOTE" if promote else "HOLD"
    payload = {
        "decided_at_utc": _now_utc(),
        "decision": decision,
        "promote_to_lockbox": promote,
        "d2_g1_unique_records": d2_g1_n,
        "d2_frozen_g0_unique_records": int(_read_json(ws / "stage_mine_frozen_g2.json")["sft_record_count"]),
        "gates": gates,
        "g2_vs_g0_confirm": g2_vs_g0,
        "g2_vs_g1_confirm": g2_vs_g1,
        "g2_vs_g1_confirm_t3": g2_vs_g1_t3,
        "g2_vs_placebo_confirm": g2_vs_pl,
        "g2_vs_frozen_confirm": g2_vs_frz,
        "g1_vs_frozen_confirm": frz_rec["g1_vs_frozen_confirm"],
        "g2_retention": g2_rec["retention"],
    }
    _write_json(ws / "decision_lockbox.json", payload)
    print(f"[phase3c:decision-lockbox] decision={decision} gates={gates}", file=sys.stderr, flush=True)
    # Emit clean branch tag on stdout for Lattice condition node.
    print(decision, end="", flush=True)
    return 0


def _collect_lockbox_attempts(
    endpoint: str,
    public_tasks: Sequence[Mapping[str, Any]],
    *,
    arm_tag: str,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=180.0,
        enable_thinking=p3c.P3C_UNIFIED_ENABLE_THINKING,
    )

    def _one(pt: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(pt["task_id"])
        fn_name = str(pt.get("fn_name") or pt.get("function_name") or "")
        spec = str(pt.get("spec_text") or pt.get("spec_desc") or pt.get("spec") or "")
        raw_params = pt.get("param_names")
        if isinstance(raw_params, list) and raw_params:
            param_decls = [f"{p if str(p).startswith('%') else '%' + str(p)}: i64" for p in raw_params]
        elif "num_params" in pt:
            param_decls = ["%a: i64", "%b: i64", "%c: i64", "%d: i64"][: int(pt["num_params"])]
        else:
            raise ValueError(f"E_LOCKBOX_SCHEMA_MISSING: missing param_names/num_params in {tid}")
        if not fn_name or not spec:
            raise ValueError(f"E_LOCKBOX_SCHEMA_MISSING: missing fn_name/spec_text in {tid}")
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
                {"role": "system", "content": p3c.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            seed=20261203,
        )
        ssa = bn.extract_noble_ssa_function(r.content)
        return {
            "task_id": tid,
            "ssa_source": ssa,
            "claimed_pass": False,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, public_tasks))


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    """Single-use multi-arm blind external `environment-lab` lockbox (`G0_raw`, `G2`, `frozen_G0_fork`, `G1`)."""
    ws = Path(args.ws_dir).resolve()
    sentinel = ws / "lockbox_minted.json"
    if sentinel.exists():
        raise RuntimeError(f"REFUSED_REROLL: lockbox sentinel already exists at {sentinel}")

    dec = _read_json(ws / "decision_lockbox.json")
    if dec.get("decision") != "PROMOTE":
        raise RuntimeError(f"REFUSED_LOCKBOX_ON_HOLD: decision_lockbox={dec.get('decision')!r}")

    t0 = time.perf_counter()
    lockbox_root = ws / "external_lockbox"
    lockbox_id = f"envlab-noble-ssa0-p3c-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    minted = elb.mint_lockbox(lockbox_root, lockbox_id=lockbox_id)
    _write_json(sentinel, {"minted_at_utc": _now_utc(), "lockbox_id": lockbox_id, "ledger_path": str(minted.ledger_path)})

    pub_tasks = list(minted.public_tasks["tasks"])
    g0_rec = _read_json(ws / "stage_baseline.json")
    g1_rec = _read_json(ws / "gen1_receipt.json")
    g2_rec = _read_json(ws / "gen2_receipt.json")
    frz_rec = _read_json(ws / "stage_frozen_g0.json")

    # 1. Baseline: immutable G0_raw on gb10-node-1
    base_resps = _collect_lockbox_attempts(PARENT_ENDPOINT, pub_tasks, arm_tag="g0_raw")
    # 2. Candidate: G2 on gb10-node-2
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G2_CLONE_DIR, wait_timeout_s=1200)
    cand_resps = _collect_lockbox_attempts(FORK_ENDPOINT, pub_tasks, arm_tag="g2")
    # 3. Extra Arm 1: frozen_G0_fork on gb10-node-2
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, FROZEN_CLONE_DIR, wait_timeout_s=1200)
    frz_resps = _collect_lockbox_attempts(FORK_ENDPOINT, pub_tasks, arm_tag="frozen_g0_fork")
    # 4. Extra Arm 2: G1 on gb10-node-2
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, G1_CLONE_DIR, wait_timeout_s=1200)
    g1_resps = _collect_lockbox_attempts(FORK_ENDPOINT, pub_tasks, arm_tag="g1")

    extra_arms = [
        {
            "arm_id": "frozen_g0_fork",
            "model_sha256": str(frz_rec["build_frozen"]["clone_sha256"]),
            "responses": frz_resps,
        },
        {
            "arm_id": "g1",
            "model_sha256": str(g1_rec["build_g1"]["clone_sha256"]),
            "responses": g1_resps,
        },
    ]

    sub_payload = elb.build_submission_payload(
        lockbox_id=lockbox_id,
        attempt_id="p3c-g2-vs-g0raw-4arm",
        model_label="nemotron-3.5-lightning-30b-a3b-bf16",
        candidate_arm_id="g2",
        candidate_sha256=str(g2_rec["build_g2"]["clone_sha256"]),
        root_arm_id="g0_raw",
        root_sha256=str(g0_rec["g0_index_sha"]),
        arms={"g0_raw": base_resps, "g2": cand_resps},
        extra_arms=extra_arms,
    )
    sub_path = lockbox_root / "submission_p3c_4arm.json"
    _write_json(sub_path, sub_payload)
    graded = elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_1")
    replay_refused = False
    try:
        elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_2_refused")
    except elb.LockboxReplayRefusedError:
        replay_refused = True
    if not replay_refused:
        raise RuntimeError("VOID_LOCKBOX_REPLAY_NOT_REFUSED: 2nd replay was not refused!")

    extra_cmps = {c["arm_id"]: c for c in graded.aggregate_verdict.get("extra_arm_comparisons", [])}
    frz_cmp = extra_cmps.get("frozen_g0_fork", {})
    lockbox_beats_frozen = bool(
        frz_cmp
        and int(frz_cmp.get("candidate_only_win", 0)) > int(frz_cmp.get("arm_only_win", 0))
        and float(frz_cmp.get("mcnemar_p_one_sided", 1.0)) < 0.05
    )

    summary = {
        "graded_at_utc": _now_utc(),
        "lockbox_id": lockbox_id,
        "decision": graded.decision,
        "passed": graded.passed,
        "lockbox_beats_frozen_g0_fork": lockbox_beats_frozen,
        "conjunctive_lockbox_pass": bool(graded.passed and lockbox_beats_frozen and replay_refused),
        "second_replay_refused": replay_refused,
        "aggregate_verdict": graded.aggregate_verdict,
        "grade_dir": str(graded.grade_dir),
    }
    _write_json(ws / "envlab_blind_lockbox_result.json", summary)
    _update_budget(ws, "envlab-blind-lockbox", time.perf_counter() - t0, bucket="val")
    print(
        f"[phase3c:envlab-blind-lockbox] decision={graded.decision} "
        f"beats_frozen={lockbox_beats_frozen} replay_refused={replay_refused}",
        flush=True,
    )
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dec = _read_json(ws / "decision_lockbox.json")
    payload = {
        "recorded_at_utc": _now_utc(),
        "status": "LOCKBOX_UNSPENT_HELD",
        "decision_lockbox": dec,
    }
    _write_json(ws / "lockbox_held.json", payload)
    print(f"[phase3c:lockbox-held] blind external lockbox preserved unspent (gates={dec.get('gates')})", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Atomic stage handlers for Phase-3c Lattice DAG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in (
        "baseline",
        "mine-g1",
        "train-eval-g1",
        "mine-g2",
        "prepare-g2-replay",
        "train-eval-g2",
        "mine-frozen-g0-g2",
        "train-eval-frozen-g0",
        "train-eval-placebo",
        "decision-lockbox",
        "envlab-blind-lockbox",
        "lockbox-held",
    ):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")
        if name.startswith("train-eval-"):
            p.add_argument("--merge-scale", type=float, default=1.0)
            p.add_argument("--epochs", type=int, default=3)
            p.add_argument("--lr", type=float, default=1e-4 if name == "train-eval-g1" else 8e-5)

    ns = ap.parse_args(argv)
    dispatch = {
        "baseline": cmd_baseline,
        "mine-g1": cmd_mine_g1,
        "train-eval-g1": cmd_train_eval_g1,
        "mine-g2": cmd_mine_g2,
        "prepare-g2-replay": cmd_prepare_g2_replay,
        "train-eval-g2": cmd_train_eval_g2,
        "mine-frozen-g0-g2": cmd_mine_frozen_g0_g2,
        "train-eval-frozen-g0": cmd_train_eval_frozen_g0,
        "train-eval-placebo": cmd_train_eval_placebo,
        "decision-lockbox": cmd_decision_lockbox,
        "envlab-blind-lockbox": cmd_envlab_blind_lockbox,
        "lockbox-held": cmd_lockbox_held,
    }
    return dispatch[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())
