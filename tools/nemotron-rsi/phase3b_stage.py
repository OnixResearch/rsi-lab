#!/usr/bin/env python3
"""Atomic single-stage handlers for `workflows/nemotron-phase3b-synthesis-rsi.ncl`.

Follows the Lattice-First Orchestration Mandate: this module NEVER orchestrates
multi-stage workflows. Each subcommand executes ONE atomic, idempotent stage
invoked by its own typed Lattice DAG node:
  - `baseline`
  - `mine-g1`
  - `train-eval-g1`
  - `mine-g2`
  - `prepare-g2-replay`
  - `train-eval-g2`
  - `mine-frozen-g0-g2`
  - `train-eval-frozen-g0`
  - `train-eval-placebo`
  - `decision-lockbox`
  - `envlab-blind-lockbox`
  - `lockbox-held`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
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
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import phase3b_synthesis_tasks as p3b  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.noble_ssa_verifier import (  # noqa: E402
    make_noble_ssa_verifier,
    verify_noble_ssa,
)
import re  # noqa: E402
from swarm_comm.runtime import (  # noqa: E402
    NemotronSwarmOrchestrator,
    SwarmConfig,
    SwarmTask,
)

DEFAULT_P3B_WS = _REPO_ROOT / "data" / "evidence" / "nemotron_rsi_phase3b"
PARENT_HOST = lfr.PARENT_HOST
FORK_HOST = lfr.FORK_HOST
PARENT_URL = lfr.PARENT_URL
FORK_URL = lfr.FORK_URL
MODELS_ROOT = lfr.MODELS_ROOT


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record_budget(ws_dir: Path, stage_name: str, phase: str, secs: float) -> dict[str, Any]:
    """Track cumulative Spark worker-seconds (`AGENTS.md §1`: <= 7,200s DEV, <= 7,200s VAL)."""
    path = ws_dir / "budget_ledger.json"
    ledger = _read_json(path) if path.is_file() else {"dev_worker_secs": 0.0, "val_worker_secs": 0.0, "stages": {}}
    if stage_name not in ledger["stages"]:
        ledger["stages"][stage_name] = {"phase": phase, "worker_secs": round(secs, 2)}
        if phase == "dev":
            ledger["dev_worker_secs"] = round(float(ledger["dev_worker_secs"]) + secs, 2)
        else:
            ledger["val_worker_secs"] = round(float(ledger["val_worker_secs"]) + secs, 2)
        _write_json(path, ledger)
    return ledger


def _alpha_ssa_sha(ssa: str) -> str:
    """Canonical alpha-normalized SSA digest (renames fn + %regs in first-appearance order)."""
    cleaned = re.sub(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*", "fn _", ssa.strip())
    reg_map: dict[str, str] = {}

    def _repl(m: re.Match[str]) -> str:
        name = m.group(0)
        if name not in reg_map:
            reg_map[name] = f"%r{len(reg_map)}"
        return reg_map[name]

    norm = re.sub(r"%[A-Za-z0-9_]+", _repl, cleaned)
    norm = " ".join(norm.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def eval_solo_synth_tasks(
    endpoint: str,
    tasks: Sequence[p3b.Phase3bSynthTask],
    *,
    max_workers: int = 4,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Deterministic `temp=0.0` from-scratch `noble-ssa/0` synthesis evaluation."""
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)

    def _one(task: p3b.Phase3bSynthTask) -> tuple[str, int, bool, str]:
        r = client.complete(
            "p3b_solo",
            [
                {"role": "system", "content": p3b.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": task.format_solo_prompt()},
            ],
            max_tokens=512,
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
        return task.task_id, task.tier, bool(v.ok), str(v.err_code)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_task_ok = {tid: ok for tid, _, ok, _ in rows}
    err_counts: dict[str, int] = {}
    for _, _, _, ec_code in rows:
        err_counts[ec_code] = err_counts.get(ec_code, 0) + 1
    t1_passed = sum(1 for _, tr, ok, _ in rows if tr == 1 and ok)
    t1_total = sum(1 for _, tr, _, _ in rows if tr == 1)
    t2_passed = sum(1 for _, tr, ok, _ in rows if tr == 2 and ok)
    t2_total = sum(1 for _, tr, _, _ in rows if tr == 2)
    passed = sum(1 for ok in per_task_ok.values() if ok)
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "tier1_passed": t1_passed,
        "tier1_total": t1_total,
        "tier2_passed": t2_passed,
        "tier2_total": t2_total,
        "error_code_counts": err_counts,
        "per_task_ok": per_task_ok,
        "truncation": client.truncation.to_dict(),
        "wall_secs": round(time.perf_counter() - t0, 2),
    }


def mine_synth_self_recoveries(
    endpoint: str,
    tasks: Sequence[p3b.Phase3bSynthTask],
    *,
    out_jsonl: Path,
    gen_tag: str,
    max_workers: int = 4,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Autonomous 3-agent NWSP-1 from-scratch synthesis mining (`teacher_calls = 0`).

    Records pure from-scratch synthesis SFT pairs (`SOLO_SYNTH_SYSTEM_PROMPT` +
    `task.format_solo_prompt()` -> verified `noble-ssa/0` function) with explicit
    `data-lab` lineage fields (`record_id`, `family`, `teacher_calls: 0`, `ssa`, `scope`).
    """
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)
    orch = NemotronSwarmOrchestrator(
        client,
        config=SwarmConfig(
            max_wire_bytes=256,
            strict_u1=False,
            allow_u1_kv=True,
            max_repair_rounds=6,
            max_wire_retries=1,
            enable_weight_handoff=False,
            max_tokens_per_hop=256,
            temperature=0.0,
            round_temperatures=(0.0, 0.0, 0.80, 1.05, 1.25, 1.45),
            enable_patcher_synthesis=True,
            patcher_synthesis_max_tokens=512,
            revert_on_syntax_error=True,
            audit_initial_on_public_pass=True,
            seed=seed,
        ),
    )

    def _mine_one(task: p3b.Phase3bSynthTask) -> dict[str, Any]:
        # 1. Deterministic Solo synthesis attempt
        r_solo = client.complete(
            "p3b_mine_solo",
            [
                {"role": "system", "content": p3b.SOLO_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": task.format_solo_prompt()},
            ],
            max_tokens=512,
            temperature=0.0,
            seed=seed + task.variant,
        )
        solo_ssa = bn.extract_noble_ssa_function(r_solo.content)
        v_solo = verify_noble_ssa(
            solo_ssa,
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        solo_ok = bool(v_solo.ok)

        # 2. If Solo already passed all 128 BV64 vectors, admit directly (0 wasted retries).
        # Otherwise, seed the 3-agent NWSP-1 swarm with the model's own failed Solo draft
        # so Scout + Patcher receive exact public counterexamples & E_SSA_* diagnostics!
        if solo_ok:
            return {
                "task": task,
                "solo_ok": True,
                "swarm_ok": True,
                "best_ssa": solo_ssa.strip(),
                "metrics": None,
            }

        seed_code = solo_ssa.strip() if solo_ssa.strip() else task.case.buggy_ssa
        st = SwarmTask(
            task_id=task.task_id,
            spec=(
                f"Synthesize/repair {task.signature} implementing: {task.spec_text} "
                "(17 valid opcodes only; NO i64.const — use integer literals directly as operands)."
            ),
            scope=task.case.scope,
            initial_code=seed_code,
        )
        verifier_fn = make_noble_ssa_verifier(
            task.case.spec_fn,
            expected_params=task.num_params,
            public_vectors=task.pub_vecs,
            hidden_vectors=task.hid_vecs,
        )
        receipt = orch.run_episode(st, verifier=verifier_fn)
        swarm_ok = bool(receipt.public_passed and receipt.hidden_passed)
        best_ssa: str | None = None
        if swarm_ok and receipt.final_code.strip():
            recheck = verify_noble_ssa(
                receipt.final_code,
                task.case.spec_fn,
                expected_params=task.num_params,
                public_vectors=task.pub_vecs,
                hidden_vectors=task.hid_vecs,
            )
            if recheck.ok:
                best_ssa = receipt.final_code.strip()
            else:
                swarm_ok = False

        return {
            "task": task,
            "solo_ok": False,
            "swarm_ok": swarm_ok,
            "best_ssa": best_ssa,
            "metrics": receipt.metrics,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_mine_one, tasks))

    solo_passed = sum(1 for r in results if r["solo_ok"])
    swarm_passed = sum(1 for r in results if r["swarm_ok"])
    n10 = sum(1 for r in results if r["swarm_ok"] and not r["solo_ok"])
    n01 = sum(1 for r in results if r["solo_ok"] and not r["swarm_ok"])

    # Deduplicate within-split by alpha-normalized SSA SHA so data-lab audit is 100% clean
    seen_alpha: set[str] = set()
    sft_records: list[dict[str, Any]] = []
    for r in results:
        if r["best_ssa"] is None:
            continue
        t: p3b.Phase3bSynthTask = r["task"]
        ssa = r["best_ssa"].strip()
        a_sha = _alpha_ssa_sha(ssa)
        if a_sha in seen_alpha:
            continue
        seen_alpha.add(a_sha)
        sft_records.append(
            {
                "id": f"p3b-{gen_tag}-{t.task_id}",
                "record_id": f"p3b-{gen_tag}-{t.task_id}",
                "family": t.family,
                "tier": t.tier,
                "scope": t.case.scope,
                "prompt": t.format_solo_prompt(),
                "ssa": ssa,
                "alpha_ssa_sha256": a_sha,
                "provenance": f"phase3b_{gen_tag}_self_discovery",
                "teacher_calls": 0,
                "messages": [
                    {"role": "system", "content": p3b.SOLO_SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": t.format_solo_prompt()},
                    {"role": "assistant", "content": ssa},
                ],
            }
        )

    rng = random.Random(seed)
    rng.shuffle(sft_records)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    ds_sha = lfr._sha256_file(out_jsonl)

    total_hops = sum(r["metrics"].total_hops for r in results if r["metrics"] is not None)
    valid_hops = sum(r["metrics"].accepted_frames for r in results if r["metrics"] is not None)
    wire_rate = round(valid_hops / total_hops, 6) if total_hops else 0.0

    return {
        "gen_tag": gen_tag,
        "split_id": tasks[0].split_id if tasks else "",
        "n_tasks": len(tasks),
        "solo_passed": solo_passed,
        "swarm_passed": swarm_passed,
        "either_passed": sum(1 for r in results if r["best_ssa"] is not None),
        "n10_recoveries": n10,
        "n01_losses": n01,
        "mcnemar_p1": rg.exact_mcnemar_one_sided(n10, n01),
        "sft_record_count": len(sft_records),
        "dataset_path": str(out_jsonl),
        "dataset_sha256": ds_sha,
        "wire_valid_rate": wire_rate,
        "total_hops": total_hops,
        "valid_hops": valid_hops,
        "truncation": client.truncation.to_dict(),
        "teacher_calls": 0,
        "worker_secs": round(time.perf_counter() - t0, 2),
    }


def _dedup_merge_jsonl(primary_path: Path, replay_path: Path, out_path: Path, *, seed: int) -> dict[str, Any]:
    """Combine primary (G2) + replay (G1) records, strictly deduplicating by alpha-normalized SSA SHA."""
    prim_rows = [json.loads(ln) for ln in primary_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rep_rows = [json.loads(ln) for ln in replay_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_alpha: set[str] = set()
    kept_primary: list[dict[str, Any]] = []
    kept_replay: list[dict[str, Any]] = []

    for r in rep_rows:
        a_sha = r.get("alpha_ssa_sha256") or _alpha_ssa_sha(r.get("ssa") or r["messages"][-1]["content"])
        if a_sha not in seen_alpha:
            seen_alpha.add(a_sha)
            kept_replay.append(r)

    dropped_cross_gen = 0
    for r in prim_rows:
        a_sha = r.get("alpha_ssa_sha256") or _alpha_ssa_sha(r.get("ssa") or r["messages"][-1]["content"])
        if a_sha in seen_alpha:
            dropped_cross_gen += 1
            continue
        seen_alpha.add(a_sha)
        kept_primary.append(r)

    combined = kept_primary + kept_replay
    random.Random(seed).shuffle(combined)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    # Also write strictly disjoint G2-only JSONL so `data-lab audit-multigen-lineage` confirms 0 cross-gen overlap!
    g2_clean_path = out_path.parent / "g2_self_discoveries_clean.jsonl"
    with g2_clean_path.open("w", encoding="utf-8") as f:
        for rec in kept_primary:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "combined_path": str(out_path),
        "combined_sha256": lfr._sha256_file(out_path),
        "g2_clean_path": str(g2_clean_path),
        "g2_kept": len(kept_primary),
        "g1_replay_kept": len(kept_replay),
        "dropped_cross_gen_dups": dropped_cross_gen,
        "total_combined": len(combined),
    }


def _ensure_anchors(ws_dir: Path) -> tuple[Path, str]:
    anchors_path = ws_dir / "chat_anchors_36.jsonl"
    if not anchors_path.is_file():
        anchors = ec.build_chat_anchors_36()
        ws_dir.mkdir(parents=True, exist_ok=True)
        with anchors_path.open("w", encoding="utf-8") as f:
            for a in anchors:
                f.write(json.dumps(a, sort_keys=True) + "\n")
    return anchors_path, lfr._sha256_file(anchors_path)


def _export_heldout_jsonl(tasks: Sequence[p3b.Phase3bSynthTask], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(
                json.dumps(
                    {
                        "record_id": t.task_id,
                        "family": t.family,
                        "scope": t.case.scope,
                        "prompt": t.format_solo_prompt(),
                        "ssa": t.case.fixed_ssa,
                    },
                    sort_keys=True,
                )
                + "\n"
            )


def run_stage(stage: str, ws_dir: Path, *, merge_scale: float, epochs: int, lr: float) -> int:
    ws_dir.mkdir(parents=True, exist_ok=True)
    anchors_path, anchors_sha = _ensure_anchors(ws_dir)

    if stage == "baseline":
        out = ws_dir / "stage_baseline.json"
        if out.is_file():
            print("[p3b:baseline] cached", flush=True)
            return 0
        dev_guard = p3b.build_p3b_dev_guard(48)
        eval_confirm = p3b.build_p3b_eval_confirm(64)
        _export_heldout_jsonl(dev_guard, ws_dir / "dev_guard_manifest.jsonl")
        _export_heldout_jsonl(eval_confirm, ws_dir / "eval_confirm_manifest.jsonl")
        kc_guard = p3b.run_rule_kill_control(dev_guard)
        kc_confirm = p3b.run_rule_kill_control(eval_confirm)
        if not (kc_guard["rule_kill_ok"] and kc_confirm["rule_kill_ok"]):
            raise RuntimeError(f"VOID_RULE_SOLVABLE: {kc_guard} / {kc_confirm}")
        g0_pid = int(lfr._ssh(PARENT_HOST, "docker inspect nemotron-parent --format '{{.State.Pid}}'"))
        g0_index_sha = lfr._remote_model_index_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")
        g0_guard = eval_solo_synth_tasks(PARENT_URL, dev_guard)
        g0_confirm = eval_solo_synth_tasks(PARENT_URL, eval_confirm)
        g0_oof = lfr.eval_oof_36(PARENT_URL)
        _write_json(
            out,
            {
                "evaluated_at_utc": _utc_now(),
                "g0_pid": g0_pid,
                "g0_index_sha": g0_index_sha,
                "rule_kill_control": {"dev_guard": kc_guard, "eval_confirm": kc_confirm},
                "g0_guard": g0_guard,
                "g0_confirm": g0_confirm,
                "g0_oof": g0_oof,
            },
        )
        print(
            f"[p3b:baseline] G0* GUARD={g0_guard['passed']}/48 (T1={g0_guard['tier1_passed']}/24 T2={g0_guard['tier2_passed']}/24) "
            f"CONFIRM={g0_confirm['passed']}/64 OOF={g0_oof['passed']}/36",
            flush=True,
        )
        return 0

    if stage == "mine-g1":
        out = ws_dir / "stage_mine_g1.json"
        g1_ds = ws_dir / "g1_self_discoveries.jsonl"
        if out.is_file() and g1_ds.is_file():
            print("[p3b:mine-g1] cached", flush=True)
            return 0
        dev_g1 = p3b.build_p3b_dev_rsi_g1(64)
        res = mine_synth_self_recoveries(PARENT_URL, dev_g1, out_jsonl=g1_ds, gen_tag="g1", seed=20261211)
        _write_json(out, res)
        print(f"[p3b:mine-g1] Solo={res['solo_passed']}/64 Swarm={res['swarm_passed']}/64 SFT={res['sft_record_count']}", flush=True)
        return 0

    if stage == "train-eval-g1":
        out = ws_dir / "gen1_receipt.json"
        if out.is_file():
            print("[p3b:train-eval-g1] cached", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        mine_g1 = _read_json(ws_dir / "stage_mine_g1.json")
        g1_ds = ws_dir / "g1_self_discoveries.jsonl"
        plan_path = ws_dir / "plan_g1.json"
        plan_g1 = lfr.author_autonomous_edit_plan(
            PARENT_URL,
            plan_id="nemotron35-phase3b-synth-g1",
            parent_model_sha256=base["g0_index_sha"],
            dataset_sha256=mine_g1["dataset_sha256"],
            anchor_set_sha256=anchors_sha,
            out_path=plan_path,
            merge_scale=merge_scale,
        )
        g1_remote = f"{MODELS_ROOT}/nemotron-p3b-g1-clone"
        build_g1 = lfr.compile_fork_on_spark_a0a0(
            plan_path=plan_path,
            dataset_path=g1_ds,
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=g1_remote,
            tag="p3b_g1",
            epochs=epochs,
            lr=lr,
        )
        reload_g1 = lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g1_remote)
        dev_guard = p3b.build_p3b_dev_guard(48)
        eval_confirm = p3b.build_p3b_eval_confirm(64)
        g1_guard = eval_solo_synth_tasks(FORK_URL, dev_guard)
        g1_confirm = eval_solo_synth_tasks(FORK_URL, eval_confirm)
        g1_oof = lfr.eval_oof_36(FORK_URL)
        c_guard = lfr.paired_contrast(base["g0_guard"]["per_task_ok"], g1_guard["per_task_ok"])
        g1_oof_losses = sum(1 for k, v in base["g0_oof"]["per_id_ok"].items() if v and not g1_oof["per_id_ok"].get(k, False))
        g1_promoted = c_guard["net_gain"] >= 1 and c_guard["old_code_loss_rate"] <= 0.15 and g1_oof_losses == 0
        _write_json(
            out,
            {
                "g0_guard": base["g0_guard"],
                "g0_confirm": base["g0_confirm"],
                "g0_oof": base["g0_oof"],
                "mine_g1": mine_g1,
                "plan_g1": plan_g1,
                "build_g1": build_g1,
                "reload_g1": reload_g1,
                "g1_guard": g1_guard,
                "g1_confirm": g1_confirm,
                "g1_oof": g1_oof,
                "g1_vs_g0_guard": c_guard,
                "g1_oof_gross_losses": g1_oof_losses,
                "g1_promoted": g1_promoted,
            },
        )
        print(
            f"[p3b:train-eval-g1] G1 GUARD={g1_guard['passed']}/48 ({c_guard['n10_wins']}W:{c_guard['n01_losses']}L) "
            f"CONFIRM={g1_confirm['passed']}/64 OOF_losses={g1_oof_losses} PROMOTED={g1_promoted}",
            flush=True,
        )
        return 0

    if stage == "mine-g2":
        out = ws_dir / "stage_mine_g2.json"
        g2_ds = ws_dir / "g2_self_discoveries.jsonl"
        if out.is_file() and g2_ds.is_file():
            print("[p3b:mine-g2] cached", flush=True)
            return 0
        # Ensure hot G1 is serving on gb10-node-2:8102 (reuses hot container, zero 28 GB copy!)
        g1_remote = f"{MODELS_ROOT}/nemotron-p3b-g1-clone"
        lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g1_remote)
        dev_g2 = p3b.build_p3b_dev_rsi_g2(64)
        res = mine_synth_self_recoveries(FORK_URL, dev_g2, out_jsonl=g2_ds, gen_tag="g2", seed=20261212)
        _write_json(out, res)
        print(f"[p3b:mine-g2] G1 Tier-2 Solo={res['solo_passed']}/64 Swarm={res['swarm_passed']}/64 SFT={res['sft_record_count']}", flush=True)
        return 0

    if stage == "prepare-g2-replay":
        out = ws_dir / "stage_g2_replay.json"
        meta = _dedup_merge_jsonl(
            ws_dir / "g2_self_discoveries.jsonl",
            ws_dir / "g1_self_discoveries.jsonl",
            ws_dir / "g2_with_replay.jsonl",
            seed=20261213,
        )
        _write_json(out, meta)
        print(f"[p3b:prepare-g2-replay] g2_kept={meta['g2_kept']} g1_replay={meta['g1_replay_kept']} dropped_dups={meta['dropped_cross_gen_dups']}", flush=True)
        return 0

    if stage == "train-eval-g2":
        out = ws_dir / "gen2_receipt.json"
        if out.is_file():
            print("[p3b:train-eval-g2] cached", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        mine_g2 = _read_json(ws_dir / "stage_mine_g2.json")
        rep_meta = _read_json(ws_dir / "stage_g2_replay.json")
        g2_ds = ws_dir / "g2_with_replay.jsonl"
        g1_remote = f"{MODELS_ROOT}/nemotron-p3b-g1-clone"
        g1_idx = lfr._remote_model_index_sha(FORK_HOST, g1_remote)
        plan_path = ws_dir / "plan_g2.json"
        plan_g2 = lfr.author_autonomous_edit_plan(
            PARENT_URL,
            plan_id="nemotron35-phase3b-synth-g2",
            parent_model_sha256=g1_idx,
            dataset_sha256=rep_meta["combined_sha256"],
            anchor_set_sha256=anchors_sha,
            out_path=plan_path,
            merge_scale=merge_scale,
        )
        g2_remote = f"{MODELS_ROOT}/nemotron-p3b-g2-clone"
        build_g2 = lfr.compile_fork_on_spark_a0a0(
            plan_path=plan_path,
            dataset_path=g2_ds,
            anchors_path=anchors_path,
            parent_remote_dir=g1_remote,
            clone_remote_dir=g2_remote,
            tag="p3b_g2",
            epochs=epochs,
            lr=lr,
        )
        reload_g2 = lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g2_remote)
        dev_guard = p3b.build_p3b_dev_guard(48)
        eval_confirm = p3b.build_p3b_eval_confirm(64)
        g2_guard = eval_solo_synth_tasks(FORK_URL, dev_guard)
        g2_confirm = eval_solo_synth_tasks(FORK_URL, eval_confirm)
        g2_oof = lfr.eval_oof_36(FORK_URL)
        c_g1_guard = lfr.paired_contrast(g1["g1_guard"]["per_task_ok"], g2_guard["per_task_ok"])
        c_g0_guard = lfr.paired_contrast(base["g0_guard"]["per_task_ok"], g2_guard["per_task_ok"])
        c_g0_conf = lfr.paired_contrast(base["g0_confirm"]["per_task_ok"], g2_confirm["per_task_ok"])
        g2_oof_losses = sum(1 for k, v in base["g0_oof"]["per_id_ok"].items() if v and not g2_oof["per_id_ok"].get(k, False))
        _write_json(
            out,
            {
                "mine_g2": mine_g2,
                "replay_meta": rep_meta,
                "plan_g2": plan_g2,
                "build_g2": build_g2,
                "reload_g2": reload_g2,
                "g2_guard": g2_guard,
                "g2_confirm": g2_confirm,
                "g2_oof": g2_oof,
                "g2_vs_g1_guard": c_g1_guard,
                "g2_vs_g0_guard": c_g0_guard,
                "g2_vs_g0_confirm": c_g0_conf,
                "g2_oof_gross_losses": g2_oof_losses,
                "g2_promoted": (c_g0_guard["net_gain"] >= 1 and g2_oof_losses == 0),
            },
        )
        print(
            f"[p3b:train-eval-g2] G2 GUARD={g2_guard['passed']}/48 CONFIRM={g2_confirm['passed']}/64 "
            f"(vs G0* {c_g0_conf['n10_wins']}W:{c_g0_conf['n01_losses']}L p1={c_g0_conf['mcnemar_p1']:.4g}) OOF_losses={g2_oof_losses}",
            flush=True,
        )
        return 0

    if stage == "mine-frozen-g0-g2":
        out = ws_dir / "stage_mine_frozen_g2.json"
        fg2_ds = ws_dir / "frozen_g0_dev_g2.jsonl"
        comb_ds = ws_dir / "frozen_g0_combined.jsonl"
        fg2_clean_ds = ws_dir / "frozen_g0_dev_g2_clean.jsonl"
        if out.is_file() and fg2_ds.is_file() and comb_ds.is_file() and fg2_clean_ds.is_file():
            print("[p3b:mine-frozen-g0-g2] cached", flush=True)
            return 0
        dev_g2 = p3b.build_p3b_dev_rsi_g2(64)
        # IDENTICAL seed (20261212) as `mine-g2` for strict matched-budget fairness!
        res = mine_synth_self_recoveries(PARENT_URL, dev_g2, out_jsonl=fg2_ds, gen_tag="frozen_g0_g2", seed=20261212)
        comb_meta = _dedup_merge_jsonl(fg2_ds, ws_dir / "g1_self_discoveries.jsonl", comb_ds, seed=20261215)
        # Preserve clean disjoint frozen_g0 G2 split for Rust `data-lab audit-multigen-lineage`
        (ws_dir / "g2_self_discoveries_clean.jsonl").replace(fg2_clean_ds) if not (ws_dir / "stage_g2_replay.json").is_file() else None
        # Write frozen_g0_dev_g2_clean.jsonl without touching g2_self_discoveries_clean.jsonl!
        g1_alphas = {
            (r.get("alpha_ssa_sha256") or _alpha_ssa_sha(r.get("ssa") or r["messages"][-1]["content"]))
            for r in (json.loads(ln) for ln in (ws_dir / "g1_self_discoveries.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        fg2_clean_rows = []
        for ln in fg2_ds.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            a_sha = rec.get("alpha_ssa_sha256") or _alpha_ssa_sha(rec.get("ssa") or rec["messages"][-1]["content"])
            if a_sha not in g1_alphas:
                fg2_clean_rows.append(rec)
        fg2_clean_ds.write_text("\n".join(json.dumps(r, sort_keys=True) for r in fg2_clean_rows) + ("\n" if fg2_clean_rows else ""), encoding="utf-8")
        res["combined_meta"] = comb_meta
        _write_json(out, res)
        _record_budget(ws_dir, "mine-frozen-g0-g2", "dev", float(res["worker_secs"]))
        print(
            f"[p3b:mine-frozen-g0-g2] G0* Tier-2 Solo={res['solo_passed']}/64 Swarm={res['swarm_passed']}/64 "
            f"combined={comb_meta['total_combined']}",
            flush=True,
        )
        return 0

    if stage == "train-eval-frozen-g0":
        out = ws_dir / "stage_frozen_g0.json"
        if out.is_file():
            print("[p3b:train-eval-frozen-g0] cached", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        g2 = _read_json(ws_dir / "gen2_receipt.json")
        comb_ds = ws_dir / "frozen_g0_combined.jsonl"
        comb_sha = lfr._sha256_file(comb_ds)
        # Clone plan_g2 directly so rank, alpha, layer_indices, pnull_*, merge_scale are 100% IDENTICAL!
        plan_fr = dict(g2["plan_g2"])
        plan_fr["plan_id"] = "nemotron35-phase3b-control-frozen-g0"
        plan_fr["parent_model_sha256"] = base["g0_index_sha"]
        plan_fr["dataset_sha256"] = comb_sha
        plan_fr["notes"] = "Matched-total-budget frozen-G0 control (identical hyperparameters to G2)"
        plan_path = ws_dir / "plan_frozen_g0.json"
        _write_json(plan_path, plan_fr)
        # Match cumulative optimizer updates of G1 + G2 so frozen_G0_fork has >= total gradient steps!
        g1_upd = int(g1["build_g1"]["train_receipt"]["optimizer_updates"])
        g2_upd = int(g2["build_g2"]["train_receipt"]["optimizer_updates"])
        n_comb = max(1, sum(1 for ln in comb_ds.read_text(encoding="utf-8").splitlines() if ln.strip()))
        steps_per_epoch = max(1, (n_comb + 3) // 4)
        frozen_epochs = max(epochs, min(4, (g1_upd + g2_upd + steps_per_epoch - 1) // steps_per_epoch))
        fr_remote = f"{MODELS_ROOT}/nemotron-p3b-frozen-g0-fork"
        build_fr = lfr.compile_fork_on_spark_a0a0(
            plan_path=plan_path,
            dataset_path=comb_ds,
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=fr_remote,
            tag="p3b_frozen_g0",
            epochs=frozen_epochs,
            lr=lr,
        )
        reload_fr = lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, fr_remote)
        eval_confirm = p3b.build_p3b_eval_confirm(64)
        fr_confirm = eval_solo_synth_tasks(FORK_URL, eval_confirm)
        fr_oof = lfr.eval_oof_36(FORK_URL)
        _write_json(
            out,
            {
                "plan_frozen": plan_fr,
                "frozen_epochs": frozen_epochs,
                "g1_plus_g2_optimizer_updates": g1_upd + g2_upd,
                "build_frozen": build_fr,
                "reload_frozen": reload_fr,
                "frozen_confirm": fr_confirm,
                "frozen_oof": fr_oof,
            },
        )
        _record_budget(ws_dir, "train-eval-frozen-g0", "dev", float(build_fr["worker_secs"]))
        _record_budget(ws_dir, "eval-frozen-g0", "val", float(fr_confirm["wall_secs"]) + float(fr_oof["wall_secs"]))
        print(
            f"[p3b:train-eval-frozen-g0] frozen_G0 (epochs={frozen_epochs}, upd={build_fr['train_receipt']['optimizer_updates']} vs G1+G2={g1_upd+g2_upd}) "
            f"CONFIRM={fr_confirm['passed']}/64 OOF={fr_oof['passed']}/36",
            flush=True,
        )
        return 0

    if stage == "train-eval-placebo":
        out = ws_dir / "stage_controls.json"
        if out.is_file():
            print("[p3b:train-eval-placebo] cached", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        g2 = _read_json(ws_dir / "gen2_receipt.json")
        fr = _read_json(ws_dir / "stage_frozen_g0.json")
        comb_ds = ws_dir / "frozen_g0_combined.jsonl"
        pl_ds = ws_dir / "placebo_shuffled.jsonl"
        pl_sha = lfr.make_placebo_dataset(comb_ds, pl_ds, seed=20261216)
        plan_pl = dict(fr["plan_frozen"])
        plan_pl["plan_id"] = "nemotron35-phase3b-control-placebo"
        plan_pl["dataset_sha256"] = pl_sha
        plan_pl["notes"] = "Diagnostic negative-control shuffled-label placebo (non-promotable)"
        plan_pl_path = ws_dir / "plan_placebo.json"
        _write_json(plan_pl_path, plan_pl)
        pl_remote = f"{MODELS_ROOT}/nemotron-p3b-placebo-fork"
        build_pl = lfr.compile_fork_on_spark_a0a0(
            plan_path=plan_pl_path,
            dataset_path=pl_ds,
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=pl_remote,
            tag="p3b_placebo",
            epochs=epochs,
            lr=lr,
        )
        reload_pl = lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, pl_remote)
        eval_confirm = p3b.build_p3b_eval_confirm(64)
        pl_confirm = eval_solo_synth_tasks(FORK_URL, eval_confirm)
        pl_oof = lfr.eval_oof_36(FORK_URL)

        c_g0 = lfr.paired_contrast(base["g0_confirm"]["per_task_ok"], g2["g2_confirm"]["per_task_ok"])
        c_fr = lfr.paired_contrast(fr["frozen_confirm"]["per_task_ok"], g2["g2_confirm"]["per_task_ok"])
        c_pl = lfr.paired_contrast(pl_confirm["per_task_ok"], g2["g2_confirm"]["per_task_ok"])
        _write_json(
            out,
            {
                "final_label": "G2",
                "final_clone_remote": f"{MODELS_ROOT}/nemotron-p3b-g2-clone",
                "build_frozen": fr["build_frozen"],
                "reload_frozen": fr["reload_frozen"],
                "frozen_confirm": fr["frozen_confirm"],
                "frozen_oof": fr["frozen_oof"],
                "build_placebo": build_pl,
                "reload_placebo": reload_pl,
                "placebo_confirm": pl_confirm,
                "placebo_oof": pl_oof,
                "contrasts": {
                    "final_vs_G0": c_g0,
                    "final_vs_frozen_G0": c_fr,
                    "final_vs_placebo": c_pl,
                },
            },
        )
        print(
            f"[p3b:train-eval-placebo] placebo CONFIRM={pl_confirm['passed']}/64 | "
            f"G2 vs G0={c_g0['net_gain']:+d} (p1={c_g0['mcnemar_p1']:.4g}) | "
            f"G2 vs frozen={c_fr['net_gain']:+d} (p1={c_fr['mcnemar_p1']:.4g}) | "
            f"G2 vs placebo={c_pl['net_gain']:+d} (p1={c_pl['mcnemar_p1']:.4g})",
            flush=True,
        )
        return 0

    if stage == "decision-lockbox":
        ctrl = _read_json(ws_dir / "stage_controls.json")
        g2 = _read_json(ws_dir / "gen2_receipt.json")
        c_g0 = ctrl["contrasts"]["final_vs_G0"]
        c_fr = ctrl["contrasts"]["final_vs_frozen_G0"]
        c_pl = ctrl["contrasts"]["final_vs_placebo"]
        if "g2_oof_gross_losses" not in g2:
            raise RuntimeError("E_MISSING_OOF_KEY: gen2_receipt.json missing g2_oof_gross_losses")
        oof_ok = int(g2["g2_oof_gross_losses"]) == 0
        # Fail-closed: ONLY spend the single-use blind external lockbox if G2 clears p1 < 0.05
        # against G0*, matched-budget frozen_G0_fork, AND placebo_fork with 0 OOF_36 losses!
        ready = (
            c_g0["net_gain"] > 0
            and float(c_g0["mcnemar_p1"]) < 0.05
            and c_fr["net_gain"] > 0
            and float(c_fr["mcnemar_p1"]) < 0.05
            and c_pl["net_gain"] > 0
            and float(c_pl["mcnemar_p1"]) < 0.05
            and oof_ok
        )
        decision = "PROMOTE" if ready else "HOLD"
        _write_json(
            ws_dir / "decision_lockbox.json",
            {
                "decision": decision,
                "decided_at_utc": _utc_now(),
                "g2_vs_g0_p1": c_g0["mcnemar_p1"],
                "g2_vs_frozen_p1": c_fr["mcnemar_p1"],
                "g2_vs_placebo_p1": c_pl["mcnemar_p1"],
                "oof_zero_loss": oof_ok,
            },
        )
        sys.stdout.write(decision)
        return 0

    if stage == "envlab-blind-lockbox":
        out = ws_dir / "lockbox_verdict.json"
        if out.is_file():
            print("[p3b:envlab-blind-lockbox] cached", flush=True)
            return 0
        # Fail-closed gate re-check: refuse to touch lockbox if decision_lockbox.json != PROMOTE!
        dec_path = ws_dir / "decision_lockbox.json"
        if not dec_path.is_file() or _read_json(dec_path).get("decision") != "PROMOTE":
            raise RuntimeError("E_LOCKBOX_GATE_HOLD: refusing to spend single-use blind lockbox without PROMOTE")
        # Anti-re-roll sentinel: refuse to mint a second lockbox if one was already minted for this wave!
        sentinel_path = ws_dir / "lockbox_minted.json"
        if sentinel_path.is_file():
            raise RuntimeError("E_LOCKBOX_ALREADY_MINTED: single-use lockbox already minted; refusing re-roll")

        ctrl = _read_json(ws_dir / "stage_controls.json")
        g0_dir_sha = lfr._remote_dir_manifest_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")
        final_dir_sha = lfr._remote_dir_manifest_sha(FORK_HOST, ctrl["final_clone_remote"])

        lb_root = ws_dir / "external_lockbox"
        lb_root.mkdir(parents=True, exist_ok=True)
        lockbox_id = f"nemotron35-p3b-lockbox-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        minted = elb.mint_lockbox(lb_root, lockbox_id=lockbox_id)
        _write_json(
            sentinel_path,
            {"lockbox_id": minted.lockbox_id, "minted_at_utc": _utc_now()},
        )
        pub_tasks = minted.public_tasks["tasks"]

        def _solve_all(endpoint: str) -> list[dict[str, Any]]:
            client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)

            def _one(task: Mapping[str, Any]) -> dict[str, Any]:
                tid = str(task["task_id"])
                fn_name = str(task.get("fn_name") or task.get("function_name") or "")
                spec = str(task.get("spec_text") or task.get("spec_desc") or task.get("spec") or "")
                if not fn_name or not spec or "num_params" not in task:
                    raise ValueError(f"E_LOCKBOX_SCHEMA_MISSING: missing required task fields in {tid}")
                num_params = int(task["num_params"])
                param_names = ["%a: i64", "%b: i64", "%c: i64", "%d: i64"][:num_params]
                sig = f"fn {fn_name}({', '.join(param_names)}) -> i64"
                prompt = (
                    f"TASK_ID={tid}\n"
                    f"Function signature: {sig}\n"
                    f"Target specification (64-bit wrapping two's-complement BitVec64): {spec}\n"
                    "Synthesize and return ONLY the complete valid noble-ssa/0 function implementing this specification."
                )
                r = client.complete(
                    "p3b_lockbox_solo",
                    [
                        {"role": "system", "content": p3b.SOLO_SYNTH_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=512,
                    temperature=0.0,
                    seed=20261203,
                )
                return {
                    "task_id": tid,
                    "ssa_source": bn.extract_noble_ssa_function(r.content),
                    "claimed_pass": False,
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                return list(pool.map(_one, pub_tasks))

        # Grade ALL THREE arms on the single-use blind lockbox: G0_star, frozen_G0_fork, AND G2!
        base_subs = _solve_all(PARENT_URL)
        lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, f"{MODELS_ROOT}/nemotron-p3b-frozen-g0-fork")
        frozen_subs = _solve_all(FORK_URL)
        lfr._restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, ctrl["final_clone_remote"])
        cand_subs = _solve_all(FORK_URL)
        sub_payload = elb.build_submission_payload(
            lockbox_id=minted.lockbox_id,
            attempt_id="attempt-01",
            model_label="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            candidate_arm_id="G2",
            candidate_sha256=final_dir_sha,
            root_arm_id="G0_star",
            root_sha256=g0_dir_sha,
            arms={"G0_star": base_subs, "frozen_G0_fork": frozen_subs, "G2": cand_subs},
        )
        graded = elb.grade_submissions(minted, sub_payload, out_dir=lb_root / "grade_attempt_01")
        replay_refused = False
        try:
            elb.grade_submissions(minted, sub_payload, out_dir=lb_root / "grade_attempt_02_replay")
        except elb.LockboxReplayRefusedError:
            replay_refused = True
        _write_json(
            out,
            {
                "lockbox_id": minted.lockbox_id,
                "seed_domain": minted.seed_domain,
                "n_tasks": len(pub_tasks),
                "baseline_label": "G0_star",
                "candidate_label": "G2",
                "decision": graded.decision,
                "passed": graded.passed,
                "replay_refused_verified": replay_refused,
                "aggregate_verdict": graded.aggregate_verdict,
                "receipt": graded.receipt,
            },
        )
        print(f"[p3b:envlab-blind-lockbox] decision={graded.decision} passed={graded.passed} replay_refused={replay_refused}", flush=True)
        return 0

    if stage == "lockbox-held":
        dec_path = ws_dir / "decision_lockbox.json"
        if dec_path.is_file() and _read_json(dec_path).get("decision") == "PROMOTE":
            raise RuntimeError("E_LOCKBOX_HOLD_BRANCH_MISMATCH: lockbox-held invoked on PROMOTE")
        _write_json(
            ws_dir / "lockbox_held.json",
            {
                "status": "HELD_FAIL_CLOSED_LOCKBOX_UNSPENT",
                "recorded_at_utc": _utc_now(),
            },
        )
        print("[p3b:lockbox-held] blind lockbox preserved unspent", flush=True)
        return 0

    raise SystemExit(f"Unknown stage: {stage!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atomic single-stage handlers for Phase-3b Lattice DAG")
    parser.add_argument(
        "stage",
        choices=(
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
        ),
    )
    parser.add_argument("--ws-dir", type=Path, default=DEFAULT_P3B_WS)
    parser.add_argument("--merge-scale", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-5)
    args = parser.parse_args(argv)
    return run_stage(
        args.stage,
        args.ws_dir,
        merge_scale=args.merge_scale,
        epochs=args.epochs,
        lr=args.lr,
    )


if __name__ == "__main__":
    raise SystemExit(main())
