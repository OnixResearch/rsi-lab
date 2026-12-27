#!/usr/bin/env python3
"""Atomic single-node Lattice CLI for Zero-Gradient Closed-Form Weight-Space RSI on Inkling-2-Mini.

Orchestrated strictly by Lattice (`workflows/inkling2_weight_space_rsi_v1.ncl`).
Zero gradients (`optimizer_updates = 0`), zero teacher calls (`teacher_calls = 0`),
with exact norm-matched orthogonal causal control (`WS_CTRL_ORTH`) and Noble Mantle Iroh CA Store
artifact publication + certified Lean-4 CA `rsi_paired_gate`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import iroh_ca_mesh as icm  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import noble_v3_tasks as nv3  # noqa: E402
import noble_v3_tier3_tasks as nv3_t3  # noqa: E402
import open_ended_frontier as oef  # noqa: E402
import open_ended_multidomain as oem  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402


DEFAULT_ENDPOINT = "http://127.0.0.1:18101/v1"
DEFAULT_MODEL_ID = "inkling-2-mini-thinkingless"
DEFAULT_NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")

NOBLE_SYS_PROMPT = (
    nv3.NOBLE_V3_SYSTEM_PROMPT
    + "\n- Additional buffer I/O helper: `read_u32_le(buf, off)` returns a zero-extended `u64`."
)
PY_SYS_PROMPT = (
    "You are an expert Python 3 algorithm engineer. "
    "Emit ONLY the complete Python function `solve(data, param_a, param_b)` inside a single ```python code block."
)

_RUST_FENCE_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=True) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sys_prompt_for(mod: str) -> str:
    return PY_SYS_PROMPT if mod == "python_algo_verified" else NOBLE_SYS_PROMPT


def _call_chat(
    *,
    endpoint: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    finish_reason = str(choice.get("finish_reason") or "stop")
    # Audit Fix #6: Strict raw-token truncation check (length finish OR hitting raw max_tokens cap)
    is_truncated = (finish_reason == "length") or (comp_toks >= int(max_tokens))
    return {
        "content": content,
        "finish_reason": finish_reason,
        "completion_tokens": comp_toks,
        "is_truncated": is_truncated,
        "elapsed_secs": round(dt, 3),
    }


def _eval_task(task: Mapping[str, Any], content: str, *, noble_bin: str) -> tuple[bool, str, str]:
    mod = str(task.get("modality", "noble_v3"))
    if mod == "python_algo_verified":
        m = _PY_FENCE_RE.search(content)
        code = m.group(1).strip() if m else ""
        if not code:
            return False, "E_EMPTY_CODE", ""
        cases = list(task.get("hidden_cases") or [])
        c0 = cases[0] if cases else {}
        pa = int(task["param_a"]) if "param_a" in task else int(c0.get("param_a", 0))
        pb = int(task["param_b"]) if "param_b" in task else int(c0.get("param_b", 0))
        res = oem.run_python_algo_in_sandbox(source=code, cases=cases, param_a=pa, param_b=pb)
        ok = bool(res.get("ok", False))
        err = "OK" if ok else f"{res.get('error_code')}:{str(res.get('first_failure') or '')[:120]}"
        return ok, err, code
    code = nv3.extract_noble_rust_solution(content)
    if not code or ("pub fn " not in code and "fn " not in code):
        return False, "E_EMPTY_CODE", ""
    # Enforce ALL Noble v3 contracts (`@ct`, `@pre`, `@post`, `max_nssa_stmts`, `max_nssa_branches`, `expected_bufs`)
    spec = nv3.NobleV3Spec(
        fn_name=str(task["fn_name"]),
        require_ct=bool(task.get("require_ct", False)),
        require_pre_count=int(task.get("require_pre_count", 1)),
        require_post_count=int(task.get("require_post_count", 0)),
        max_nssa_stmts=task.get("max_nssa_stmts"),
        max_nssa_branches=task.get("max_nssa_branches"),
        cases_json=tuple(task.get("hidden_cases") or ()),
    )
    vres = nv3.verify_noble_solution(f"```rust\n{code}\n```", noble_spec=spec, binary=Path(noble_bin))
    ok = bool(vres.ok)
    err = "OK" if ok else f"{vres.err_code}:{vres.first_failure_feedback[:240]}"
    return ok, err, code


def _exact_sign_test_p1(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / float(2**n)
    return round(min(1.0, p), 6)


def _collect_prior_prompt_sha256s(exclude_ws: Path) -> set[str]:
    """Scan all prior evidence JSONL manifests on normalized spec body (Task ID stripped) to guarantee 0% overlap."""
    out: set[str] = set()
    ev_root = Path("data/evidence").resolve()
    ex_res = exclude_ws.resolve()
    if not ev_root.is_dir():
        return out
    for p in ev_root.rglob("*.jsonl"):
        p_res = p.resolve()
        if ex_res == p_res or ex_res in p_res.parents:
            continue
        try:
            for line in p_res.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if "prompt" in row:
                    norm_body = nv3_t3.normalize_spec_body(str(row["prompt"]))
                    out.add(hashlib.sha256(norm_body.encode("utf-8")).hexdigest())
        except Exception:  # noqa: BLE001
            continue
    return out


def cmd_prep_split(args: argparse.Namespace) -> int:
    """Build strictly zero-overlap DEV + EVAL splits (`tier3` Noble v3 hard systems kernels or `v1_mixed`)."""
    ws = Path(args.ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    if (ws / "dev_tasks.jsonl").is_file() and (ws / "eval_tasks.jsonl").is_file() and (ws / "split_summary.json").is_file():
        print((ws / "split_summary.json").read_text(encoding="utf-8"))
        return 0

    suite = str(getattr(args, "suite", "tier3"))
    if suite == "tier3":
        excl = _collect_prior_prompt_sha256s(ws)
        dev_rows, eval_rows = nv3_t3.build_tier3_split(
            base_seed=int(args.seed),
            dev_per_family=int(args.dev_per_family),
            eval_per_family=int(args.eval_per_family),
            excluded_prompt_sha256s=excl,
        )
        # Positive-control (>=80%) & constant-stub kill-control (<=25%) gates BEFORE writing split!
        all_rows = dev_rows + eval_rows
        pos_ok = 0
        kill_ok = 0
        for row in all_rows:
            ok_ref, err_ref, _ = _eval_task(row, f"```rust\n{row['ref_code']}\n```", noble_bin=args.noble_bin)
            if not ok_ref:
                raise RuntimeError(f"VOID_HARNESS_DEFECT: positive control failed on {row['task_id']}: {err_ref}")
            pos_ok += 1
            sig_lines = [ln for ln in str(row["ref_code"]).splitlines() if ln.startswith("/// ") or ln.startswith("pub fn ")]
            stub = "\n".join(sig_lines) + "\n    return 0i64;\n}"
            ok_kill, _err_kill, _ = _eval_task(row, f"```rust\n{stub}\n```", noble_bin=args.noble_bin)
            if ok_kill:
                kill_ok += 1
        kill_rate = kill_ok / max(1, len(all_rows))
        if kill_rate > 0.25:
            raise RuntimeError(f"VOID_RULE_SOLVABLE: constant-stub kill control passed {kill_ok}/{len(all_rows)} ({kill_rate:.3f})")
        # Strip `ref_code` before saving tasks so no reference ever sits in DEV/EVAL prompts!
        dev_clean = [{k: v for k, v in r.items() if k != "ref_code"} for r in dev_rows]
        eval_clean = [{k: v for k, v in r.items() if k != "ref_code"} for r in eval_rows]
        _write_jsonl(ws / "dev_tasks.jsonl", dev_clean)
        _write_jsonl(ws / "eval_tasks.jsonl", eval_clean)
        summary = {
            "schema": "rsi_lab.inkling_ws_split.v2",
            "suite": "noble_v3_tier3",
            "base_seed": int(args.seed),
            "families": list(nv3_t3.NOBLE_T3_FAMILIES),
            "dev_total": len(dev_clean),
            "eval_total": len(eval_clean),
            "prior_excluded_specs_checked": len(excl),
            "positive_control_passed": pos_ok,
            "positive_control_total": len(all_rows),
            "kill_control_passed": kill_ok,
            "kill_control_rate": round(kill_rate, 4),
            "created_at_utc": _utc_now(),
        }
        _write_json(ws / "split_summary.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    # Legacy v1_mixed path retained for backward reproducibility
    corpus = t4.build_routed_skill_v4_corpus(
        base_seed=2029122701,
        prior_manifests=(),
        tier1_families=nv3.NOBLE_T1_FAMILIES,
        tier2_families=nv3.NOBLE_T2_FAMILIES,
        g1_per_family=1,
        g2_per_family=3,
        cg1_per_family=1,
        cg2_per_family=1,
        guard_per_family=1,
        eval_t2_per_family=3,
    )
    dev_rows = []
    eval_rows = []
    for split_out, src_tasks in ((dev_rows, corpus.dev_search_g2_40), (eval_rows, corpus.eval_tier2_48)):
        for t in src_tasks:
            split_out.append(
                {
                    "task_id": t.task_id,
                    "family_id": t.family,
                    "modality": "noble_v3",
                    "fn_name": t.fn_name,
                    "require_ct": bool(t.noble_spec.require_ct),
                    "require_pre_count": int(t.noble_spec.require_pre_count),
                    "prompt": t.format_prompt(),
                    "spec": t.format_prompt(),
                    "public_cases": list(t.noble_spec.cases_json[:2]),
                    "hidden_cases": list(t.noble_spec.cases_json),
                }
            )

    pool = icm.CaFrontierGossipPool()
    py_fams = pool.consume_unseen_families(
        epoch_id="inkling_ws_v1",
        excluded_spec_sha256s=set(),
        max_noble=0,
        max_python=4,
        mark_consumed=True,
    )
    for pf in py_fams:
        fvars = list(pf.get("family_variants") or [])
        if len(fvars) >= 6:
            dev_rows.extend(fvars[:3])
            eval_rows.extend(fvars[3:6])

    _write_jsonl(ws / "dev_tasks.jsonl", dev_rows)
    _write_jsonl(ws / "eval_tasks.jsonl", eval_rows)
    summary = {
        "schema": "rsi_lab.inkling_ws_split.v1",
        "dev_total": len(dev_rows),
        "dev_noble": sum(1 for r in dev_rows if r.get("modality") != "python_algo_verified"),
        "dev_python": sum(1 for r in dev_rows if r.get("modality") == "python_algo_verified"),
        "eval_total": len(eval_rows),
        "eval_noble": sum(1 for r in eval_rows if r.get("modality") != "python_algo_verified"),
        "eval_python": sum(1 for r in eval_rows if r.get("modality") == "python_algo_verified"),
        "colab_ca_families_consumed": len(py_fams),
        "created_at_utc": _utc_now(),
    }
    _write_json(ws / "split_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _is_valid_contrastive_pair(
    *,
    g0_truncated: bool,
    gr_truncated: bool,
    code0: str,
    coder: str,
) -> tuple[bool, str]:
    """Audit Fix #1: Reject empty/truncated/identical Turn-0 pairs (no synthetic empty fences!)."""
    c0 = code0.strip()
    cr = coder.strip()
    if g0_truncated:
        return False, "dropped_turn0_truncated"
    if gr_truncated:
        return False, "dropped_repair_truncated"
    if len(c0) < 24:
        return False, "dropped_turn0_empty_code"
    if len(cr) < 24:
        return False, "dropped_repair_empty_code"
    if c0 == cr:
        return False, "dropped_identical_code"
    return True, "ok"


def cmd_dev_search(args: argparse.Namespace) -> int:
    """Run G0 Turn-0 + up to 4 verifier-guided self-repair turns on `dev_tasks.jsonl` (`teacher_calls = 0`),
    emitting strict non-empty `dev_pairs.jsonl` `(prompt, verified_fix, turn0_rejected)` and balanced
    `dev_nullspace.jsonl` (solved DEV + `anchor_gen1_tier1` WITH verified completions; `anchor_gen2_tier2`
    is strictly HELD OUT from `X_zero`!)."""
    ws = Path(args.ws).resolve()
    dev_rows = _read_jsonl(ws / "dev_tasks.jsonl")
    t0 = time.perf_counter()

    def _solve_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, task = item
        mod = str(task.get("modality", "noble_v3"))
        sys_p = _sys_prompt_for(mod)
        usr_p = str(task["prompt"])
        fence = "python" if mod == "python_algo_verified" else "rust"
        g0 = _call_chat(
            endpoint=args.endpoint,
            model_id=args.model_id,
            system_prompt=sys_p,
            user_prompt=usr_p,
            effort=args.effort,
            max_tokens=args.max_tokens,
            temperature=0.0,
            seed=202912270 + idx * 17,
        )
        ok0, err0, code0 = _eval_task(task, g0["content"], noble_bin=args.noble_bin)
        if ok0:
            return {
                "idx": idx,
                "task_id": task["task_id"],
                "family_id": str(task.get("family_id") or ""),
                "modality": mod,
                "t0_ok": True,
                "t0_trunc": bool(g0["is_truncated"]),
                "rep_ok": True,
                "pair_drop_reason": None,
                "null_row": {
                    "task_id": task["task_id"],
                    "modality": mod,
                    "system_prompt": sys_p,
                    "prompt": usr_p,
                    "completion": g0["content"],
                },
                "pair_row": None,
                "err0": "OK",
            }
        # Multi-turn verifier-guided self-repair (0 teacher calls!)
        last_code = code0
        last_err = err0
        temps = (0.25, 0.65, 0.9, 1.0)
        for turn in range(1, int(args.repair_turns) + 1):
            if turn in (3, 4):
                rep_usr = (
                    f"{usr_p}\n\nPrevious attempt failed verification ({last_err}). "
                    f"Discard that draft and derive a clean, bug-free solution from scratch. "
                    f"Emit ONLY one complete ```{fence} function."
                )
            else:
                rep_usr = (
                    f"{usr_p}\n\nPrevious code:\n```{fence}\n{last_code}\n```\n\n"
                    f"Verifier failure (turn {turn}): {last_err}\n"
                    f"Fix the exact error and emit ONLY the complete ```{fence} function."
                )
            gr = _call_chat(
                endpoint=args.endpoint,
                model_id=args.model_id,
                system_prompt=sys_p,
                user_prompt=rep_usr,
                effort=args.effort,
                max_tokens=args.max_tokens,
                temperature=temps[min(turn - 1, len(temps) - 1)],
                seed=202912270 + idx * 17 + turn * 97,
            )
            okr, errr, coder = _eval_task(task, gr["content"], noble_bin=args.noble_bin)
            if okr:
                valid_pair, drop_reason = _is_valid_contrastive_pair(
                    g0_truncated=bool(g0["is_truncated"]),
                    gr_truncated=bool(gr["is_truncated"]),
                    code0=code0,
                    coder=coder,
                )
                return {
                    "idx": idx,
                    "task_id": task["task_id"],
                    "family_id": str(task.get("family_id") or ""),
                    "modality": mod,
                    "t0_ok": False,
                    "t0_trunc": bool(g0["is_truncated"]),
                    "rep_ok": True,
                    "pair_drop_reason": None if valid_pair else drop_reason,
                    "null_row": None,
                    "pair_row": (
                        {
                            "task_id": task["task_id"],
                            "family_id": str(task.get("family_id") or ""),
                            "modality": mod,
                            "system_prompt": sys_p,
                            "prompt": usr_p,
                            "verified_fix": f"```{fence}\n{coder}\n```",
                            "turn0_rejected": f"```{fence}\n{code0}\n```",
                            "err0": err0,
                            "repair_turn": turn,
                        }
                        if valid_pair
                        else None
                    ),
                    "err0": err0,
                }
            last_code = coder or last_code
            last_err = errr
        return {
            "idx": idx,
            "task_id": task["task_id"],
            "family_id": str(task.get("family_id") or ""),
            "modality": mod,
            "t0_ok": False,
            "t0_trunc": bool(g0["is_truncated"]),
            "rep_ok": False,
            "pair_drop_reason": None,
            "null_row": None,
            "pair_row": None,
            "err0": err0,
        }

    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        results = sorted(pool.map(_solve_one, list(enumerate(dev_rows))), key=lambda r: r["idx"])

    pairs = [r["pair_row"] for r in results if r["pair_row"] is not None]
    nulls = [r["null_row"] for r in results if r["null_row"] is not None]
    dropped_pairs = [
        {"task_id": r["task_id"], "reason": r["pair_drop_reason"]}
        for r in results
        if r["pair_drop_reason"] is not None
    ]

    # Audit Fix #5: Harvest verified G0 completions for `anchor_gen1_tier1` (balanced nullspace tokens!),
    # while keeping `anchor_gen2_tier2` 100% HELD OUT from `X_zero` for true out-of-sample retention testing!
    anc_dir = Path("data/evidence/open_ended_rsi_v58/anchors")
    anc1_rows = _read_jsonl(anc_dir / "anchor_gen1_tier1.jsonl")

    def _harvest_anc1(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, ar = item
        g_a = _call_chat(
            endpoint=args.endpoint,
            model_id=args.model_id,
            system_prompt=NOBLE_SYS_PROMPT,
            user_prompt=str(ar["prompt"]),
            effort=args.effort,
            max_tokens=args.max_tokens,
            temperature=0.0,
            seed=202912900 + idx * 17,
        )
        ok_a, _err_a, code_a = _eval_task(ar, g_a["content"], noble_bin=args.noble_bin)
        return {
            "task_id": ar["task_id"],
            "modality": "noble_v3",
            "system_prompt": NOBLE_SYS_PROMPT,
            "prompt": str(ar["prompt"]),
            "completion": f"```rust\n{code_a}\n```" if (ok_a and code_a) else "",
            "verified": bool(ok_a),
        }

    anc1_verified = 0
    if anc1_rows:
        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            for arow in pool.map(_harvest_anc1, list(enumerate(anc1_rows))):
                if arow.pop("verified", False):
                    anc1_verified += 1
                nulls.append(arow)

    _write_jsonl(ws / "dev_pairs.jsonl", pairs)
    _write_jsonl(ws / "dev_nullspace.jsonl", nulls)
    t0_hits = sum(1 for r in results if r["t0_ok"])
    t0_truncs = sum(1 for r in results if r["t0_trunc"])
    rep_hits = sum(1 for r in results if r["rep_ok"])
    t0_rate = round(t0_hits / max(1, len(results)), 4)
    t0_trunc_rate = round(t0_truncs / max(1, len(results)), 4)
    # Aligned strictly with AGENTS.md §6.3 (15%–70% solved, <= 5% trunc, >= min_pairs clean repairs)
    goldilocks_ok = (0.15 <= t0_rate <= 0.70) and (t0_trunc_rate <= 0.05) and (len(pairs) >= int(args.min_pairs))
    summary = {
        "schema": "rsi_lab.inkling_ws_dev_search.v2",
        "dev_total": len(results),
        "turn0_hits": t0_hits,
        "turn0_rate": t0_rate,
        "turn0_truncs": t0_truncs,
        "turn0_trunc_rate": t0_trunc_rate,
        "repair_hits": rep_hits,
        "recovered_pairs": len(pairs),
        "dropped_pairs": dropped_pairs,
        "nullspace_rows": len(nulls),
        "nullspace_in_sample_anchor": "anchor_gen1_tier1",
        "nullspace_anchor1_verified_completions": anc1_verified,
        "held_out_retention_suite": "anchor_gen2_tier2",
        "goldilocks_ok": goldilocks_ok,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
        "per_task": [
            {
                "task_id": r["task_id"],
                "family_id": r["family_id"],
                "modality": r["modality"],
                "t0_ok": r["t0_ok"],
                "t0_trunc": r["t0_trunc"],
                "rep_ok": r["rep_ok"],
                "err0": r["err0"],
            }
            for r in results
        ],
    }
    _write_json(ws / "dev_search_summary.json", summary)
    if bool(args.emit_gate_token):
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2, sort_keys=True), file=sys.stderr)
        print("GOLDILOCKS_PASS" if goldilocks_ok else "STOP_DEV_GOLDILOCKS")
        return 0
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2, sort_keys=True))
    if bool(args.enforce_goldilocks) and not goldilocks_ok:
        print(
            f"STOP_DEV_GOLDILOCKS: turn0_rate={t0_rate} (want 0.15..0.70), "
            f"turn0_trunc_rate={t0_trunc_rate} (want <=0.05), pairs={len(pairs)} (want >={args.min_pairs})",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_publish_ca(args: argparse.Namespace) -> int:
    """Publish harvested zero-gradient treatment & orthogonal control LoRA dirs into Noble Mantle Iroh CA Store."""
    ws = Path(args.ws).resolve()
    hrcpt = json.loads((ws / "harvest_out" / "harvest_receipt.json").read_text(encoding="utf-8"))
    published: list[dict[str, Any]] = []
    for sc in hrcpt["scales"]:
        tag = str(sc["tag"])
        t_dir = ws / "harvest_out" / tag / "treatment"
        c_dir = ws / "harvest_out" / tag / "control"
        pt = icm.publish_lora_adapter_dir_to_ca(t_dir, adapter_name=tag)
        pc = icm.publish_lora_adapter_dir_to_ca(c_dir, adapter_name=f"{tag}_ctrl")
        published.append(
            {
                "tag": tag,
                "scale": sc["scale"],
                "treatment_manifest_blake3": pt["package_manifest_blake3"],
                "treatment_weights_blake3": pt["weights_blake3"],
                "control_manifest_blake3": pc["package_manifest_blake3"],
                "control_weights_blake3": pc["weights_blake3"],
            }
        )
    out = {"schema": "rsi_lab.inkling_ws_ca_publish.v1", "published": published}
    _write_json(ws / "ca_adapters_manifest.json", out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_dev_preflight_and_eval(args: argparse.Namespace) -> int:
    """1. Select best closed-form scale strictly on DEV (`ZERO` EVAL peeking).
    2. If `wins > losses` on DEV, run bit-exact `temp=0.0` paired evaluation on held-out EVAL
       (`G0_raw` vs `WS_G1` vs norm-matched orthogonal `WS_CTRL_ORTH`) + rolling anchors + Lean-4 CA gate."""
    ws = Path(args.ws).resolve()
    dev_rows = _read_jsonl(ws / "dev_tasks.jsonl")
    dev_search = json.loads((ws / "dev_search_summary.json").read_text(encoding="utf-8"))
    eval_rows = _read_jsonl(ws / "eval_tasks.jsonl")
    hrcpt = json.loads((ws / "harvest_out" / "harvest_receipt.json").read_text(encoding="utf-8"))

    # Screen strictly on DEV (all tasks!) against fresh Node-4 `dev:G0_raw` (with incremental checkpointing)
    arm_cache_path = ws / "ws_arm_cache.json"
    arm_cache: dict[str, dict[str, Any]] = (
        json.loads(arm_cache_path.read_text(encoding="utf-8")) if arm_cache_path.is_file() else {}
    )

    def _run_arm(
        arm_cache_key: str,
        model_id: str,
        rows: Sequence[Mapping[str, Any]],
        seed_base: int,
    ) -> tuple[list[bool], int, float]:
        if arm_cache_key in arm_cache and len(arm_cache[arm_cache_key].get("oks", [])) == len(rows):
            rec = arm_cache[arm_cache_key]
            print(f"[ws-eval] CACHE HIT {arm_cache_key}: {sum(rec['oks'])}/{len(rows)}", file=sys.stderr, flush=True)
            return [bool(x) for x in rec["oks"]], int(rec["truncs"]), float(rec["secs"])
        t_arm = time.perf_counter()

        def _one(item: tuple[int, Mapping[str, Any]]) -> tuple[int, bool, bool]:
            idx, task = item
            mod = str(task.get("modality", "noble_v3"))
            gen = _call_chat(
                endpoint=args.endpoint,
                model_id=model_id,
                system_prompt=_sys_prompt_for(mod),
                user_prompt=str(task["prompt"]),
                effort=args.effort,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=seed_base + idx * 17,
            )
            ok, _err, _code = _eval_task(task, gen["content"], noble_bin=args.noble_bin)
            return idx, ok, bool(gen["is_truncated"])

        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            res = sorted(pool.map(_one, list(enumerate(rows))), key=lambda x: x[0])
        oks = [x[1] for x in res]
        truncs = sum(1 for x in res if x[2])
        secs = round(time.perf_counter() - t_arm, 2)
        arm_cache[arm_cache_key] = {"oks": oks, "truncs": truncs, "secs": secs}
        _write_json(arm_cache_path, arm_cache)
        print(
            f"[ws-eval] DONE {arm_cache_key} ({model_id}): {sum(oks)}/{len(oks)} trunc={truncs} ({secs}s)",
            file=sys.stderr,
            flush=True,
        )
        return oks, truncs, secs

    # Audit Fix #3: ALWAYS run `dev:G0_raw` fresh on THIS exact Node-4 LoRA server so DEV screening
    # is 100% unconfounded (zero Node-1 DSpark vs Node-4 LoRA server mismatch!).
    base_dev_oks, base_dev_truncs, base_dev_secs = _run_arm("dev:G0_raw", args.model_id, dev_rows, 202912270)
    dev_screen: list[dict[str, Any]] = []
    for sc in hrcpt["scales"]:
        tag = str(sc["tag"])
        oks, truncs, secs = _run_arm(f"dev:{tag}", tag, dev_rows, 202912270)
        wins = sum(1 for c, b in zip(oks, base_dev_oks) if c and not b)
        losses = sum(1 for c, b in zip(oks, base_dev_oks) if (not c) and b)
        dev_screen.append(
            {
                "tag": tag,
                "scale": sc["scale"],
                "passed": sum(1 for x in oks if x),
                "base_passed": sum(1 for x in base_dev_oks if x),
                "total": len(oks),
                "wins": wins,
                "losses": losses,
                "net": wins - losses,
                "truncations": truncs,
                "elapsed_secs": secs,
            }
        )
    dev_gpu_secs = round(
        float(dev_search.get("elapsed_secs", 0.0))
        + float(hrcpt.get("elapsed_secs", 0.0))
        + base_dev_secs
        + sum(float(r["elapsed_secs"]) for r in dev_screen),
        2,
    )
    # Gate DEV scale selection on DEV truncation <= 5% (`AGENTS.md §6.2b`), then best zero-loss winner, else best net > 0
    trunc_ok_scales = [r for r in dev_screen if (r["truncations"] / max(1, r["total"])) <= 0.05]
    zero_loss = [r for r in trunc_ok_scales if r["wins"] > 0 and r["losses"] == 0]
    if zero_loss:
        chosen = max(zero_loss, key=lambda r: (r["net"], -float(r["scale"])))
    else:
        pos = [r for r in trunc_ok_scales if r["net"] > 0]
        chosen = max(pos, key=lambda r: (r["net"], -r["losses"])) if pos else None

    if chosen is None and not bool(args.force_eval_best):
        out = {
            "schema": "rsi_lab.inkling_ws_eval_verdict.v2",
            "verdict": "STOP_DEV",
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "dev_g0_passed": sum(1 for x in base_dev_oks if x),
            "dev_g0_truncations": base_dev_truncs,
            "dev_g0_secs": base_dev_secs,
            "dev_screen": dev_screen,
            "dev_gpu_secs": dev_gpu_secs,
            "val_gpu_secs": 0.0,
        }
        _write_json(ws / "ws_eval_receipt.json", out)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if chosen is None:
        chosen = max(dev_screen, key=lambda r: (r["net"], -r["losses"]))

    treat_tag = str(chosen["tag"])
    ctrl_tag = f"{treat_tag}_ctrl"

    # Held-out EVAL (`G0_raw`, `WS_G1`, `WS_CTRL_ORTH`)
    g0_eval, g0_tr, g0_s = _run_arm("eval:G0_raw", args.model_id, eval_rows, 202912800)
    ws_eval, ws_tr, ws_s = _run_arm(f"eval:{treat_tag}", treat_tag, eval_rows, 202912800)
    ct_eval, ct_tr, ct_s = _run_arm(f"eval:{ctrl_tag}", ctrl_tag, eval_rows, 202912800)

    def _wl(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
        w = sum(1 for x, y in zip(a, b) if x and not y)
        l = sum(1 for x, y in zip(a, b) if (not x) and y)
        p1 = _exact_sign_test_p1(w, l)
        return {"wins": w, "losses": l, "net": w - l, "p_one_sided": p1}

    vs_g0 = _wl(ws_eval, g0_eval)
    vs_ctrl = _wl(ws_eval, ct_eval)
    ctrl_vs_g0 = _wl(ct_eval, g0_eval)

    # Certified Lean-4 CA `rsi_paired_gate`
    ca_gates: dict[str, Any] = {}
    if nca.discover_rsi_noble_ca_bin():
        for cname, a_seq, b_seq in (
            ("ws_vs_g0", ws_eval, g0_eval),
            ("ws_vs_ctrl_orth", ws_eval, ct_eval),
            ("ctrl_orth_vs_g0", ct_eval, g0_eval),
        ):
            pcodes = [((1 if b else 0) | ((1 if a else 0) << 1)) for a, b in zip(a_seq, b_seq)]
            try:
                ca_gates[cname] = nca.paired_gate_ca(pcodes, ceiling_pct=100)
            except Exception as exc:  # noqa: BLE001
                ca_gates[cname] = {"error": str(exc)[:200]}

    # Retention checks:
    #  1) `anchor_gen1_tier1` = in-sample nullspace anchor (in X_zero with verified completions)
    #  2) `anchor_gen2_tier2` = strictly HELD-OUT unseen retention suite (0% in X_zero!)
    anc_dir = Path("data/evidence/open_ended_rsi_v58/anchors")
    anchor_results: list[dict[str, Any]] = []
    anc_secs = 0.0
    for fn, role in (
        ("anchor_gen1_tier1.jsonl", "in_sample_nullspace"),
        ("anchor_gen2_tier2.jsonl", "held_out_unseen_retention"),
    ):
        arows = _read_jsonl(anc_dir / fn)
        a_g0, a_g0_tr, s1 = _run_arm(f"anc:{fn}:G0_raw", args.model_id, arows, 202912900)
        a_ws, a_ws_tr, s2 = _run_arm(f"anc:{fn}:{treat_tag}", treat_tag, arows, 202912900)
        anc_secs += s1 + s2
        awl = _wl(a_ws, a_g0)
        anchor_results.append(
            {
                "suite_id": Path(fn).stem,
                "retention_role": role,
                "g0_passed": sum(1 for x in a_g0 if x),
                "ws_passed": sum(1 for x in a_ws if x),
                "g0_truncs": a_g0_tr,
                "ws_truncs": a_ws_tr,
                "total": len(arows),
                "wins": awl["wins"],
                "losses": awl["losses"],
            }
        )

    eval_trunc_rate = max(g0_tr, ws_tr, ct_tr) / max(1, len(eval_rows))
    anc_trunc_rate = max(
        [max(a["g0_truncs"], a["ws_truncs"]) / max(1, a["total"]) for a in anchor_results] or [0.0]
    )
    max_trunc_rate = round(max(eval_trunc_rate, anc_trunc_rate), 4)
    anc_losses = sum(a["losses"] for a in anchor_results)
    # Stage-0 Blocker #4 Fix: Require exact paired statistical significance (`p_one_sided <= 0.05`)
    # on BOTH `WS_G1 vs G0_raw` AND `WS_G1 vs WS_CTRL_ORTH`, PLUS error-free Lean-4 CA gate admission!
    ca_g0_ok = bool(ca_gates.get("ws_vs_g0", {}).get("admit")) and ("error" not in ca_gates.get("ws_vs_g0", {}))
    ca_ctrl_ok = bool(ca_gates.get("ws_vs_ctrl_orth", {}).get("admit")) and (
        "error" not in ca_gates.get("ws_vs_ctrl_orth", {})
    )
    promote = (
        max_trunc_rate <= 0.05
        and anc_losses == 0
        and vs_g0["net"] > 0
        and vs_g0["losses"] <= 1
        and vs_g0["p_one_sided"] <= 0.05
        and vs_ctrl["net"] > 0
        and vs_ctrl["p_one_sided"] <= 0.05
        and ca_g0_ok
        and ca_ctrl_ok
    )
    directional_signal = (
        (not promote)
        and max_trunc_rate <= 0.05
        and anc_losses == 0
        and vs_g0["net"] > 0
        and vs_ctrl["net"] > 0
    )
    verdict = "WS_G1_PROMOTE" if promote else ("SIGNAL_UNDERPOWERED" if directional_signal else "HOLD")
    out = {
        "schema": "rsi_lab.inkling_ws_eval_verdict.v2",
        "verdict": verdict,
        "ca_gates_verified": bool(ca_g0_ok and ca_ctrl_ok),
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "selected_adapter": treat_tag,
        "selected_scale": chosen["scale"],
        "control_adapter": ctrl_tag,
        "pairs_used": int(hrcpt.get("pairs_used", 0)),
        "min_r_eff": float(hrcpt.get("min_r_eff", 0.0)),
        "dev_g0_passed": sum(1 for x in base_dev_oks if x),
        "dev_g0_truncations": base_dev_truncs,
        "dev_g0_secs": base_dev_secs,
        "dev_screen": dev_screen,
        "dev_gpu_secs": dev_gpu_secs,
        "eval_total": len(eval_rows),
        "arm_pass_counts": {
            "G0_raw": sum(1 for x in g0_eval if x),
            "WS_G1": sum(1 for x in ws_eval if x),
            "WS_CTRL_ORTH": sum(1 for x in ct_eval if x),
        },
        "arm_truncations": {
            "G0_raw": g0_tr,
            "WS_G1": ws_tr,
            "WS_CTRL_ORTH": ct_tr,
        },
        "contrasts": {
            "ws_vs_g0": vs_g0,
            "ws_vs_ctrl_orth": vs_ctrl,
            "ctrl_orth_vs_g0": ctrl_vs_g0,
        },
        "ca_paired_gate_receipts": ca_gates,
        "anchor_results": anchor_results,
        "max_trunc_rate": max_trunc_rate,
        "val_gpu_secs": round(g0_s + ws_s + ct_s + anc_secs, 2),
    }
    rcpt_path = ws / "ws_eval_receipt.json"
    _write_json(rcpt_path, out)
    if nca.discover_rsi_noble_ca_bin():
        ca_put = nca.put_file(rcpt_path)
        out["ca_receipt_blake3"] = ca_put["full_blob_blake3"]
        _write_json(rcpt_path, out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Zero-Gradient Weight-Space RSI Stage CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("prep-split")
    p0.add_argument("--ws", required=True)
    p0.add_argument("--suite", choices=("tier3", "v1_mixed"), default="tier3")
    p0.add_argument("--seed", type=int, default=2026122702)
    p0.add_argument("--dev-per-family", type=int, default=4)
    p0.add_argument("--eval-per-family", type=int, default=4)
    p0.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)

    p1 = sub.add_parser("dev-search")
    p1.add_argument("--ws", required=True)
    p1.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p1.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p1.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    p1.add_argument("--effort", default="minimal")
    p1.add_argument("--max-tokens", type=int, default=4096)
    p1.add_argument("--repair-turns", type=int, default=4)
    p1.add_argument("--workers", type=int, default=4)
    p1.add_argument("--min-pairs", type=int, default=4)
    p1.add_argument("--enforce-goldilocks", action="store_true")
    p1.add_argument("--emit-gate-token", action="store_true")

    p2 = sub.add_parser("publish-ca")
    p2.add_argument("--ws", required=True)

    p3 = sub.add_parser("dev-preflight-and-eval")
    p3.add_argument("--ws", required=True)
    p3.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p3.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p3.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    p3.add_argument("--effort", default="minimal")
    p3.add_argument("--max-tokens", type=int, default=4096)
    p3.add_argument("--workers", type=int, default=4)
    p3.add_argument("--force-eval-best", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prep-split":
        return cmd_prep_split(args)
    if args.cmd == "dev-search":
        return cmd_dev_search(args)
    if args.cmd == "publish-ca":
        return cmd_publish_ca(args)
    if args.cmd == "dev-preflight-and-eval":
        return cmd_dev_preflight_and_eval(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
