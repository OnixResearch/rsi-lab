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
import open_ended_frontier as oef  # noqa: E402
import open_ended_multidomain as oem  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402


DEFAULT_ENDPOINT = "http://127.0.0.1:18101/v1"
DEFAULT_MODEL_ID = "inkling-2-mini-thinkingless"
DEFAULT_NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")

NOBLE_SYS_PROMPT = (
    "You are an expert Noble v3 systems-kernel engineer. "
    "Emit ONLY the complete Noble Rust-subset function inside a single ```rust code block. "
    "Use ONLY bounded `for i in 0u64..n` loops (NEVER `while`/`loop`), NEVER `.len()`, NEVER `.checked_*`."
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
    return {
        "content": content,
        "finish_reason": str(choice.get("finish_reason") or "stop"),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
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
    m = _RUST_FENCE_RE.search(content)
    code = m.group(1).strip() if m else ""
    if not code:
        return False, "E_EMPTY_CODE", ""
    res, rerr = oef._run_noble_eval_json(
        noble_bin=noble_bin,
        source=code,
        fn_name=str(task["fn_name"]),
        require_ct=bool(task.get("require_ct", False)),
        require_pre_count=int(task.get("require_pre_count", 1)),
        cases=list(task.get("hidden_cases") or []),
    )
    if res is None:
        return False, rerr, code
    ok = bool(res.get("ok", False))
    err = "OK" if ok else f"{res.get('error_code')}:{str(res.get('first_failure') or res.get('error_message') or '')[:120]}"
    return ok, err, code


def _exact_sign_test_p1(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / float(2**n)
    return round(min(1.0, p), 6)


def cmd_prep_split(args: argparse.Namespace) -> int:
    """Build strictly zero-overlap DEV (24 tasks) + EVAL (24 tasks) from fresh-seed Noble v3 Tier-2
    and unconsumed Colab Pro Python families in the live Noble Mantle Iroh CA Frontier Pool."""
    ws = Path(args.ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    if (ws / "dev_tasks.jsonl").is_file() and (ws / "eval_tasks.jsonl").is_file() and (ws / "split_summary.json").is_file():
        print((ws / "split_summary.json").read_text(encoding="utf-8"))
        return 0

    # 1. Fresh-seed Noble v3 Tier-2 (12 DEV + 12 EVAL, completely disjoint from v58/v59/anchors)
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
    dev_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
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

    # 2. Pull 4 unconsumed Colab Pro parameterized Python families from Iroh CA Frontier Pool (12 DEV + 12 EVAL)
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


def cmd_dev_search(args: argparse.Namespace) -> int:
    """Run G0 Turn-0 + up to 4 verifier-guided self-repair turns on `dev_tasks.jsonl` (`teacher_calls = 0`),
    emitting `dev_pairs.jsonl` `(prompt, verified_fix, turn0_rejected)` and `dev_nullspace.jsonl`."""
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
                "modality": mod,
                "t0_ok": True,
                "rep_ok": True,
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
                return {
                    "idx": idx,
                    "task_id": task["task_id"],
                    "modality": mod,
                    "t0_ok": False,
                    "rep_ok": True,
                    "null_row": None,
                    "pair_row": {
                        "task_id": task["task_id"],
                        "modality": mod,
                        "system_prompt": sys_p,
                        "prompt": usr_p,
                        "verified_fix": gr["content"],
                        "turn0_rejected": g0["content"] or f"```{fence}\n{code0}\n```",
                        "err0": err0,
                        "repair_turn": turn,
                    },
                    "err0": err0,
                }
            last_code = coder or last_code
            last_err = errr
        return {
            "idx": idx,
            "task_id": task["task_id"],
            "modality": mod,
            "t0_ok": False,
            "rep_ok": False,
            "null_row": None,
            "pair_row": None,
            "err0": err0,
        }

    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        results = sorted(pool.map(_solve_one, list(enumerate(dev_rows))), key=lambda r: r["idx"])

    pairs = [r["pair_row"] for r in results if r["pair_row"] is not None]
    nulls = [r["null_row"] for r in results if r["null_row"] is not None]
    # Also include rolling prior anchor prompts (`anchor_gen1_tier1`, `anchor_gen2_tier2`) in nullspace!
    anc_dir = Path("data/evidence/open_ended_rsi_v58/anchors")
    for fn in ("anchor_gen1_tier1.jsonl", "anchor_gen2_tier2.jsonl"):
        for ar in _read_jsonl(anc_dir / fn):
            nulls.append(
                {
                    "task_id": ar["task_id"],
                    "modality": "noble_v3",
                    "system_prompt": NOBLE_SYS_PROMPT,
                    "prompt": str(ar["prompt"]),
                    "completion": "",
                }
            )

    _write_jsonl(ws / "dev_pairs.jsonl", pairs)
    _write_jsonl(ws / "dev_nullspace.jsonl", nulls)
    t0_hits = sum(1 for r in results if r["t0_ok"])
    rep_hits = sum(1 for r in results if r["rep_ok"])
    summary = {
        "schema": "rsi_lab.inkling_ws_dev_search.v1",
        "dev_total": len(results),
        "turn0_hits": t0_hits,
        "turn0_rate": round(t0_hits / max(1, len(results)), 4),
        "repair_hits": rep_hits,
        "recovered_pairs": len(pairs),
        "nullspace_rows": len(nulls),
        "elapsed_secs": round(time.perf_counter() - t0, 2),
        "per_task": [
            {"task_id": r["task_id"], "modality": r["modality"], "t0_ok": r["t0_ok"], "rep_ok": r["rep_ok"], "err0": r["err0"]}
            for r in results
        ],
    }
    _write_json(ws / "dev_search_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2, sort_keys=True))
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

    # Screen strictly on DEV (all tasks!) against base G0_raw (with per-arm incremental checkpointing)
    t0_map = {r["task_id"]: bool(r["t0_ok"]) for r in dev_search["per_task"]}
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
            return idx, ok, gen["finish_reason"] == "length"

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

    dev_screen: list[dict[str, Any]] = []
    base_dev_oks = [t0_map[str(r["task_id"])] for r in dev_rows]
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
    # Pick best zero-loss winner, else best net > 0
    zero_loss = [r for r in dev_screen if r["wins"] > 0 and r["losses"] == 0]
    if zero_loss:
        chosen = max(zero_loss, key=lambda r: (r["net"], -abs(float(r["scale"]) - 1.0)))
    else:
        pos = [r for r in dev_screen if r["net"] > 0]
        chosen = max(pos, key=lambda r: (r["net"], -r["losses"])) if pos else None

    if chosen is None and not bool(args.force_eval_best):
        out = {
            "schema": "rsi_lab.inkling_ws_eval_verdict.v1",
            "verdict": "STOP_DEV",
            "optimizer_updates": 0,
            "dev_screen": dev_screen,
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

    # Rolling prior anchors (`anchor_gen1_tier1`, `anchor_gen2_tier2`): `G0_raw` vs `WS_G1`
    anc_dir = Path("data/evidence/open_ended_rsi_v58/anchors")
    anchor_results: list[dict[str, Any]] = []
    anc_secs = 0.0
    for fn in ("anchor_gen1_tier1.jsonl", "anchor_gen2_tier2.jsonl"):
        arows = _read_jsonl(anc_dir / fn)
        a_g0, _, s1 = _run_arm(f"anc:{fn}:G0_raw", args.model_id, arows, 202912900)
        a_ws, _, s2 = _run_arm(f"anc:{fn}:{treat_tag}", treat_tag, arows, 202912900)
        anc_secs += s1 + s2
        awl = _wl(a_ws, a_g0)
        anchor_results.append(
            {
                "suite_id": Path(fn).stem,
                "g0_passed": sum(1 for x in a_g0 if x),
                "ws_passed": sum(1 for x in a_ws if x),
                "total": len(arows),
                "wins": awl["wins"],
                "losses": awl["losses"],
            }
        )

    max_trunc_rate = round(max(g0_tr, ws_tr, ct_tr) / max(1, len(eval_rows)), 4)
    anc_losses = sum(a["losses"] for a in anchor_results)
    promote = (
        max_trunc_rate <= 0.05
        and anc_losses == 0
        and vs_g0["net"] > 0
        and vs_g0["losses"] <= 1
        and vs_ctrl["net"] > 0
    )
    out = {
        "schema": "rsi_lab.inkling_ws_eval_verdict.v1",
        "verdict": "WS_G1_PROMOTE" if promote else "HOLD",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "selected_adapter": treat_tag,
        "selected_scale": chosen["scale"],
        "control_adapter": ctrl_tag,
        "dev_screen": dev_screen,
        "eval_total": len(eval_rows),
        "arm_pass_counts": {
            "G0_raw": sum(1 for x in g0_eval if x),
            "WS_G1": sum(1 for x in ws_eval if x),
            "WS_CTRL_ORTH": sum(1 for x in ct_eval if x),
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

    p1 = sub.add_parser("dev-search")
    p1.add_argument("--ws", required=True)
    p1.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p1.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p1.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    p1.add_argument("--effort", default="minimal")
    p1.add_argument("--max-tokens", type=int, default=4096)
    p1.add_argument("--repair-turns", type=int, default=4)
    p1.add_argument("--workers", type=int, default=4)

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
