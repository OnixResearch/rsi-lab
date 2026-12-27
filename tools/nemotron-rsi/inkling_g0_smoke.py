#!/usr/bin/env python3
"""Stage-0 Live G0 Benchmark & Smoke Gate for `Ash-Eriga/Inkling-2-Mini-Thinkingless` on DGX Spark GB10.

Runs strictly on disjoint DEV/anchor suites (`anchor_gen1_tier1`, `anchor_gen2_tier2` — ZERO VAL/lockbox!)
comparing Blackwell NVFP4 + DSpark 7-token speculative decoding head-to-head against Nemotron-3.5-30B.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import time
import urllib.request
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import open_ended_frontier as oef  # noqa: E402

_RUST_FENCE_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)


def _call_inkling(
    *,
    endpoint: str,
    model_id: str,
    prompt: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert Noble v3 systems-kernel engineer. "
                    "Emit ONLY the complete Noble Rust-subset function inside a single ```rust code block."
                ),
            },
            {"role": "user", "content": prompt},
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
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "finish_reason": str(choice.get("finish_reason") or "stop"),
        "completion_tokens": comp_toks,
        "elapsed_secs": round(dt, 3),
        "tok_per_sec": round(comp_toks / dt, 1) if dt > 0 else 0.0,
    }


def _eval_suite(
    *,
    suite_path: Path,
    endpoint: str,
    model_id: str,
    noble_bin: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    workers: int,
) -> dict[str, Any]:
    rows = [json.loads(l) for l in suite_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t_suite = time.perf_counter()

    def _run_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, task = item
        gen = _call_inkling(
            endpoint=endpoint,
            model_id=model_id,
            prompt=str(task["prompt"]),
            effort=effort,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=20289800 + idx,
        )
        m = _RUST_FENCE_RE.search(gen["content"])
        code = m.group(1).strip() if m else ""
        if not code:
            ok, err = False, "E_EMPTY_CODE"
        else:
            res, rerr = oef._run_noble_eval_json(
                noble_bin=noble_bin,
                source=code,
                fn_name=str(task["fn_name"]),
                require_ct=bool(task.get("require_ct", False)),
                require_pre_count=int(task.get("require_pre_count", 1)),
                cases=list(task.get("hidden_cases") or []),
            )
            if res is None:
                ok, err = False, rerr
            else:
                ok = bool(res.get("ok", False))
                err = "OK" if ok else f"{res.get('error_code')}:{str(res.get('first_failure') or res.get('error_message') or '')[:100]}"
        return {
            "task_id": str(task["task_id"]),
            "family": str(task.get("family", "")),
            "ok": ok,
            "err": err,
            "finish_reason": gen["finish_reason"],
            "completion_tokens": gen["completion_tokens"],
            "elapsed_secs": gen["elapsed_secs"],
            "tok_per_sec": gen["tok_per_sec"],
            "reasoning_chars": gen["reasoning_chars"],
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_run_one, list(enumerate(rows))))

    wall = round(time.perf_counter() - t_suite, 2)
    passed = sum(1 for r in results if r["ok"])
    truncs = sum(1 for r in results if r["finish_reason"] == "length")
    tot_toks = sum(int(r["completion_tokens"]) for r in results)
    return {
        "suite": suite_path.stem,
        "effort": effort,
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / max(1, len(results)), 4),
        "truncations": truncs,
        "total_completion_tokens": tot_toks,
        "mean_completion_tokens": round(tot_toks / max(1, len(results)), 1),
        "wall_secs": wall,
        "aggregate_tok_per_sec": round(tot_toks / max(0.01, wall), 1),
        "mean_per_req_tok_per_sec": round(sum(r["tok_per_sec"] for r in results) / max(1, len(results)), 1),
        "per_task": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini-Thinkingless Stage-0 G0 Smoke Benchmark")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18101/v1")
    ap.add_argument("--model-id", default="inkling-2-mini-thinkingless")
    ap.add_argument("--noble-bin", default=str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa"))
    ap.add_argument("--efforts", default="minimal,medium")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/evidence/inkling2_g0_smoke/smoke_receipt.json")
    args = ap.parse_args()

    anc_dir = Path("data/evidence/open_ended_rsi_v58/anchors")
    suites = [anc_dir / "anchor_gen1_tier1.jsonl", anc_dir / "anchor_gen2_tier2.jsonl"]
    out_rows = []
    for eff in [e.strip() for e in args.efforts.split(",") if e.strip()]:
        for sp in suites:
            rec = _eval_suite(
                suite_path=sp,
                endpoint=args.endpoint,
                model_id=args.model_id,
                noble_bin=args.noble_bin,
                effort=eff,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                workers=args.workers,
            )
            out_rows.append(rec)
            print(
                json.dumps(
                    {k: v for k, v in rec.items() if k != "per_task"},
                    sort_keys=True,
                ),
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"model_id": args.model_id, "runs": out_rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
