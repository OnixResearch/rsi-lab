"""Disjoint 24-task held-out general capability retention exam (`HELD_OUT_RETENTION_24`).

Strictly disjoint from `edit_curriculum.build_chat_anchors_36()` (`OOF_36`) and
NEVER passed to `lora_trainer.py --anchors` for `P_null` nullspace protection
(Stage-0 MUST-FIX #3). Verifies zero catastrophic forgetting across arithmetic,
boolean/bitwise logic, Python tracing, string manipulation, JSON formatting,
and instruction following using deterministic exact checkers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import bootstrap_nemotron as bn
from phase3c_synthesis_tasks import P3C_UNIFIED_ENABLE_THINKING, P3C_UNIFIED_MAX_TOKENS


@dataclass(frozen=True)
class RetentionTask:
    task_id: str
    category: str
    prompt: str
    checker: Callable[[str], bool]


def _extract_last_int(text: str) -> int | None:
    nums = re.findall(r"-?\d+", text)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except ValueError:
        return None


def _exact_int(expected: int) -> Callable[[str], bool]:
    def _chk(raw: str) -> bool:
        return _extract_last_int(raw.strip()) == expected

    return _chk


def _exact_word(expected: str) -> Callable[[str], bool]:
    low = expected.lower()

    def _chk(raw: str) -> bool:
        cleaned = re.sub(r"[^a-z0-9_-]+", " ", raw.strip().lower()).strip()
        toks = cleaned.split()
        return bool(toks) and (cleaned == low or toks[-1] == low)

    return _chk


def _json_exact(expected: dict[str, Any]) -> Callable[[str], bool]:
    def _chk(raw: str) -> bool:
        obj = bn.extract_json_object(raw)
        return isinstance(obj, dict) and obj == expected

    return _chk


def build_held_out_retention_24() -> list[RetentionTask]:
    """Return 24 deterministic general-skill retention tasks never used in P_null anchors."""
    return [
        # Arithmetic (6)
        RetentionTask("ret24-00", "math", "Compute 37 * 29 - 143. Return ONLY the integer.", _exact_int(930)),
        RetentionTask("ret24-01", "math", "What is the remainder when 1000 is divided by 37? Return ONLY the integer.", _exact_int(1)),
        RetentionTask("ret24-02", "math", "Compute the sum of all integers from 1 to 25 inclusive. Return ONLY the integer.", _exact_int(325)),
        RetentionTask("ret24-03", "math", "If 3x + 17 = 62, what is x? Return ONLY the integer.", _exact_int(15)),
        RetentionTask("ret24-04", "math", "What is 2^11 - 2^8? Return ONLY the integer.", _exact_int(1792)),
        RetentionTask("ret24-05", "math", "What is the greatest common divisor of 84 and 126? Return ONLY the integer.", _exact_int(42)),
        # Logic & Bitwise (4)
        RetentionTask("ret24-06", "logic", "Evaluate (13 & 7) + (12 | 3) in decimal. Return ONLY the integer.", _exact_int(20)),
        RetentionTask("ret24-07", "logic", "If P is False, Q is True, and R is False, evaluate (P or Q) and (not R). Return ONLY True or False.", _exact_word("true")),
        RetentionTask("ret24-08", "logic", "Convert binary 101101 to decimal. Return ONLY the integer.", _exact_int(45)),
        RetentionTask("ret24-09", "logic", "How many 1-bits are in the binary representation of 219? Return ONLY the integer.", _exact_int(6)),
        # Python tracing (6)
        RetentionTask(
            "ret24-10", "python",
            "What does Python print for `print(sum(x*x for x in range(1, 6)))`? Return ONLY the integer.",
            _exact_int(55),
        ),
        RetentionTask(
            "ret24-11", "python",
            "What does Python evaluate for `len([i for i in range(1, 31) if i % 3 == 0 and i % 2 != 0])`? Return ONLY the integer.",
            _exact_int(5),
        ),
        RetentionTask(
            "ret24-12", "python",
            "What is the output of `'abcdefg'[::-2]` in Python? Return ONLY the string with no quotes.",
            _exact_word("geca"),
        ),
        RetentionTask(
            "ret24-13", "python",
            "In Python, after `a = [4, 1, 9, 2]; a.sort(); print(a[2])`, what integer is printed? Return ONLY the integer.",
            _exact_int(4),
        ),
        RetentionTask(
            "ret24-14", "python",
            "What does `d = {'a': 3, 'b': 5}; print(d.get('c', 7) + d['a'])` print in Python? Return ONLY the integer.",
            _exact_int(10),
        ),
        RetentionTask(
            "ret24-15", "python",
            "What is `7 // 2 + 7 % 2` in Python? Return ONLY the integer.",
            _exact_int(4),
        ),
        # Structured JSON (4)
        RetentionTask(
            "ret24-16", "json",
            'Return ONLY a JSON object with keys "status" set to "ready" and "count" set to 7.',
            _json_exact({"status": "ready", "count": 7}),
        ),
        RetentionTask(
            "ret24-17", "json",
            'Return ONLY a JSON object with keys "min" set to 3, "max" set to 9, and "sum" set to 12.',
            _json_exact({"min": 3, "max": 9, "sum": 12}),
        ),
        RetentionTask(
            "ret24-18", "json",
            'Return ONLY a JSON object with key "primes" mapped to the list [2, 3, 5, 7].',
            _json_exact({"primes": [2, 3, 5, 7]}),
        ),
        RetentionTask(
            "ret24-19", "json",
            'Return ONLY a JSON object with keys "ok" set to true and "retries" set to 0.',
            _json_exact({"ok": True, "retries": 0}),
        ),
        # General knowledge / reasoning / string transforms (4)
        RetentionTask(
            "ret24-20", "reason",
            "A train travels 210 km in 3 hours and then 140 km in 2 hours. What is its average speed in km/h? Return ONLY the integer.",
            _exact_int(70),
        ),
        RetentionTask(
            "ret24-21", "reason",
            "What is the 8th Fibonacci number where F(1)=1, F(2)=1, F(3)=2, ...? Return ONLY the integer.",
            _exact_int(21),
        ),
        RetentionTask(
            "ret24-22", "reason",
            "Reverse the letters of the word 'cranelift' and return ONLY the reversed word in lowercase.",
            _exact_word("tfilenarc"),
        ),
        RetentionTask(
            "ret24-23", "reason",
            "How many edges does a complete undirected graph on 6 vertices (K_6) have? Return ONLY the integer.",
            _exact_int(15),
        ),
    ]


def _fetch_served_model_ids(
    endpoint: str,
    *,
    timeout_s: float = 20.0,
    api_key: str = "EMPTY",
) -> tuple[str, list[str]]:
    """Query `GET {endpoint}/models` (normalized to `/v1/models`) and return `(models_url, model_ids)`."""
    base_root = bn.normalize_v1_base_url(endpoint)
    models_url = f"{base_root}/v1/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(models_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
    except Exception as exc:
        raise RuntimeError(
            f"E_MODEL_NOT_SERVED: failed to query served models at {models_url}: {exc}"
        ) from exc
    if not isinstance(parsed, Mapping):
        raise RuntimeError(f"E_MODEL_NOT_SERVED: malformed /models response at {models_url}: {parsed!r}")
    data = parsed.get("data")
    if not isinstance(data, list):
        raise RuntimeError(f"E_MODEL_NOT_SERVED: missing 'data' list at {models_url}: {parsed!r}")
    model_ids = [
        str(entry["id"]).strip()
        for entry in data
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"].strip()
    ]
    return models_url, model_ids


def resolve_and_verify_served_model(
    endpoint: str,
    model: str | None = None,
    *,
    timeout_s: float = 20.0,
    api_key: str = "EMPTY",
) -> str:
    """Resolve requested model (explicit arg or `RSI_SERVED_MODEL`) and fail-closed verify presence in `/models`.

    When an explicit model (not `None`/`""`/`"auto"`) is requested, verifies it exists in
    `GET {endpoint}/models` (`data[*]["id"]`), raising `RuntimeError("E_MODEL_NOT_SERVED: ...")`
    if absent — NEVER silently falling back to `data[0]["id"]`.
    """
    env_model = os.environ.get("RSI_SERVED_MODEL", "").strip()
    requested = (model if model is not None else env_model).strip()
    if not requested or requested.lower() == "auto":
        return "auto"

    models_url, served_ids = _fetch_served_model_ids(
        endpoint, timeout_s=timeout_s, api_key=api_key
    )
    if requested not in served_ids:
        raise RuntimeError(
            f"E_MODEL_NOT_SERVED: requested model {requested!r} is not present in "
            f"{models_url} (served={served_ids!r})"
        )
    return requested


def eval_held_out_retention_24(
    endpoint: str,
    *,
    model: str | None = None,
    model_selector: Callable[[str], str] | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Evaluate `HELD_OUT_RETENTION_24` under the unified Phase-3c decode cap.

    When `model_selector` is provided (prompt-only specialist router), every distinct
    selected adapter ID is verified fail-closed via `GET /v1/models` before execution.
    """
    t0 = time.perf_counter()
    tasks = build_held_out_retention_24()
    max_tokens = int(P3C_UNIFIED_MAX_TOKENS)

    if model_selector is not None:
        selected_by_tid = {t.task_id: str(model_selector(t.prompt)) for t in tasks}
        unique_models = sorted(set(selected_by_tid.values()))
        clients: dict[str, Any] = {}
        for mid in unique_models:
            verified_mid = resolve_and_verify_served_model(endpoint, mid)
            clients[mid] = bn.LiveNemotronClient(
                endpoint,
                model=verified_mid,
                timeout_s=120.0,
                enable_thinking=P3C_UNIFIED_ENABLE_THINKING,
            )
        route_counts: dict[str, int] = {}
        for mid in selected_by_tid.values():
            route_counts[mid] = route_counts.get(mid, 0) + 1
        resolved_model = f"routed:{','.join(unique_models)}"
    else:
        resolved_model = resolve_and_verify_served_model(endpoint, model)
        single_client = bn.LiveNemotronClient(
            endpoint,
            model=resolved_model,
            timeout_s=120.0,
            enable_thinking=P3C_UNIFIED_ENABLE_THINKING,
        )
        selected_by_tid = {t.task_id: resolved_model for t in tasks}
        clients = {resolved_model: single_client}
        route_counts = {resolved_model: len(tasks)}

    tl_state = threading.local()
    for cl in clients.values():
        trunc_obj = getattr(cl, "truncation", None)
        orig_record = getattr(trunc_obj, "record", None)
        if callable(orig_record):
            def _make_tracker(orig_fn: Callable[..., None]) -> Callable[..., None]:
                def _tracking_record(
                    *,
                    finish_reason: str | None,
                    content: str,
                    reasoning: str = "",
                    enable_thinking: bool = False,
                ) -> None:
                    tl_state.last_finish_reason = str(finish_reason or "").lower()
                    orig_fn(
                        finish_reason=finish_reason,
                        content=content,
                        reasoning=reasoning,
                        enable_thinking=enable_thinking,
                    )

                return _tracking_record

            trunc_obj.record = _make_tracker(orig_record)

    def _one(t: RetentionTask) -> tuple[str, str, bool, bool]:
        tl_state.last_finish_reason = ""
        cl = clients[selected_by_tid[t.task_id]]
        r = cl.complete(
            "ret24",
            [
                {"role": "system", "content": "Answer accurately and concisely. Follow the requested output format exactly."},
                {"role": "user", "content": t.prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=20261203,
        )
        finish_reason = str(
            getattr(tl_state, "last_finish_reason", "")
            or getattr(r, "finish_reason", "")
            or ""
        ).lower()
        comp_tokens = int(getattr(r, "completion_tokens", 0) or 0)
        is_length_stopped = (comp_tokens >= max_tokens) or (finish_reason == "length")
        return t.task_id, t.category, bool(t.checker(r.content)), is_length_stopped

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_id_ok = {tid: ok for tid, _, ok, _ in rows}
    passed = sum(1 for ok in per_id_ok.values() if ok)
    length_stopped_count = sum(1 for _, _, _, stopped in rows if stopped)
    truncation_rate = round(length_stopped_count / len(tasks), 6) if tasks else 0.0
    first_client = next(iter(clients.values()))
    served_model = resolved_model if model_selector is not None else str(getattr(first_client, "model", resolved_model))
    per_client_trunc = {m: c.truncation.to_dict() for m, c in sorted(clients.items())}
    if len(per_client_trunc) == 1:
        agg_trunc = first_client.truncation.to_dict()
    else:
        tot_req = sum(int(d.get("total_requests", 0) or 0) for d in per_client_trunc.values())
        tot_ls = sum(int(d.get("length_stopped", 0) or 0) for d in per_client_trunc.values())
        agg_trunc = {
            "total_requests": tot_req,
            "length_stopped": tot_ls,
            "truncation_rate": round(tot_ls / float(tot_req), 6) if tot_req > 0 else 0.0,
            "by_model": per_client_trunc,
        }
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "served_model": served_model,
        "route_counts": route_counts,
        "length_stopped_count": length_stopped_count,
        "truncation_rate": truncation_rate,
        "per_id_ok": per_id_ok,
        "truncation": agg_trunc,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="held_out_retention.py",
        description="Evaluate HELD_OUT_RETENTION_24 against a live OpenAI-compatible vLLM endpoint.",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("RSI_PARENT_ENDPOINT", ""),
        help="OpenAI-compatible vLLM endpoint URL (defaults to $RSI_PARENT_ENDPOINT).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit served model or LoRA adapter ID (defaults to $RSI_SERVED_MODEL or auto).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Concurrent worker threads (default: 8).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output JSON receipt path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    endpoint = str(args.endpoint or "").strip()
    if not endpoint:
        raise SystemExit("E_ENDPOINT_REQUIRED: pass --endpoint or set RSI_PARENT_ENDPOINT")
    result = eval_held_out_retention_24(
        endpoint,
        model=args.model,
        max_workers=int(args.max_workers),
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


__all__ = [
    "RetentionTask",
    "build_held_out_retention_24",
    "build_parser",
    "eval_held_out_retention_24",
    "main",
    "resolve_and_verify_served_model",
]


if __name__ == "__main__":
    raise SystemExit(main())
