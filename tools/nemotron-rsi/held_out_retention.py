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
import json
import re
import time
from typing import Any, Callable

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


def eval_held_out_retention_24(endpoint: str, *, max_workers: int = 8) -> dict[str, Any]:
    """Evaluate `HELD_OUT_RETENTION_24` under the unified Phase-3c decode cap."""
    t0 = time.perf_counter()
    tasks = build_held_out_retention_24()
    client = bn.LiveNemotronClient(
        endpoint,
        model="auto",
        timeout_s=120.0,
        enable_thinking=P3C_UNIFIED_ENABLE_THINKING,
    )

    def _one(t: RetentionTask) -> tuple[str, str, bool]:
        r = client.complete(
            "ret24",
            [
                {"role": "system", "content": "Answer accurately and concisely. Follow the requested output format exactly."},
                {"role": "user", "content": t.prompt},
            ],
            max_tokens=P3C_UNIFIED_MAX_TOKENS,
            temperature=0.0,
            seed=20261203,
        )
        return t.task_id, t.category, bool(t.checker(r.content))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))

    per_id_ok = {tid: ok for tid, _, ok in rows}
    passed = sum(1 for ok in per_id_ok.values() if ok)
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "per_id_ok": per_id_ok,
        "truncation": client.truncation.to_dict(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


__all__ = ["RetentionTask", "build_held_out_retention_24", "eval_held_out_retention_24"]
