#!/usr/bin/env python3
"""Strict, source-bound verifier for the message-delivery task report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TASK_ID = "message-delivery-audit"
EXPECTED_ANSWER = "\n".join(
    (
        "Each outbound attempt has a deadline (3 s); on transport error/timeout the message stays at the head of its bounded per-recipient queue, is retried with exponential backoff (≤1 s) and the peer's agents are marked `available = false` (the communication policy then defers instead of giving up); a later success or `Hello` marks them available again.",
        "Dropping the local RPC wait cannot recall a message the receiver already admitted; ordinary cancellation and stale-receipt handling still apply there.",
        "// Ablation: a partitioned agent's link behaves like a failing transport.",
        "// Ablation: lost in the network; the sender believes it was delivered.",
        "| `delivery_failed` | `from`, `to`, `kind`, `msg`, `reason` |",
        "| `stale_result` | `agent`, `task`, `kind`, `from` (late reply not applied, including a valid but closed-source `Ack`/`Progress`; it does not change task/status or extend the request timeout) |",
    )
)
MAX_REPORT_BYTES = 16 * 1024


class InvalidReport(ValueError):
    """The report is malformed or does not match the trusted evidence."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidReport(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise InvalidReport(f"non-standard JSON value: {value}")


def validate_report_bytes(raw: bytes) -> None:
    if not raw:
        raise InvalidReport("report is empty")
    if len(raw) > MAX_REPORT_BYTES:
        raise InvalidReport("report exceeds the size limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidReport("report is not UTF-8") from exc
    try:
        report = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise InvalidReport("report is not valid JSON") from exc
    if not isinstance(report, dict):
        raise InvalidReport("report must be a JSON object")
    if set(report) != {"task_id", "answer"}:
        raise InvalidReport("report must contain exactly task_id and answer")
    if type(report["task_id"]) is not str or report["task_id"] != TASK_ID:
        raise InvalidReport("task_id does not identify the scenario root")
    if type(report["answer"]) is not str:
        raise InvalidReport("answer is missing, null, or not a string")
    if report["answer"] != EXPECTED_ANSWER:
        raise InvalidReport("answer is incomplete, altered, contradictory, or contains extra claims")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: verify_report.py REPORT.json", file=sys.stderr)
        return 2
    try:
        raw = Path(args[0]).read_bytes()
        validate_report_bytes(raw)
    except (OSError, InvalidReport) as exc:
        print(f"report rejected: {exc}", file=sys.stderr)
        return 1
    print("report accepted: exact root answer matches all trusted source evidence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
