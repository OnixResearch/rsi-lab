"""Consumer-visible validation and extraction for runtime/verifier receipts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


class ReceiptError(ValueError):
    """A Harbor task input or runtime result violates the investigation contract."""


REQUIRED_COUNTERS = (
    "backend_calls",
    "backend_time_us",
    "events_ingested",
    "messages_sent",
    "bytes_sent",
)


def scenario_task_id(scenario: Any) -> str:
    if not isinstance(scenario, dict):
        raise ReceiptError("scenario root must be an object")
    if scenario.get("format") != "rwkv-clm-swarm-scenario" or scenario.get("version") != 1:
        raise ReceiptError("expected an RWKV-CLM scenario v1")
    tasks = scenario.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
        raise ReceiptError("Harbor input must contain exactly one root task")
    task = tasks[0]
    task_id = task.get("id")
    if not isinstance(task_id, str) or not task_id:
        raise ReceiptError("scenario root task has no valid id")
    if "expected" in task and task["expected"] != {}:
        raise ReceiptError("scenario root must not contain expected answer values")
    events = scenario.get("events", [])
    if events != []:
        raise ReceiptError("Harbor input must not contain driver events")
    return task_id


def summary_receipt(summary: Any, expected_task_id: str) -> dict[str, Any]:
    """Validate one real RunSummary and retain its observable runtime counters."""
    if not isinstance(summary, dict):
        raise ReceiptError("RunSummary must be a JSON object")
    tasks = summary.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
        raise ReceiptError("RunSummary must contain exactly one root task outcome")
    task = tasks[0]
    if task.get("id") != expected_task_id:
        raise ReceiptError("RunSummary root task id does not match the input scenario")
    if "answer" not in task:
        raise ReceiptError("RunSummary root task outcome has no answer field")
    answer = task.get("answer")
    if answer is not None and not isinstance(answer, str):
        raise ReceiptError("RunSummary root answer must be a string or null")

    metrics = summary.get("metrics")
    counters = metrics.get("counters") if isinstance(metrics, dict) else None
    if not isinstance(counters, dict):
        raise ReceiptError("RunSummary has no metrics counter map")
    observed: dict[str, int] = {}
    for name in REQUIRED_COUNTERS:
        value = counters.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReceiptError(f"RunSummary counter {name!r} must be a nonnegative integer")
        observed[name] = value

    budget_used = summary.get("budget_used")
    if isinstance(budget_used, bool) or not isinstance(budget_used, int) or budget_used < 0:
        raise ReceiptError("RunSummary budget_used must be a nonnegative integer")
    elapsed_ms = summary.get("elapsed_ms")
    if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, int) or elapsed_ms < 0:
        raise ReceiptError("RunSummary elapsed_ms must be a nonnegative integer")
    if not isinstance(summary.get("timed_out"), bool):
        raise ReceiptError("RunSummary timed_out must be a boolean")

    label = summary.get("label")
    if (
        not isinstance(label, dict)
        or not isinstance(label.get("backend"), str)
        or not isinstance(label.get("transport"), str)
    ):
        raise ReceiptError("RunSummary has no backend/transport provenance label")
    return {
        "answer": answer,
        "runtime_elapsed_ms": elapsed_ms,
        "runtime_timed_out": summary["timed_out"],
        "budget_used": budget_used,
        "budget_components_total": observed["backend_calls"] + observed["events_ingested"],
        "budget_components_match": budget_used == observed["backend_calls"] + observed["events_ingested"],
        "backend_calls": observed["backend_calls"],
        "backend_time_us": observed["backend_time_us"],
        "events_ingested": observed["events_ingested"],
        "messages": observed["messages_sent"],
        "bytes": observed["bytes_sent"],
        "runtime_backend": label["backend"],
        "runtime_transport": label["transport"],
    }


def primary_reward(rewards: Any) -> float | None:
    """Read Harbor's primary verifier reward without using runtime self-scoring."""
    if not isinstance(rewards, Mapping) or not rewards:
        return None
    if "reward" in rewards:
        raw = rewards["reward"]
    elif len(rewards) == 1:
        raw = next(iter(rewards.values()))
    else:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    reward = float(raw)
    return reward if math.isfinite(reward) else None


TRIAL_END_REASONS = ("self_ended", "step_cap", "timeout", "usage_limit_or_refusal", "error")


def derive_end_reason(receipt: Mapping[str, Any]) -> str:
    """Derive one canonical trial end reason from a Harbor receipt (issue #103).

    Works on both new receipts (with `done_tasks` / `calls_detail`) and legacy receipts.
    Fixed set: `self_ended`, `step_cap`, `timeout`, `usage_limit_or_refusal`, `error`.
    """
    teacher = receipt.get("teacher") if isinstance(receipt.get("teacher"), Mapping) else {}
    failures = [str(k).lower() for k in (receipt.get("teacher_failure_kinds") or teacher.get("failure_kinds") or [])]
    calls_detail = teacher.get("calls_detail") if isinstance(teacher.get("calls_detail"), list) else []
    call_errs = [str(c.get("error") or "").lower() for c in calls_detail if isinstance(c, Mapping) and not c.get("ok")]
    all_errs = failures + call_errs

    if any(tok in err for err in all_errs for tok in ("usage_limit", "subscription", "refused")):
        return "usage_limit_or_refusal"
    if (
        bool(receipt.get("runtime_timed_out"))
        or bool(receipt.get("command_timed_out"))
        or any("timeout" in err for err in all_errs)
    ):
        return "timeout"
    done_tasks = teacher.get("done_tasks") if isinstance(teacher.get("done_tasks"), list) else []
    if done_tasks or bool(receipt.get("teacher_done")):
        return "self_ended"
    steps = teacher.get("steps") if isinstance(teacher.get("steps"), Mapping) else {}
    max_steps = teacher.get("max_steps")
    self_check_max = teacher.get("self_check_max_steps")
    if steps and isinstance(max_steps, int) and max_steps > 0:
        for task, count in steps.items():
            if not isinstance(count, int):
                continue
            cap = self_check_max if (isinstance(self_check_max, int) and "check" in str(task).lower()) else max_steps
            if cap and count >= cap:
                return "step_cap"
    return "error"
