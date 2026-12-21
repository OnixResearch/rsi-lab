"""Repair-Diff Token-Mask & Contrastive Distillation (teacher_calls = 0).

Extracts `(prompt, rejected_turn0, verified_turn1)` repair pairs from DEV self-repair
search traces and computes exact token-diff loss weights + contrastive log-odds margins
so LoRA gradient concentrates on the exact bug-fix tokens instead of boilerplate.

Pure & deterministic: no network, GPU, or filesystem side effects at core.
"""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class RepairDiffMaskResult:
    """Per-token weights aligned to `chosen_token_ids`."""

    weights: tuple[float, ...]
    diff_token_count: int
    total_token_count: int
    diff_fraction: float


@dataclass(frozen=True)
class RepairPairRecord:
    """Verified DEV self-repair pair (`teacher_calls = 0`)."""

    task_id: str
    family: str
    cluster: int
    prompt: str
    chosen_completion: str
    rejected_completion: str
    turn0_err_code: str
    diff_line_count: int
    teacher_calls: int = 0


def compute_token_diff_weights(
    rejected_token_ids: Sequence[int],
    chosen_token_ids: Sequence[int],
    *,
    diff_weight: float = 4.0,
    context_weight: float = 1.5,
    boilerplate_weight: float = 0.25,
    context_radius: int = 2,
    normalize_mean: bool = True,
) -> RepairDiffMaskResult:
    """Compute exact per-token loss weights highlighting tokens added/replaced in the fix.

    - Tokens inside `insert` / `replace` opcodes get `diff_weight`.
    - Tokens within `context_radius` of any diff span get `context_weight`.
    - Unchanged boilerplate tokens get `boilerplate_weight`.
    - If `normalize_mean=True`, weights are rescaled so mean(weights) == 1.0 (preserving
      effective learning-rate scale across examples with different diff lengths).
    """
    n = len(chosen_token_ids)
    if n == 0:
        return RepairDiffMaskResult(
            weights=(),
            diff_token_count=0,
            total_token_count=0,
            diff_fraction=0.0,
        )
    if diff_weight <= 0.0 or context_weight <= 0.0 or boilerplate_weight <= 0.0:
        raise ValueError("All diff weights must be strictly positive")
    if context_radius < 0:
        raise ValueError("context_radius must be >= 0")

    is_diff = [False] * n
    if not rejected_token_ids:
        # No Turn-0 rejected draft available: fall back to uniform 1.0 weights.
        return RepairDiffMaskResult(
            weights=tuple(1.0 for _ in range(n)),
            diff_token_count=n,
            total_token_count=n,
            diff_fraction=1.0,
        )

    matcher = difflib.SequenceMatcher(a=list(rejected_token_ids), b=list(chosen_token_ids), autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            for idx in range(j1, j2):
                is_diff[idx] = True

    diff_count = sum(1 for flag in is_diff if flag)
    if diff_count == 0:
        # Identical token streams (should be filtered upstream by data-lab lint-noble-sft).
        return RepairDiffMaskResult(
            weights=tuple(1.0 for _ in range(n)),
            diff_token_count=0,
            total_token_count=n,
            diff_fraction=0.0,
        )

    raw_weights = [boilerplate_weight] * n
    for idx, flag in enumerate(is_diff):
        if flag:
            raw_weights[idx] = diff_weight
            lo = max(0, idx - context_radius)
            hi = min(n, idx + context_radius + 1)
            for nb in range(lo, hi):
                if not is_diff[nb] and raw_weights[nb] < context_weight:
                    raw_weights[nb] = context_weight

    if normalize_mean:
        mean_w = sum(raw_weights) / float(n)
        if mean_w > 0.0:
            raw_weights = [w / mean_w for w in raw_weights]

    return RepairDiffMaskResult(
        weights=tuple(round(w, 6) for w in raw_weights),
        diff_token_count=diff_count,
        total_token_count=n,
        diff_fraction=round(diff_count / float(n), 6),
    )


def compute_contrastive_odds_loss_scalar(
    chosen_mean_logp: float,
    rejected_mean_logp: float,
    *,
    beta: float = 0.25,
    margin: float = 0.0,
) -> tuple[float, float]:
    """Pure scalar SimPO/DPO-style preference margin loss & accuracy indicator.

    Returns `(loss, preference_margin)` where:
      `preference_margin = chosen_mean_logp - rejected_mean_logp`
      `loss = -log(sigmoid(beta * (preference_margin - margin)))`
    Numerically stable via `log1p(exp(-z))`.
    """
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive")
    pref_margin = chosen_mean_logp - rejected_mean_logp
    z = beta * (pref_margin - margin)
    if z >= 0.0:
        loss = math.log1p(math.exp(-z))
    else:
        loss = -z + math.log1p(math.exp(z))
    return (loss, pref_margin)


def _count_diff_lines(rejected_text: str, chosen_text: str) -> int:
    rej_lines = rejected_text.strip().splitlines()
    cho_lines = chosen_text.strip().splitlines()
    matcher = difflib.SequenceMatcher(a=rej_lines, b=cho_lines, autojunk=False)
    changed = 0
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            changed += max(1, j2 - j1)
    return changed


def extract_repair_pairs_from_search_rows(
    rows: Sequence[dict[str, Any]],
) -> list[RepairPairRecord]:
    """Extract strictly verified, non-empty, non-identical `(rejected -> verified)` repair pairs.

    Enforces `teacher_calls == 0` fail-closed on every emitted pair.
    """
    pairs: list[RepairPairRecord] = []
    for row in rows:
        if not row.get("verified", True):
            continue
        if int(row.get("teacher_calls", 0)) != 0:
            raise ValueError(
                f"E_TEACHER_CALLS_FORBIDDEN: task={row.get('task_id')} has teacher_calls={row.get('teacher_calls')}"
            )
        chosen = str(row.get("completion") or row.get("verified_completion") or "").strip()
        rejected = str(row.get("turn0_rejected") or row.get("rejected") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            continue
        diff_lines = _count_diff_lines(rejected, chosen)
        if diff_lines <= 0:
            continue
        pairs.append(
            RepairPairRecord(
                task_id=str(row.get("task_id", "")),
                family=str(row.get("family", "unknown")),
                cluster=int(row.get("cluster", -1)),
                prompt=str(row.get("prompt", "")),
                chosen_completion=chosen,
                rejected_completion=rejected,
                turn0_err_code=str(row.get("turn0_err_code", "UNKNOWN")),
                diff_line_count=diff_lines,
                teacher_calls=0,
            )
        )
    return pairs
