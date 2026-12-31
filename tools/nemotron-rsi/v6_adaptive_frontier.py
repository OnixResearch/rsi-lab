"""100x RSI + Meta-RSI v6 (Blind-Spot Elimination Edition): Adaptive Frontier & Compute Allocation.

Functional Core (pure Python, zero GPU/PyTorch required, strictly default-off when `RSI_100X_V6=0`):
  - Pillar F2 (Adaptive Complexity Rotation + DEV-Only Domain Yield Weighting + Frontier Temp Floor):
      * `choose_v6_complexity_tier`: balanced 3-tier Noble complexity rotation
        (`clean_goldilocks` -> `skill_library` -> `tier3_compositional`).
      * `compute_dev_domain_weights`: scans strictly DEV-only `frontier_dev.jsonl` +
        `sft_g_next.jsonl` from prior `meta_epoch_*` directories (NEVER touching any
        `eval`/`val`/`lockbox`/`anchor` files) to compute Bayesian-smoothed DEV solve-yield
        weights clamped to `[min_weight, max_weight]` with mean ~1.0.
      * `resolve_v6_frontier_temp`: clamps frontier proposal temperature to `>= floor_temp`
        only when `v6_enabled=True`.
  - Pillar F6 (Adaptive Phase-2 Search Compute Allocator):
      * `plan_adaptive_phase2_turns`: pure deterministic allocator that awards 0 extra turns to
        solved tasks and hopeless static-parse loops (`best_cases_passed == 0` and
        `not any_compiled_eval`) and reallocates the freed budget to promising tasks in strict
        priority order while guaranteeing `sum(phase1_calls + extra_turns) <= len(misses) * base_budget_per_miss`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


V6_COMPLEXITY_TIERS: tuple[str, str, str] = (
    "clean_goldilocks",
    "skill_library",
    "tier3_compositional",
)

_META_EPOCH_DIR_RE = re.compile(r"^meta_epoch_(\d+)$")
_FORBIDDEN_SPLIT_RE = re.compile(r"(?:eval|val|lockbox|heldout|anchor)", re.IGNORECASE)
_FORBIDDEN_TASK_ID_RE = re.compile(
    r"(?:eval|lockbox|heldout|anchor)|(?:^|[^a-z0-9])val(?:$|[^a-z0-9](?!v\d+$))",
    re.IGNORECASE,
)
_ALLOWED_DEV_SPLITS: frozenset[str] = frozenset({"", "dev", "dev_search", "train"})


def choose_v6_complexity_tier(attempt_idx: int) -> str:
    """Balanced 3-tier Noble proposal complexity rotation for v6 (Pillar F2).

    - `attempt_idx % 3 == 0` -> `"clean_goldilocks"` (parameterized `P_A`/`P_B` ONLY, no Tier-3 essay)
    - `attempt_idx % 3 == 1` -> `"skill_library"`
    - `attempt_idx % 3 == 2` -> `"tier3_compositional"`
    """
    return V6_COMPLEXITY_TIERS[int(attempt_idx) % 3]


def resolve_v6_frontier_temp(
    base_temp: float,
    *,
    v6_enabled: bool,
    floor_temp: float = 0.88,
) -> float:
    """Clamp frontier proposal temperature to `>= floor_temp` when `v6_enabled=True`."""
    base = float(base_temp)
    if not bool(v6_enabled):
        return base
    floor = float(floor_temp)
    return max(base, floor)


def _is_forbidden_dev_row(row: Mapping[str, Any]) -> bool:
    """Fail-closed check rejecting any row tagged with eval/val/lockbox/heldout/anchor."""
    for key in ("split", "source_split"):
        raw = row.get(key)
        if raw is not None:
            val = str(raw).strip().lower()
            if val not in _ALLOWED_DEV_SPLITS or _FORBIDDEN_SPLIT_RE.search(val):
                return True
    for key in ("task_id", "record_id"):
        raw_id = str(row.get(key) or "").strip()
        if raw_id and _FORBIDDEN_TASK_ID_RE.search(raw_id):
            return True
    return False


def _read_dev_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects strictly from a DEV-only artifact file."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and not _is_forbidden_dev_row(obj):
            rows.append(obj)
    return rows


def _normalize_bounded_weights(
    yields: Mapping[str, float],
    domains: Sequence[str],
    *,
    min_weight: float,
    max_weight: float,
) -> dict[str, float]:
    """Deterministically normalize positive scores into `[min_weight, max_weight]` with mean ~1.0.

    Uses monotone bounded water-filling when `min_weight <= 1.0 <= max_weight` so every domain
    weight stays strictly within `[min_weight, max_weight]`, preserves yield ordering, and achieves
    mean ~1.0. Falls back to direct mean-ratio clamping if the requested interval excludes 1.0.
    """
    n = len(domains)
    if n == 0:
        return {}
    lo = float(min_weight)
    hi = max(lo, float(max_weight))
    vals = [max(1e-12, float(yields[d])) for d in domains]
    mean_v = sum(vals) / float(n)
    if mean_v <= 0.0:
        default_w = max(lo, min(hi, 1.0))
        return {d: round(default_w, 6) for d in domains}

    if lo > 1.0 or hi < 1.0 or math.isclose(lo, hi, abs_tol=1e-12):
        return {d: round(max(lo, min(hi, v / mean_v)), 6) for d, v in zip(domains, vals)}

    # Monotone scale search: find `scale > 0` such that mean(clamp(scale * v, lo, hi)) == 1.0
    target_sum = float(n)
    min_v = min(vals)
    max_v = max(vals)
    s_lo = lo / max_v
    s_hi = hi / min_v
    for _ in range(64):
        mid = 0.5 * (s_lo + s_hi)
        total = sum(max(lo, min(hi, mid * v)) for v in vals)
        if total < target_sum:
            s_lo = mid
        else:
            s_hi = mid
    scale = 0.5 * (s_lo + s_hi)
    return {d: round(max(lo, min(hi, scale * v)), 6) for d, v in zip(domains, vals)}


def compute_dev_domain_weights(
    evidence_root: Path | str,
    *,
    allowed_domains: Sequence[str],
    exclude_epoch: str = "",
    lookback_epochs: int = 8,
    min_weight: float = 0.6,
    max_weight: float = 2.0,
) -> dict[str, float]:
    """Compute Bayesian-smoothed DEV-only domain sampling weights from prior meta-epochs.

    Scans strictly DEV-only `frontier_dev.jsonl` and `sft_g_next.jsonl` from the last
    `<= lookback_epochs` prior `meta_epoch_*` directories (skipping `exclude_epoch` and NEVER
    reading any `eval`, `val`, `lockbox`, or `anchor` file).

    Per-domain DEV solve yield is `(solved + 0.5) / (proposed + 2.0)`, normalized deterministically
    into `[min_weight, max_weight]` with exploration floor `min_weight` and mean ~1.0.
    Returns uniform `{d: 1.0}` if no prior DEV data is available.
    """
    domains = list(dict.fromkeys(str(d).strip() for d in allowed_domains if str(d).strip()))
    if not domains:
        return {}

    lo = max(0.01, float(min_weight))
    hi = max(lo, float(max_weight))
    limit = max(0, int(lookback_epochs))
    root = Path(evidence_root)
    excl = str(exclude_epoch or "").strip()
    excl_match = _META_EPOCH_DIR_RE.match(excl) if excl else None
    excl_num = int(excl_match.group(1)) if excl_match else None

    if limit <= 0 or not root.is_dir():
        return {d: 1.0 for d in domains}

    epoch_dirs: list[tuple[int, Path]] = []
    for ep_dir in root.glob("meta_epoch_*"):
        if not ep_dir.is_dir():
            continue
        match = _META_EPOCH_DIR_RE.match(ep_dir.name)
        if not match:
            continue
        ep_num = int(match.group(1))
        if excl and ep_dir.name == excl:
            continue
        if excl_num is not None and ep_num >= excl_num:
            continue
        epoch_dirs.append((ep_num, ep_dir))
    epoch_dirs.sort(key=lambda item: (item[0], item[1].name), reverse=True)

    allowed_set = set(domains)
    proposed: dict[str, int] = {d: 0 for d in domains}
    solved: dict[str, int] = {d: 0 for d in domains}

    used_epochs = 0
    for _ep_num, ep_dir in epoch_dirs:
        if used_epochs >= limit:
            break
        dev_rows = _read_dev_jsonl(ep_dir / "frontier_dev.jsonl")
        sft_rows = _read_dev_jsonl(ep_dir / "sft_g_next.jsonl")
        if not dev_rows and not sft_rows:
            continue
        used_epochs += 1

        dom_by_tid: dict[str, str] = {}
        dom_by_fid: dict[str, str] = {}
        for row in dev_rows:
            dom = str(row.get("domain") or "").strip()
            tid = str(row.get("task_id") or "").strip()
            fid = str(row.get("family_id") or "").strip()
            if tid and dom:
                dom_by_tid[tid] = dom
            if fid and dom:
                dom_by_fid[fid] = dom
            if dom in allowed_set:
                proposed[dom] += 1

        seen_solved_tids: set[str] = set()
        for idx_s, row in enumerate(sft_rows):
            tid = str(row.get("task_id") or "").strip()
            fid = str(row.get("family_id") or "").strip()
            dedup_key = tid or f"__row_{idx_s}"
            if dedup_key in seen_solved_tids:
                continue
            seen_solved_tids.add(dedup_key)
            dom = str(
                row.get("domain")
                or dom_by_tid.get(tid)
                or dom_by_fid.get(fid)
                or ""
            ).strip()
            if dom in allowed_set:
                solved[dom] += 1

    if sum(proposed.values()) == 0 and sum(solved.values()) == 0:
        return {d: 1.0 for d in domains}

    yields = {
        d: (float(solved[d]) + 0.5) / (float(proposed[d]) + 2.0)
        for d in domains
    }
    return _normalize_bounded_weights(yields, domains, min_weight=lo, max_weight=hi)


def plan_adaptive_phase2_turns(
    phase1_results: Sequence[Mapping[str, Any]],
    *,
    phase1_turns: int = 3,
    base_budget_per_miss: int = 6,
    max_total_turns_per_task: int = 8,
) -> dict[str, int]:
    """Pure deterministic Phase-2 adaptive search compute allocator (Pillar F6).

    Given Phase-1 outcomes for all Turn-0 misses (`task_id`, `solved`, `attempts_count`,
    `best_cases_passed`, `any_compiled_eval`):
      1. Allocates `0` extra turns to solved tasks.
      2. Allocates `0` extra turns to hopeless static-parse loops
         (`best_cases_passed == 0` and `not any_compiled_eval`).
      3. Reallocates the remaining call budget
         `len(misses) * base_budget_per_miss - sum(phase1_calls_used)` in strict priority order
         (highest `best_cases_passed` first, then `any_compiled_eval`, then ascending `task_id`),
         up to `max_total_turns_per_task - phase1_turns` extra turns per promising task.
      4. Strictly guarantees `sum(phase1_calls + extra_turns) <= len(misses) * base_budget_per_miss`.
    """
    if not phase1_results:
        return {}

    p1_turns = max(0, int(phase1_turns))
    base_budget = max(0, int(base_budget_per_miss))
    max_total = max(p1_turns, int(max_total_turns_per_task))
    max_extra_cap = max(0, max_total - p1_turns)

    normalized: list[dict[str, Any]] = []
    plan: dict[str, int] = {}
    phase1_calls_used = 0

    for item in phase1_results:
        tid = str(item.get("task_id") or "").strip()
        if not tid:
            raise ValueError("phase1_results entry must contain a non-empty task_id")
        if tid in plan:
            raise ValueError(f"Duplicate task_id in phase1_results: {tid!r}")
        solved = bool(item.get("solved", False))
        attempts_count = max(0, int(item.get("attempts_count", p1_turns)))
        best_cases_passed = max(0, int(item.get("best_cases_passed", 0)))
        any_compiled_eval = bool(item.get("any_compiled_eval", False))
        plan[tid] = 0
        phase1_calls_used += attempts_count
        normalized.append(
            {
                "task_id": tid,
                "solved": solved,
                "attempts_count": attempts_count,
                "best_cases_passed": best_cases_passed,
                "any_compiled_eval": any_compiled_eval,
            }
        )

    total_call_cap = len(normalized) * base_budget
    remaining_budget = max(0, total_call_cap - phase1_calls_used)
    if remaining_budget <= 0 or max_extra_cap <= 0:
        return plan

    promising = [
        row
        for row in normalized
        if (not row["solved"]) and (row["best_cases_passed"] > 0 or row["any_compiled_eval"])
    ]
    promising.sort(
        key=lambda row: (
            -int(row["best_cases_passed"]),
            -(1 if row["any_compiled_eval"] else 0),
            str(row["task_id"]),
        )
    )

    for row in promising:
        if remaining_budget <= 0:
            break
        per_task_cap = min(max_extra_cap, max(0, max_total - int(row["attempts_count"])))
        grant = min(per_task_cap, remaining_budget)
        if grant > 0:
            plan[str(row["task_id"])] = int(grant)
            remaining_budget -= int(grant)

    return plan
