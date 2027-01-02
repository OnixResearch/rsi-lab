"""Fast-Fail `DEV_HOLD` Preflight Gate (Functional Core / Imperative Shell).

Prevents burning placebo training compute and single-use `VAL` pools on candidate
adapters that fail to demonstrate real learning on a held-out, stratified slice
of `DEV_*`:
  - `split_dev_pool_stratified`: Deterministically splits a `DEV_*` pool (`N=160`)
    into `dev_train` (`144` = `36/domain`) and `dev_hold` (`16` = `4/domain`),
    forbidding non-`DEV_` pools (`E_DEV_HOLD_NON_DEV_FORBIDDEN`), proving `0%`
    overlap across `(task_id, normalized_prompt_sha256, symbol_name)`, and
    emitting a SHA-256 sealed split manifest.
  - `evaluate_dev_hold_gate`: Pure-core gate comparing a candidate arm against `B0`
    strictly on `DEV_HOLD`, failing closed (`FAST_FAIL_NO_LEARNING`) if:
      1. net gain `< min_net_gain` (default `3`),
      2. candidate hard-domain passes `< min_hard_domain_passes` (default `1` across
         `{"latest_noble_nssa_kernels", "triton_blackwell_kernels"}`),
      3. candidate raw-token truncation rate `> max_trunc_rate` (default `0.05`),
      4. any missing/extra/domain-mismatched task ID (`E_DEV_HOLD_TASK_MISMATCH`), or
      5. non-`DEV_` `pool_id` (`E_DEV_HOLD_NON_DEV_FORBIDDEN`).
  - Thin CLI subcommands: `split-dev-pool` and `evaluate-gate` (emitting
    `"proceed": true/false` in JSON stdout for Lattice Condition routing).

Clean-room MIT OR Apache-2.0. Python 3.12+ stdlib only; zero hardcoded host paths.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

SCHEMA_DEV_HOLD_SPLIT = "rsi-lab.dev-hold.split-manifest.v1"
SCHEMA_DEV_HOLD_GATE = "rsi-lab.dev-hold.gate-receipt.v1"

HARD_DOMAINS: frozenset[str] = frozenset(
    {
        "latest_noble_nssa_kernels",
        "triton_blackwell_kernels",
    }
)

DEFAULT_HOLD_PER_DOMAIN = 4
DEFAULT_SPLIT_SEED = 20270101
DEFAULT_MIN_NET_GAIN = 3
DEFAULT_MIN_HARD_DOMAIN_PASSES = 1
DEFAULT_MAX_TRUNC_RATE = 0.05


class DevHoldDecision(str, Enum):
    """Exhaustive decision enum for the `DEV_HOLD` fast-fail gate."""

    PROCEED_TO_PLACEBO_AND_VAL = "PROCEED_TO_PLACEBO_AND_VAL"
    FAST_FAIL_NO_LEARNING = "FAST_FAIL_NO_LEARNING"


class DevHoldFailureReason(str, Enum):
    """Typed reasons a candidate fails the `DEV_HOLD` gate."""

    NET_GAIN_BELOW_MIN = "NET_GAIN_BELOW_MIN"
    HARD_DOMAIN_PASSES_BELOW_MIN = "HARD_DOMAIN_PASSES_BELOW_MIN"
    CAND_TRUNCATION_ABOVE_MAX = "CAND_TRUNCATION_ABOVE_MAX"


class DevHoldErrorCode(str, Enum):
    """Fail-closed typed error codes for `DEV_HOLD` splitting and gating."""

    E_DEV_HOLD_NON_DEV_FORBIDDEN = "E_DEV_HOLD_NON_DEV_FORBIDDEN"
    E_DEV_HOLD_EMPTY_POOL = "E_DEV_HOLD_EMPTY_POOL"
    E_DEV_HOLD_INVALID_SPLIT_CONFIG = "E_DEV_HOLD_INVALID_SPLIT_CONFIG"
    E_DEV_HOLD_OVERLAP_DETECTED = "E_DEV_HOLD_OVERLAP_DETECTED"
    E_DEV_HOLD_TASK_MISMATCH = "E_DEV_HOLD_TASK_MISMATCH"
    E_DEV_HOLD_INVALID_PARAM = "E_DEV_HOLD_INVALID_PARAM"
    E_DEV_HOLD_RECEIPT_INVALID = "E_DEV_HOLD_RECEIPT_INVALID"


class DevHoldError(RuntimeError):
    """Fail-closed typed exception carrying a structured `DevHoldErrorCode`."""

    def __init__(self, code: DevHoldErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Functional Core: Canonical Hashing, Identity Extraction & Validation
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(encoded)


def _normalize_prompt_hash(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", prompt.strip().lower())
    return _sha256_bytes(norm.encode("utf-8"))


def _require_dev_pool_id(pool_id: str, *, context: str) -> str:
    pid = str(pool_id or "").strip()
    if not pid.startswith("DEV_"):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_NON_DEV_FORBIDDEN,
            f"Refusing non-DEV pool_id={pid!r} in {context}; pool_id must start with 'DEV_'",
        )
    return pid


def _extract_task_identities(task: Mapping[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    """Extract `(task_id, normalized_prompt_sha256, symbols)` fail-closed from a task record."""
    task_id = str(task.get("task_id") or "").strip()
    if not task_id:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
            "Task record is missing non-empty 'task_id'",
        )

    prompt_hash = str(task.get("normalized_prompt_sha256") or "").strip()
    if not prompt_hash:
        prompt_text = str(task.get("prompt") or "").strip()
        if not prompt_text:
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
                f"Task {task_id!r} is missing both 'normalized_prompt_sha256' and 'prompt'",
            )
        prompt_hash = _normalize_prompt_hash(prompt_text)

    raw_syms: list[str] = []
    primary_sym = str(task.get("symbol_name") or "").strip()
    if primary_sym:
        raw_syms.append(primary_sym)
    extra_syms = task.get("symbols")
    if isinstance(extra_syms, list):
        for sym in extra_syms:
            s = str(sym or "").strip()
            if s and s not in raw_syms:
                raw_syms.append(s)
    if not raw_syms:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
            f"Task {task_id!r} is missing non-empty 'symbol_name'",
        )
    return task_id, prompt_hash, tuple(raw_syms)


def _compute_tasks_sha256(tasks: Sequence[Mapping[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for t in tasks:
        task_id, prompt_hash, syms = _extract_task_identities(t)
        canonical = json.dumps(
            {
                "task_id": task_id,
                "pool_id": str(t.get("pool_id") or ""),
                "domain": str(t.get("domain") or ""),
                "symbol_name": syms[0],
                "normalized_prompt_sha256": prompt_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Functional Core: Deterministic Stratified `DEV_*` Split
# ---------------------------------------------------------------------------


def split_dev_pool_stratified(
    dev_tasks: Sequence[Mapping[str, Any]],
    *,
    hold_per_domain: int = DEFAULT_HOLD_PER_DOMAIN,
    seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """Deterministically split a `DEV_*` pool into disjoint `dev_train` and `dev_hold`.

    Enforces:
      - Every task has a consistent `pool_id` starting with `DEV_` (`E_DEV_HOLD_NON_DEV_FORBIDDEN`).
      - Every domain has strictly more than `hold_per_domain` tasks (`E_DEV_HOLD_INVALID_SPLIT_CONFIG`).
      - `0%` overlap between `dev_train` and `dev_hold` (and zero internal identity collisions)
        across `task_id`, `normalized_prompt_sha256`, and `symbol_name` (`E_DEV_HOLD_OVERLAP_DETECTED`).
      - Returns `dev_train`, `dev_hold`, and a SHA-256 sealed `manifest`.
    """
    if isinstance(hold_per_domain, bool) or int(hold_per_domain) < 1:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
            f"hold_per_domain must be an integer >= 1, got {hold_per_domain!r}",
        )
    if isinstance(seed, bool):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
            f"seed must be an integer, got {seed!r}",
        )
    if not dev_tasks:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_EMPTY_POOL,
            "Cannot split an empty DEV pool",
        )

    hold_k = int(hold_per_domain)
    split_seed = int(seed)

    pool_ids: set[str] = set()
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Track identities across the full input pool to fail closed on duplicate identities.
    seen_task_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    seen_symbols: set[str] = set()
    dup_task_ids: list[str] = []
    dup_prompt_hashes: list[str] = []
    dup_symbols: list[str] = []

    for idx, raw_task in enumerate(dev_tasks):
        if not isinstance(raw_task, Mapping):
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
                f"Task at index {idx} is not a mapping",
            )
        pid = _require_dev_pool_id(
            str(raw_task.get("pool_id") or ""),
            context=f"split_dev_pool_stratified(task_index={idx})",
        )
        pool_ids.add(pid)

        domain = str(raw_task.get("domain") or "").strip()
        if not domain:
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
                f"Task at index {idx} is missing non-empty 'domain'",
            )

        task_id, prompt_hash, syms = _extract_task_identities(raw_task)

        if task_id in seen_task_ids:
            dup_task_ids.append(task_id)
        seen_task_ids.add(task_id)

        if prompt_hash in seen_prompt_hashes:
            dup_prompt_hashes.append(prompt_hash)
        seen_prompt_hashes.add(prompt_hash)

        for sym in syms:
            if sym in seen_symbols:
                dup_symbols.append(sym)
            seen_symbols.add(sym)

        task_copy = dict(raw_task)
        task_copy["normalized_prompt_sha256"] = prompt_hash
        by_domain[domain].append(task_copy)

    if len(pool_ids) != 1:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
            f"Expected tasks from a single DEV_* pool, found {sorted(pool_ids)!r}",
        )
    source_pool_id = next(iter(pool_ids))

    if dup_task_ids or dup_prompt_hashes or dup_symbols:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_OVERLAP_DETECTED,
            "Duplicate task identities inside source DEV pool: "
            f"task_id={len(dup_task_ids)}, "
            f"normalized_prompt_sha256={len(dup_prompt_hashes)}, "
            f"symbol_name={len(dup_symbols)}",
        )

    dev_train: list[dict[str, Any]] = []
    dev_hold: list[dict[str, Any]] = []
    domain_counts_train: dict[str, int] = {}
    domain_counts_hold: dict[str, int] = {}

    for domain in sorted(by_domain.keys()):
        dom_tasks = by_domain[domain]
        if len(dom_tasks) <= hold_k:
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG,
                f"Domain {domain!r} has only {len(dom_tasks)} tasks; requires > hold_per_domain={hold_k}",
            )
        def _rank_key(t: Mapping[str, Any]) -> tuple[str, str]:
            return (_sha256_bytes(f"{split_seed}:{source_pool_id}:{domain}:{t['task_id']}".encode("utf-8")), str(t["task_id"]))

        if not any(str(t.get("archetype") or "").strip() for t in dom_tasks):
            ranked = sorted(dom_tasks, key=_rank_key)
            selected_hold = sorted(ranked[:hold_k], key=lambda t: str(t["task_id"]))
            selected_train = sorted(ranked[hold_k:], key=lambda t: str(t["task_id"]))
        else:
            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in dom_tasks:
                buckets[str(t.get("archetype") or "").strip()].append(t)
            for items in buckets.values():
                items.sort(key=_rank_key)
            ordered_archs = sorted(
                buckets.keys(),
                key=lambda a: (_sha256_bytes(f"{split_seed}:{source_pool_id}:{domain}:arch:{a}".encode("utf-8")), a),
            )
            hold_raw: list[dict[str, Any]] = []
            while len(hold_raw) < hold_k:
                for arch in ordered_archs:
                    if len(hold_raw) >= hold_k:
                        break
                    if buckets[arch]:
                        hold_raw.append(buckets[arch].pop(0))
            selected_hold = sorted(hold_raw, key=lambda t: str(t["task_id"]))
            selected_train = sorted((t for arch in ordered_archs for t in buckets[arch]), key=lambda t: str(t["task_id"]))
        dev_hold.extend(selected_hold)
        dev_train.extend(selected_train)
        domain_counts_hold[domain] = len(selected_hold)
        domain_counts_train[domain] = len(selected_train)

    # Independent cross-split 0% overlap verification across all 3 identity dimensions.
    train_ids: set[str] = set()
    train_prompts: set[str] = set()
    train_syms: set[str] = set()
    for t in dev_train:
        tid, ph, syms = _extract_task_identities(t)
        train_ids.add(tid)
        train_prompts.add(ph)
        train_syms.update(syms)

    hold_ids: set[str] = set()
    hold_prompts: set[str] = set()
    hold_syms: set[str] = set()
    for t in dev_hold:
        tid, ph, syms = _extract_task_identities(t)
        hold_ids.add(tid)
        hold_prompts.add(ph)
        hold_syms.update(syms)

    overlap_counts = {
        "task_id": len(train_ids & hold_ids),
        "normalized_prompt_sha256": len(train_prompts & hold_prompts),
        "symbol_name": len(train_syms & hold_syms),
    }
    if any(v > 0 for v in overlap_counts.values()):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_OVERLAP_DETECTED,
            f"Cross-split overlap detected between dev_train and dev_hold: {overlap_counts}",
        )

    all_canonical = sorted(
        dev_train + dev_hold,
        key=lambda t: (str(t["domain"]), str(t["task_id"])),
    )
    manifest_body: dict[str, Any] = {
        "schema": SCHEMA_DEV_HOLD_SPLIT,
        "source_pool_id": source_pool_id,
        "dev_train_pool_id": f"{source_pool_id}_TRAIN",
        "dev_hold_pool_id": f"{source_pool_id}_HOLD",
        "seed": split_seed,
        "hold_per_domain": hold_k,
        "n_total": len(all_canonical),
        "n_dev_train": len(dev_train),
        "n_dev_hold": len(dev_hold),
        "domain_counts_train": domain_counts_train,
        "domain_counts_hold": domain_counts_hold,
        "overlap_counts": overlap_counts,
        "overlap_ok": True,
        "source_pool_sha256": _compute_tasks_sha256(all_canonical),
        "dev_train_sha256": _compute_tasks_sha256(dev_train),
        "dev_hold_sha256": _compute_tasks_sha256(dev_hold),
        "dev_hold_task_ids": [str(t["task_id"]) for t in dev_hold],
    }
    manifest_sha256 = _sha256_json(manifest_body)
    manifest = {**manifest_body, "manifest_sha256": manifest_sha256}

    return {
        "dev_train": dev_train,
        "dev_hold": dev_hold,
        "manifest": manifest,
        "manifest_sha256": manifest_sha256,
    }


def verify_split_manifest_seal(manifest: Mapping[str, Any]) -> bool:
    """Verify the SHA-256 integrity seal of a `DEV_HOLD` split manifest."""
    expected = str(manifest.get("manifest_sha256") or "")
    if len(expected) != 64:
        return False
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return _sha256_json(body) == expected


# ---------------------------------------------------------------------------
# Functional Core: Fast-Fail `DEV_HOLD` Gate Evaluation
# ---------------------------------------------------------------------------


def _validate_per_task_entry(
    task_id: str,
    entry: Mapping[str, Any],
    *,
    arm_label: str,
) -> tuple[str, bool, bool]:
    if not isinstance(entry, Mapping):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"{arm_label} entry for task_id={task_id!r} is not a mapping",
        )
    domain = str(entry.get("domain") or "").strip()
    if not domain:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"{arm_label} entry for task_id={task_id!r} is missing non-empty 'domain'",
        )
    if "passed" not in entry or not isinstance(entry["passed"], bool):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"{arm_label} entry for task_id={task_id!r} must contain boolean 'passed'",
        )
    truncated_raw = entry.get("truncated", False)
    if not isinstance(truncated_raw, bool):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"{arm_label} entry for task_id={task_id!r} must have boolean 'truncated'",
        )
    return domain, bool(entry["passed"]), bool(truncated_raw)


def evaluate_dev_hold_gate(
    b0_per_task: Mapping[str, Mapping[str, Any]],
    cand_per_task: Mapping[str, Mapping[str, Any]],
    *,
    pool_id: str,
    min_net_gain: int = DEFAULT_MIN_NET_GAIN,
    min_hard_domain_passes: int = DEFAULT_MIN_HARD_DOMAIN_PASSES,
    max_trunc_rate: float = DEFAULT_MAX_TRUNC_RATE,
) -> dict[str, Any]:
    """Evaluate a candidate arm vs `B0` strictly on `DEV_HOLD` (fail-closed).

    Returns a structured gate receipt containing:
      - `decision`: `DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL.value` or
        `DevHoldDecision.FAST_FAIL_NO_LEARNING.value`
      - `proceed`: boolean (`True` iff decision is `PROCEED_TO_PLACEBO_AND_VAL`)
      - `failure_reasons`: list of `DevHoldFailureReason` values (empty on proceed)
      - paired counts, per-domain breakdown, hard-domain passes, truncation rates,
        and a deterministic `receipt_sha256`.
    """
    validated_pool_id = _require_dev_pool_id(pool_id, context="evaluate_dev_hold_gate")

    if isinstance(min_net_gain, bool):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_PARAM,
            f"min_net_gain must be an integer, got {min_net_gain!r}",
        )
    if isinstance(min_hard_domain_passes, bool) or int(min_hard_domain_passes) < 0:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_PARAM,
            f"min_hard_domain_passes must be an integer >= 0, got {min_hard_domain_passes!r}",
        )
    if isinstance(max_trunc_rate, bool) or not (0.0 <= float(max_trunc_rate) <= 1.0):
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_INVALID_PARAM,
            f"max_trunc_rate must be within [0.0, 1.0], got {max_trunc_rate!r}",
        )

    if not b0_per_task or not cand_per_task:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"Empty per_task map: b0={len(b0_per_task)}, cand={len(cand_per_task)}",
        )

    b0_ids = set(b0_per_task.keys())
    cand_ids = set(cand_per_task.keys())
    if b0_ids != cand_ids:
        missing_in_cand = sorted(b0_ids - cand_ids)
        missing_in_b0 = sorted(cand_ids - b0_ids)
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
            f"Task ID mismatch between B0 and candidate: "
            f"missing_in_cand={missing_in_cand[:10]} (total={len(missing_in_cand)}), "
            f"missing_in_b0={missing_in_b0[:10]} (total={len(missing_in_b0)})",
        )

    task_ids = sorted(b0_ids)
    n_tasks = len(task_ids)

    b0_passed = 0
    cand_passed = 0
    b0_truncated = 0
    cand_truncated = 0
    wins = 0
    losses = 0
    both_pass = 0
    both_fail = 0

    per_domain_acc: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n_tasks": 0,
            "b0_passed": 0,
            "cand_passed": 0,
            "b0_truncated": 0,
            "cand_truncated": 0,
        }
    )

    for tid in task_ids:
        b0_dom, b0_ok, b0_tr = _validate_per_task_entry(tid, b0_per_task[tid], arm_label="b0")
        cand_dom, cand_ok, cand_tr = _validate_per_task_entry(tid, cand_per_task[tid], arm_label="cand")
        if b0_dom != cand_dom:
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
                f"Domain mismatch for task_id={tid!r}: b0={b0_dom!r} != cand={cand_dom!r}",
            )

        if b0_ok:
            b0_passed += 1
        if cand_ok:
            cand_passed += 1
        if b0_tr:
            b0_truncated += 1
        if cand_tr:
            cand_truncated += 1

        if cand_ok and not b0_ok:
            wins += 1
        elif b0_ok and not cand_ok:
            losses += 1
        elif cand_ok and b0_ok:
            both_pass += 1
        else:
            both_fail += 1

        drec = per_domain_acc[b0_dom]
        drec["n_tasks"] += 1
        drec["b0_passed"] += int(b0_ok)
        drec["cand_passed"] += int(cand_ok)
        drec["b0_truncated"] += int(b0_tr)
        drec["cand_truncated"] += int(cand_tr)

    net_gain = cand_passed - b0_passed
    b0_trunc_rate_exact = b0_truncated / float(n_tasks)
    cand_trunc_rate_exact = cand_truncated / float(n_tasks)

    hard_domain_n_tasks = sum(per_domain_acc[d]["n_tasks"] for d in HARD_DOMAINS if d in per_domain_acc)
    hard_domain_b0_passed = sum(per_domain_acc[d]["b0_passed"] for d in HARD_DOMAINS if d in per_domain_acc)
    hard_domain_cand_passed = sum(per_domain_acc[d]["cand_passed"] for d in HARD_DOMAINS if d in per_domain_acc)
    hard_domain_net_gain = hard_domain_cand_passed - hard_domain_b0_passed

    per_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted(per_domain_acc.keys()):
        drec = per_domain_acc[dom]
        per_domain[dom] = {
            "n_tasks": drec["n_tasks"],
            "b0_passed": drec["b0_passed"],
            "cand_passed": drec["cand_passed"],
            "net_gain": drec["cand_passed"] - drec["b0_passed"],
            "b0_truncated": drec["b0_truncated"],
            "cand_truncated": drec["cand_truncated"],
            "is_hard_domain": dom in HARD_DOMAINS,
        }

    failure_reasons: list[DevHoldFailureReason] = []
    if net_gain < int(min_net_gain):
        failure_reasons.append(DevHoldFailureReason.NET_GAIN_BELOW_MIN)
    if hard_domain_cand_passed < int(min_hard_domain_passes):
        failure_reasons.append(DevHoldFailureReason.HARD_DOMAIN_PASSES_BELOW_MIN)
    if cand_trunc_rate_exact > float(max_trunc_rate):
        failure_reasons.append(DevHoldFailureReason.CAND_TRUNCATION_ABOVE_MAX)

    decision = (
        DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL
        if not failure_reasons
        else DevHoldDecision.FAST_FAIL_NO_LEARNING
    )
    match decision:
        case DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL:
            proceed = True
        case DevHoldDecision.FAST_FAIL_NO_LEARNING:
            proceed = False

    receipt_body: dict[str, Any] = {
        "schema": SCHEMA_DEV_HOLD_GATE,
        "pool_id": validated_pool_id,
        "decision": decision.value,
        "proceed": proceed,
        "failure_reasons": [r.value for r in failure_reasons],
        "thresholds": {
            "min_net_gain": int(min_net_gain),
            "min_hard_domain_passes": int(min_hard_domain_passes),
            "max_trunc_rate": float(max_trunc_rate),
            "hard_domains": sorted(HARD_DOMAINS),
        },
        "n_tasks": n_tasks,
        "b0_passed": b0_passed,
        "cand_passed": cand_passed,
        "net_gain": net_gain,
        "paired": {
            "wins": wins,
            "losses": losses,
            "both_pass": both_pass,
            "both_fail": both_fail,
        },
        "b0_truncated_count": b0_truncated,
        "cand_truncated_count": cand_truncated,
        "b0_trunc_rate": round(b0_trunc_rate_exact, 6),
        "cand_trunc_rate": round(cand_trunc_rate_exact, 6),
        "hard_domains": sorted(HARD_DOMAINS),
        "hard_domain_n_tasks": hard_domain_n_tasks,
        "hard_domain_b0_passed": hard_domain_b0_passed,
        "hard_domain_cand_passed": hard_domain_cand_passed,
        "hard_domain_net_gain": hard_domain_net_gain,
        "per_domain": per_domain,
    }
    return {**receipt_body, "receipt_sha256": _sha256_json(receipt_body)}


# ---------------------------------------------------------------------------
# Imperative Shell: File I/O & Thin CLI
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
            f"Missing JSONL file: {path}",
        )
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _load_per_task_receipts(paths: Sequence[Path], *, arm_label: str) -> dict[str, dict[str, Any]]:
    if not paths:
        raise DevHoldError(
            DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
            f"No receipt files supplied for {arm_label}",
        )
    merged: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                f"Missing {arm_label} receipt file: {p}",
            )
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                f"Malformed {arm_label} receipt JSON in {p}",
            )
        per_task = payload.get("per_task") if "per_task" in payload else payload
        if not isinstance(per_task, Mapping):
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                f"Receipt {p} for {arm_label} has non-mapping 'per_task'",
            )
        for tid, row in per_task.items():
            key = str(tid)
            if key in merged:
                raise DevHoldError(
                    DevHoldErrorCode.E_DEV_HOLD_OVERLAP_DETECTED,
                    f"Duplicate task_id={key!r} across {arm_label} receipts ({p})",
                )
            if not isinstance(row, Mapping):
                raise DevHoldError(
                    DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                    f"Malformed task row for {key!r} in {p}",
                )
            merged[key] = dict(row)
    return merged


def cmd_split_dev_pool(args: argparse.Namespace) -> int:
    tasks = _load_jsonl(Path(args.pool_file))
    result = split_dev_pool_stratified(
        tasks,
        hold_per_domain=int(args.hold_per_domain),
        seed=int(args.seed),
    )
    out_dir = Path(args.out_dir)
    _write_jsonl(out_dir / "dev_train.jsonl", result["dev_train"])
    _write_jsonl(out_dir / "dev_hold.jsonl", result["dev_hold"])
    _write_json(out_dir / "dev_hold_split_manifest.json", result["manifest"])
    print(json.dumps(result["manifest"], sort_keys=True))
    return 0


def cmd_evaluate_gate(args: argparse.Namespace) -> int:
    b0_paths = [Path(p) for p in (args.b0_receipt or [])]
    cand_paths = [Path(p) for p in (args.cand_receipt or [])]
    b0_per_task = _load_per_task_receipts(b0_paths, arm_label="b0")
    cand_per_task = _load_per_task_receipts(cand_paths, arm_label="cand")

    if args.split_manifest:
        manifest_path = Path(args.split_manifest)
        if not manifest_path.is_file():
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                f"Missing split manifest: {manifest_path}",
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not verify_split_manifest_seal(manifest):
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_RECEIPT_INVALID,
                f"Split manifest SHA-256 seal verification failed: {manifest_path}",
            )
        expected_ids = set(str(tid) for tid in (manifest.get("dev_hold_task_ids") or []))
        if expected_ids != set(b0_per_task.keys()) or expected_ids != set(cand_per_task.keys()):
            raise DevHoldError(
                DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH,
                f"Evaluated task IDs do not match sealed split manifest ({manifest_path})",
            )

    receipt = evaluate_dev_hold_gate(
        b0_per_task,
        cand_per_task,
        pool_id=str(args.pool_id),
        min_net_gain=int(args.min_net_gain),
        min_hard_domain_passes=int(args.min_hard_domain_passes),
        max_trunc_rate=float(args.max_trunc_rate),
    )
    if args.out:
        _write_json(Path(args.out), receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dev_hold_gate.py",
        description="Deterministic DEV_HOLD stratified split & fast-fail preflight gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split-dev-pool", help="Deterministically split DEV_* pool into dev_train and dev_hold.")
    p_split.add_argument("--pool-file", required=True, help="Path to source DEV_*.jsonl pool file.")
    p_split.add_argument("--out-dir", required=True, help="Output directory for dev_train.jsonl, dev_hold.jsonl, and manifest.")
    p_split.add_argument("--hold-per-domain", type=int, default=DEFAULT_HOLD_PER_DOMAIN)
    p_split.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    p_split.set_defaults(func=cmd_split_dev_pool)

    p_gate = sub.add_parser("evaluate-gate", help="Evaluate candidate vs B0 on DEV_HOLD and emit proceed/fast_fail JSON.")
    p_gate.add_argument("--pool-id", required=True, help="DEV_* pool identifier (non-DEV_* refused fail-closed).")
    p_gate.add_argument(
        "--b0-receipt",
        action="append",
        required=True,
        help="Path to B0 lane receipt JSON (repeatable for vllm + cuda lanes).",
    )
    p_gate.add_argument(
        "--cand-receipt",
        action="append",
        required=True,
        help="Path to candidate lane receipt JSON (repeatable for vllm + cuda lanes).",
    )
    p_gate.add_argument("--split-manifest", default="", help="Optional sealed dev_hold_split_manifest.json to cross-check task IDs.")
    p_gate.add_argument("--min-net-gain", type=int, default=DEFAULT_MIN_NET_GAIN)
    p_gate.add_argument("--min-hard-domain-passes", type=int, default=DEFAULT_MIN_HARD_DOMAIN_PASSES)
    p_gate.add_argument("--max-trunc-rate", type=float, default=DEFAULT_MAX_TRUNC_RATE)
    p_gate.add_argument("--out", default="", help="Optional output path for the gate receipt JSON.")
    p_gate.set_defaults(func=cmd_evaluate_gate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except DevHoldError as exc:
        print(json.dumps({"error_code": exc.code.value, "message": exc.message}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
