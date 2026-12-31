"""Shift-Left Verifier & Proposal Engineer (`100x RSI v3 / v4 — Shift-Left Edition`).

Functional Core / Imperative Shell (`AGENTS.md §8`) module providing:
  1. `resolve_proposal_max_tokens`: cures `E_PROP_NO_RUST_BLOCK` `<think>` exhaustion via
     clamped `RSI_PROPOSE_MAX_TOKENS` or `RSI_100X_V3=1` compact default (`3072`).
  2. `ThreadSafeNobleVerifierPool` + `run_fastvc_guard_if_available`: persistent thread-safe
     pool of `NobleEvalStreamClient` workers (`queue.Queue`) with automatic broken-pipe
     respawn, `eval-json` subprocess fallback, and optional `<50ms` `guard_nssa_fastvc`
     shift-left static pre-check.
  3. Pure-FCIS Pre-Expansion Goldilocks Triage Planner (`build_pre_expansion_probe_plan` and
     `select_post_triage_families`): domain-diverse 2-variant DEV-only triage BEFORE expanding
     full 22-variant `(DEV + EVAL + ANCHOR)` splits.
  4. `100x RSI v4` Frontier & Search Accelerators (pure FCIS):
     - V1: `resolve_target_noble_verified` + `should_stop_propose_loop` (pure-Noble `12`-family
       propose early-stop guard immune to Python-family inflation).
     - V2: `evaluate_post_triage_goldilocks_gate` (fail-fast `STOP_DEV_DEAD_FRONTIER` gate).
     - V4: `triage_turn0_cache_key` / `build_triage_turn0_cache` / `lookup_triage_turn0_hit`
       (causally isolated DEV-only greedy Turn-0 reuse cache), `resolve_search_endpoints`
       (guaranteed dual-Spark endpoint deduplication + env fallback), and
       `resolve_meta_repair_min_gen` (symmetric `M_3` activation under v4).
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import compositional_skill_lib as csl  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
from noble_eval_batch import DEFAULT_NOBLE_BIN, NobleEvalStreamClient  # noqa: E402


PROPOSE_MAX_TOKENS_MIN = 1024
PROPOSE_MAX_TOKENS_MAX = 8192
DEFAULT_PROPOSE_MAX_TOKENS_V3 = 3072
DEFAULT_PROPOSE_MAX_TOKENS_V5 = 4096
DEFAULT_PROPOSE_MAX_TOKENS_LEGACY = 8192

TARGET_NOBLE_VERIFIED_MIN = 3
TARGET_NOBLE_VERIFIED_MAX = 24
DEFAULT_TARGET_NOBLE_VERIFIED = 12

DEFAULT_META_REPAIR_MIN_GEN_V4 = 3
DEFAULT_META_REPAIR_MIN_GEN_LEGACY = 4

_FORBIDDEN_TRIAGE_SUBSTRINGS = ("lockbox", "heldout", "held_out")
_FORBIDDEN_TRIAGE_TOKEN_RE = re.compile(r"^(?:eval|val|lockbox|anchor|heldout)\d*$")
_TASK_ID_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+|(?<=[a-z0-9])(?=[A-Z])")
_ALLOWED_TRIAGE_SPLITS = frozenset({"dev", "dev_only", "triage", "triage_dev", "train"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class EvalMode(str, Enum):
    """Execution mode recorded in `ThreadSafeNobleVerifierPool.eval_one` metadata."""

    STREAM = "stream"
    SUBPROCESS = "subprocess"
    FASTVC_REJECT = "fastvc_reject"


class PostTriageGateDecision(str, Enum):
    """Decision returned by `evaluate_post_triage_goldilocks_gate`."""

    RUN_SEARCH = "RUN_SEARCH"
    STOP_DEV_DEAD_FRONTIER = "STOP_DEV_DEAD_FRONTIER"


# ---------------------------------------------------------------------------
# Functional Core (pure, deterministic, zero I/O)
# ---------------------------------------------------------------------------


def resolve_proposal_max_tokens(
    default_v3: int = DEFAULT_PROPOSE_MAX_TOKENS_V3,
    default_legacy: int = DEFAULT_PROPOSE_MAX_TOKENS_LEGACY,
    *,
    default_v5: int = DEFAULT_PROPOSE_MAX_TOKENS_V5,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve proposer decode token cap for `100x RSI v3 / v4 / v5`.

    Priority:
      1. `RSI_PROPOSE_MAX_TOKENS` if set to a valid integer, clamped to `[1024, 8192]`.
      2. `default_v5` (4096) when `RSI_100X_V5=1` (cures complex Noble proposal truncation).
      3. `default_v3` (3072) when `RSI_100X_V3=1` or `RSI_100X_V4=1` (cures `<think>` exhaustion).
      4. `default_legacy` (8192) otherwise.
    """
    source_env = os.environ if env is None else env
    raw_override = str(source_env.get("RSI_PROPOSE_MAX_TOKENS", "")).strip()
    if raw_override:
        try:
            parsed = int(raw_override)
            return max(PROPOSE_MAX_TOKENS_MIN, min(PROPOSE_MAX_TOKENS_MAX, parsed))
        except ValueError:
            pass
    if (
        str(source_env.get("RSI_100X_V5", "0")).strip() == "1"
        or str(source_env.get("RSI_100X_V6", "0")).strip() == "1"
    ):
        return max(PROPOSE_MAX_TOKENS_MIN, min(PROPOSE_MAX_TOKENS_MAX, int(default_v5)))
    if (
        str(source_env.get("RSI_100X_V3", "0")).strip() == "1"
        or str(source_env.get("RSI_100X_V4", "0")).strip() == "1"
    ):
        return max(PROPOSE_MAX_TOKENS_MIN, min(PROPOSE_MAX_TOKENS_MAX, int(default_v3)))
    return max(PROPOSE_MAX_TOKENS_MIN, min(PROPOSE_MAX_TOKENS_MAX, int(default_legacy)))


def build_noble_eval_request(
    source: str,
    fn_name: str,
    *,
    require_ct: bool = False,
    require_pre_count: int = 1,
    cases: Sequence[Mapping[str, Any]] = (),
    require_post_count: int = 0,
    max_nssa_stmts: int = 512,
) -> dict[str, Any]:
    """Construct the canonical `noble-rust-to-nssa` `EvalJsonRequest` payload."""
    req: dict[str, Any] = {
        "source": str(source),
        "fn_name": str(fn_name),
        "require_ct": bool(require_ct),
        "require_pre_count": max(0, int(require_pre_count)),
        "require_post_count": max(0, int(require_post_count)),
        "max_nssa_stmts": max(1, int(max_nssa_stmts)),
        "cases": [dict(c) for c in cases],
    }
    if require_ct:
        req["max_nssa_branches"] = 0
    return req


def format_noble_eval_outcome(resp: Mapping[str, Any]) -> tuple[bool, str]:
    """Parse a `noble-rust-to-nssa` JSON response into `(ok, error_str)`."""
    if bool(resp.get("ok", False)):
        return True, "OK"
    code = str(resp.get("error_code") or "E_NOBLE_FAIL")
    detail = str(resp.get("first_failure") or resp.get("error_message") or "")[:140]
    return False, f"{code}:{detail}"


def parse_fastvc_guard_report(report: Mapping[str, Any]) -> tuple[bool, str]:
    """Pure parser for `noble.guard-nssa.v1` static precheck reports."""
    top_ok = bool(report.get("ok", False))
    fastvc_obj = report.get("fastvc")
    fastvc_ok = True
    if isinstance(fastvc_obj, Mapping) and "ok" in fastvc_obj:
        fastvc_ok = bool(fastvc_obj.get("ok", False))

    if top_ok and fastvc_ok:
        return True, "OK"

    diags: list[Mapping[str, Any]] = []
    raw_top = report.get("diagnostics")
    if isinstance(raw_top, list):
        diags.extend(d for d in raw_top if isinstance(d, Mapping))
    if isinstance(fastvc_obj, Mapping):
        raw_fv = fastvc_obj.get("diagnostics")
        if isinstance(raw_fv, list):
            diags.extend(d for d in raw_fv if isinstance(d, Mapping))

    if diags:
        first = diags[0]
        code = str(first.get("code") or "E_FASTVC")
        msg = str(first.get("message") or "").strip()
        return False, f"E_FASTVC_REJECT:{code}:{msg}"[:180]
    return False, "E_FASTVC_REJECT:guard_nssa_failed"


def _order_domain_diverse_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically interleave rows round-robin across distinct domains."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    dom_order: list[str] = []
    for row in rows:
        dom = str(row.get("domain") or "unknown").strip() or "unknown"
        if dom not in buckets:
            buckets[dom] = []
            dom_order.append(dom)
        buckets[dom].append(dict(row))

    ordered: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for dom in dom_order:
            if idx < len(buckets[dom]):
                ordered.append(buckets[dom][idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def build_pre_expansion_probe_plan(
    novel_rows: Sequence[Mapping[str, Any]],
    *,
    max_probe_families: int = 12,
    probe_variants_per_family: int = 2,
    max_select: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically order up to `max_probe_families` novel Noble families (domain-diverse)
    for cheap DEV-only probing BEFORE compiling full `(DEV + EVAL + ANCHOR)` family splits.

    Filters out non-Noble modalities, explicitly non-expandable rows (empty `ref_code_source`),
    and duplicate `family_id` entries while preserving deterministic arrival order within each
    domain and interleaving round-robin across domains.
    """
    probe_limit = int(max_probe_families)
    if probe_limit <= 0 or not novel_rows:
        return []

    variants_n = max(1, int(probe_variants_per_family))
    select_target = max(1, int(max_select))

    eligible: list[dict[str, Any]] = []
    seen_families: set[str] = set()
    for raw_idx, row in enumerate(novel_rows):
        modality = str(row.get("modality", "noble_v3")).strip().lower()
        if modality not in ("noble_v3", "noble"):
            continue
        if "ref_code_source" in row or "ref_code" in row:
            ref_src = str(row.get("ref_code_source") or row.get("ref_code") or "").strip()
            if not ref_src:
                continue
        fam_id = str(row.get("family_id") or row.get("task_id") or f"noble_fam_{raw_idx:03d}").strip()
        if not fam_id or fam_id in seen_families:
            continue
        seen_families.add(fam_id)
        normalized = dict(row)
        normalized["family_id"] = fam_id
        normalized["task_id"] = str(row.get("task_id") or fam_id).strip()
        normalized["domain"] = str(row.get("domain") or "unknown").strip() or "unknown"
        normalized["modality"] = "noble_v3"
        eligible.append(normalized)

    diverse = _order_domain_diverse_rows(eligible)[:probe_limit]
    plan: list[dict[str, Any]] = []
    for probe_idx, item in enumerate(diverse):
        plan.append(
            {
                "probe_index": probe_idx,
                "family_id": item["family_id"],
                "task_id": item["task_id"],
                "domain": item["domain"],
                "modality": "noble_v3",
                "probe_variants": variants_n,
                "probe_split": "DEV_ONLY",
                "max_select_target": select_target,
                "row": item,
            }
        )
    return plan


def select_post_triage_families(
    probe_records: Sequence[Mapping[str, Any]],
    *,
    max_select: int = 3,
    target_rate: float = 0.40,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank DEV-probed families via `compositional_skill_lib.rank_goldilocks_families` and emit
    structured triage telemetry (`probed_count`, `goldilocks_hits_count`, `saturated_dropped`,
    `dead_dropped`, `selected_family_ids`).
    """
    want = max(1, int(max_select))
    if not probe_records:
        return [], {
            "schema": "rsi-lab.pre-expansion-triage.v1",
            "probed_count": 0,
            "goldilocks_hits_count": 0,
            "saturated_dropped": 0,
            "dead_dropped": 0,
            "goldilocks_dropped": 0,
            "selected_count": 0,
            "max_select": want,
            "selected_family_ids": [],
        }

    normalized_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(probe_records):
        item = dict(rec)
        item["probe_index"] = int(rec.get("probe_index", idx))
        if not item.get("family_id"):
            item["family_id"] = str(item.get("task_id") or f"probe_{item['probe_index']:03d}")
        normalized_records.append(item)

    selected = csl.rank_goldilocks_families(
        normalized_records,
        max_select=want,
        target_rate=target_rate,
    )
    selected_indices = {int(r["probe_index"]) for r in selected}
    selected_family_ids = [str(r.get("family_id") or f"probe_{r['probe_index']:03d}") for r in selected]

    goldilocks_hits_count = 0
    saturated_dropped = 0
    dead_dropped = 0
    goldilocks_dropped = 0

    for rec in normalized_records:
        total = max(1, int(rec.get("probe_total", 1)))
        hits = max(0, min(total, int(rec.get("turn0_hits", 0))))
        p_idx = int(rec["probe_index"])
        is_goldilocks = 0 < hits < total
        is_saturated = hits >= total
        is_dead = hits == 0

        if is_goldilocks:
            goldilocks_hits_count += 1

        if p_idx not in selected_indices:
            if is_saturated:
                saturated_dropped += 1
            elif is_dead:
                dead_dropped += 1
            elif is_goldilocks:
                goldilocks_dropped += 1

    telemetry: dict[str, Any] = {
        "schema": "rsi-lab.pre-expansion-triage.v1",
        "probed_count": len(normalized_records),
        "goldilocks_hits_count": goldilocks_hits_count,
        "saturated_dropped": saturated_dropped,
        "dead_dropped": dead_dropped,
        "goldilocks_dropped": goldilocks_dropped,
        "selected_count": len(selected),
        "max_select": want,
        "selected_family_ids": selected_family_ids,
    }
    return selected, telemetry


# ---------------------------------------------------------------------------
# 100x RSI v4 Pure-FCIS Frontier & Search Accelerators (Tracks V1, V2, V4)
# ---------------------------------------------------------------------------


def resolve_target_noble_verified(
    *,
    v4_enabled: bool,
    env_val: str | None = None,
    default_legacy: int = DEFAULT_TARGET_NOBLE_VERIFIED,
) -> int:
    """Resolve target verified Noble family count for the propose loop (`Track V1`).

    Reads `env_val` if provided (else `os.environ.get("RSI_TARGET_NOBLE_VERIFIED")`),
    clamped strictly to `[3, 24]`. Defaults to `12` under v4 or `default_legacy`
    (clamped to `[3, 24]`) when unset or invalid.
    """
    raw = (
        str(os.environ.get("RSI_TARGET_NOBLE_VERIFIED", "")).strip()
        if env_val is None
        else str(env_val).strip()
    )
    if raw:
        try:
            parsed = int(raw)
            return max(TARGET_NOBLE_VERIFIED_MIN, min(TARGET_NOBLE_VERIFIED_MAX, parsed))
        except ValueError:
            pass
    fallback = DEFAULT_TARGET_NOBLE_VERIFIED if v4_enabled else int(default_legacy)
    return max(TARGET_NOBLE_VERIFIED_MIN, min(TARGET_NOBLE_VERIFIED_MAX, fallback))


def should_stop_propose_loop(
    verified_rows: Sequence[Mapping[str, Any]],
    *,
    target_noble: int,
    target_total: int,
    multidomain: bool,
    v4_enabled: bool = False,
) -> bool:
    """Decide whether the frontier propose loop has reached its verified quota (`Track V1`).

    - When `v4_enabled` or `not multidomain`: return `True` ONLY when the pure-Noble count
      (`modality == "noble_v3"`, defaulting missing modality to `"noble_v3"`) reaches
      `target_noble`. Python families can never trigger premature early-stop!
    - When `not v4_enabled and multidomain`: preserve exact legacy behavior
      (`len(verified_rows) >= target_total`).
    """
    if v4_enabled or not multidomain:
        noble_count = sum(
            1
            for r in verified_rows
            if str(r.get("modality", "noble_v3") or "noble_v3") == "noble_v3"
        )
        return noble_count >= int(target_noble)
    return len(verified_rows) >= int(target_total)


def evaluate_post_triage_goldilocks_gate(
    goldilocks_summary: Mapping[str, Any] | None,
    *,
    min_goldilocks_hits: int = 1,
    min_total_compile_ok: int = 2,
    allow_dead_search: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Fail-fast post-triage dead-frontier gate (`Track V2`).

    Inspects the DEV-only `goldilocks_prefilter_summary` emitted by triage and returns
    `(decision, details)` where `decision` is `"RUN_SEARCH"` or `"STOP_DEV_DEAD_FRONTIER"`.
    """
    min_gold = int(min_goldilocks_hits)
    min_comp = int(min_total_compile_ok)
    triage_enabled = bool(
        isinstance(goldilocks_summary, Mapping) and goldilocks_summary.get("enabled", False)
    )
    probes = (
        list(goldilocks_summary.get("probes") or [])
        if isinstance(goldilocks_summary, Mapping)
        else []
    )
    gold_hits = (
        int(goldilocks_summary.get("goldilocks_hits_count", 0))
        if isinstance(goldilocks_summary, Mapping)
        else 0
    )
    total_compile_ok = sum(
        int(p.get("compile_ok_count", 0))
        for p in probes
        if isinstance(p, Mapping)
    )

    if allow_dead_search or not goldilocks_summary or not triage_enabled:
        decision = PostTriageGateDecision.RUN_SEARCH.value
        return decision, {
            "decision": decision,
            "reason": "gate_bypassed_or_disabled",
            "allow_dead_search": bool(allow_dead_search),
            "triage_enabled": triage_enabled,
            "goldilocks_hits_count": gold_hits,
            "total_compile_ok": total_compile_ok,
            "probed_families": len(probes),
            "min_goldilocks_hits": min_gold,
            "min_total_compile_ok": min_comp,
        }

    gold_ok = gold_hits >= min_gold
    comp_ok = total_compile_ok >= min_comp
    if gold_ok or comp_ok:
        if gold_ok and comp_ok:
            reason = "goldilocks_and_compile_viable"
        elif gold_ok:
            reason = "goldilocks_hits_viable"
        else:
            reason = "compile_ok_viable"
        decision = PostTriageGateDecision.RUN_SEARCH.value
        return decision, {
            "decision": decision,
            "reason": reason,
            "allow_dead_search": False,
            "triage_enabled": True,
            "goldilocks_hits_count": gold_hits,
            "total_compile_ok": total_compile_ok,
            "probed_families": len(probes),
            "min_goldilocks_hits": min_gold,
            "min_total_compile_ok": min_comp,
        }

    decision = PostTriageGateDecision.STOP_DEV_DEAD_FRONTIER.value
    return decision, {
        "decision": decision,
        "reason": "zero_goldilocks_and_low_compile",
        "allow_dead_search": False,
        "triage_enabled": True,
        "goldilocks_hits_count": gold_hits,
        "total_compile_ok": total_compile_ok,
        "probed_families": len(probes),
        "min_goldilocks_hits": min_gold,
        "min_total_compile_ok": min_comp,
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _normalize_temperature(temperature: float) -> float:
    temp_q = round(float(temperature), 4)
    return 0.0 if temp_q == 0.0 else temp_q


def _is_forbidden_triage_task_id(task_id: str) -> bool:
    """Return True if `task_id` is empty or denotes a non-DEV split (`eval`/`val`/`lockbox`/`anchor`)."""
    tid = str(task_id or "").strip()
    if not tid:
        return True
    low = tid.lower()
    if any(sub in low for sub in _FORBIDDEN_TRIAGE_SUBSTRINGS):
        return True
    tokens = [tok.lower() for tok in _TASK_ID_SPLIT_RE.split(tid) if tok]
    return any(_FORBIDDEN_TRIAGE_TOKEN_RE.match(tok) is not None for tok in tokens)


def _is_forbidden_triage_split(split: Any) -> bool:
    """Return True when an explicit `split` tag is present and not a DEV/triage split."""
    if split is None:
        return False
    norm = str(split).strip().lower()
    if not norm:
        return False
    return norm not in _ALLOWED_TRIAGE_SPLITS


def _triage_turn0_cache_key_from_prompt_sha(
    *,
    task_id: str,
    model_name: str,
    prompt_sha256: str,
    seed: int,
    temperature: float,
) -> str:
    payload = json.dumps(
        [
            str(task_id),
            str(model_name),
            str(prompt_sha256),
            int(seed),
            _normalize_temperature(temperature),
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def triage_turn0_cache_key(
    *,
    task_id: str,
    model_name: str,
    prompt_text: str,
    seed: int,
    temperature: float,
) -> str:
    """Canonical SHA-256 key over `(task_id, model_name, prompt_sha256, seed, round(temperature, 4))`."""
    return _triage_turn0_cache_key_from_prompt_sha(
        task_id=str(task_id),
        model_name=str(model_name),
        prompt_sha256=_sha256_text(prompt_text),
        seed=int(seed),
        temperature=float(temperature),
    )


def build_triage_turn0_cache(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build a causally safe DEV-only greedy Turn-0 reuse cache from S2 triage records (`Track V4`).

    Fails closed by skipping any record that:
      - has an empty or non-DEV (`eval`/`val`/`lockbox`/`anchor`/`heldout`) `task_id` or `split`,
      - has missing `model_name`, missing prompt/hash, non-integer `seed`, or non-zero `temperature`,
      - or has a conflicting `prompt_sha256` vs `prompt_text`.
    """
    cache: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        task_id = str(rec.get("task_id") or "").strip()
        model_name = str(rec.get("model_name") or "").strip()
        if not task_id or not model_name:
            continue
        if _is_forbidden_triage_task_id(task_id):
            continue
        if _is_forbidden_triage_split(rec.get("split")):
            continue

        try:
            temp_q = _normalize_temperature(float(rec.get("temperature", 0.0)))
            seed_int = int(rec["seed"])
        except (KeyError, TypeError, ValueError):
            continue
        if temp_q != 0.0:
            continue

        has_prompt_text = "prompt_text" in rec or "prompt" in rec
        prompt_text_val = rec.get("prompt_text") if "prompt_text" in rec else rec.get("prompt")
        explicit_sha = str(rec.get("prompt_sha256") or "").strip().lower()
        if has_prompt_text and prompt_text_val is not None:
            computed_sha = _sha256_text(str(prompt_text_val))
            if explicit_sha and explicit_sha != computed_sha:
                continue
            prompt_sha256 = computed_sha
        elif _SHA256_HEX_RE.match(explicit_sha):
            prompt_sha256 = explicit_sha
        else:
            continue

        raw_text_val = rec.get("raw_text") if "raw_text" in rec else rec.get("text", "")
        key = _triage_turn0_cache_key_from_prompt_sha(
            task_id=task_id,
            model_name=model_name,
            prompt_sha256=prompt_sha256,
            seed=seed_int,
            temperature=0.0,
        )
        entry: dict[str, Any] = {
            "ok0": bool(rec.get("ok0", False)),
            "err0": str(rec.get("err0", "")),
            "raw_text": str("" if raw_text_val is None else raw_text_val),
            "model_name": model_name,
            "task_id": task_id,
            "seed": seed_int,
            "prompt_sha256": prompt_sha256,
        }
        if "cases_passed" in rec and rec["cases_passed"] is not None:
            try:
                entry["cases_passed"] = max(0, int(rec["cases_passed"]))
            except (TypeError, ValueError):
                pass
        if "cases_total" in rec and rec["cases_total"] is not None:
            try:
                entry["cases_total"] = max(0, int(rec["cases_total"]))
            except (TypeError, ValueError):
                pass
        cache[key] = entry
    return cache


def lookup_triage_turn0_hit(
    cache: Mapping[str, Mapping[str, Any]],
    *,
    task_id: str,
    model_name: str,
    prompt_text: str,
    seed: int,
    temperature: float,
) -> dict[str, Any] | None:
    """Return a cached DEV Turn-0 entry ONLY on exact `(task_id, model_name, prompt_sha256, seed, temp==0.0)` match.

    Guarantees causal isolation:
      - Refuses non-greedy (`temperature != 0.0`) lookups.
      - Refuses non-DEV (`eval`/`val`/`lockbox`/`anchor`/`heldout`) `task_id`s even if present in `cache`.
      - Refuses adapter/model mismatches (e.g. `G0_raw` triage hit NEVER leaks into a `G2`-routed `G_next` arm).
    """
    if not cache:
        return None
    if _normalize_temperature(temperature) != 0.0:
        return None

    tid = str(task_id or "").strip()
    mname = str(model_name or "").strip()
    if not tid or not mname or _is_forbidden_triage_task_id(tid):
        return None

    seed_int = int(seed)
    prompt_sha256 = _sha256_text(prompt_text)
    key = _triage_turn0_cache_key_from_prompt_sha(
        task_id=tid,
        model_name=mname,
        prompt_sha256=prompt_sha256,
        seed=seed_int,
        temperature=0.0,
    )
    entry = cache.get(key)
    if not isinstance(entry, Mapping):
        return None

    try:
        entry_seed = int(entry.get("seed"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if (
        str(entry.get("task_id", "")) != tid
        or str(entry.get("model_name", "")) != mname
        or str(entry.get("prompt_sha256", "")) != prompt_sha256
        or entry_seed != seed_int
    ):
        return None

    out: dict[str, Any] = {
        "ok0": bool(entry.get("ok0", False)),
        "err0": str(entry.get("err0", "")),
        "raw_text": str(entry.get("raw_text", "")),
        "model_name": mname,
        "task_id": tid,
        "seed": seed_int,
        "prompt_sha256": prompt_sha256,
    }
    if "cases_passed" in entry and entry["cases_passed"] is not None:
        try:
            out["cases_passed"] = max(0, int(entry["cases_passed"]))
        except (TypeError, ValueError):
            pass
    if "cases_total" in entry and entry["cases_total"] is not None:
        try:
            out["cases_total"] = max(0, int(entry["cases_total"]))
        except (TypeError, ValueError):
            pass
    return out


def resolve_search_endpoints(
    primary_endpoint: str,
    run_config: Mapping[str, Any] | None = None,
    *,
    env_peer_endpoint: str | None = None,
) -> list[str]:
    """Resolve and deduplicate `[primary, peer]` dual-Spark search endpoints (`Track V4`).

    Checks `run_config["peer_endpoint"]` (when `run_config.get("peer_host")` is present)
    and falls back to `env_peer_endpoint` (or `os.environ.get("RSI_PEER_ENDPOINT")`) when
    `run_config` lacks a distinct peer endpoint.
    """
    endpoints: list[str] = []
    seen_norm: set[str] = set()

    def _add(raw_ep: Any) -> bool:
        ep = str(raw_ep or "").strip()
        if not ep:
            return False
        norm = ep.rstrip("/")
        if norm in seen_norm:
            return False
        seen_norm.add(norm)
        endpoints.append(ep)
        return True

    _add(primary_endpoint)

    peer_added = False
    if isinstance(run_config, Mapping) and str(run_config.get("peer_host") or "").strip():
        peer_added = _add(run_config.get("peer_endpoint"))

    if not peer_added:
        fallback_peer = (
            os.environ.get("RSI_PEER_ENDPOINT", "")
            if env_peer_endpoint is None
            else env_peer_endpoint
        )
        _add(fallback_peer)

    return endpoints


def resolve_meta_repair_min_gen(
    *,
    v4_enabled: bool,
    env_val: str | None = None,
) -> int:
    """Resolve minimum meta-generation required to activate live `plan_repair_schedule` (`Track V4`).

    - Returns `int(env_val)` (or `os.environ["RSI_META_REPAIR_MIN_GEN"]` when `env_val is None`)
      if it parses as a strictly positive integer (`> 0`).
    - Otherwise returns `3` when `v4_enabled=True` (activating undefeated `M_3` symmetrically on
      both `G_next` and `frozen_G0`), else `4` (preserving `v1`/`v2`/`v3` exact parity).
    """
    raw = (
        str(os.environ.get("RSI_META_REPAIR_MIN_GEN", "")).strip()
        if env_val is None
        else str(env_val).strip()
    )
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_META_REPAIR_MIN_GEN_V4 if v4_enabled else DEFAULT_META_REPAIR_MIN_GEN_LEGACY


# ---------------------------------------------------------------------------
# Imperative Shell (subprocess / persistent worker pool / fastvc precheck)
# ---------------------------------------------------------------------------


def run_fastvc_guard_if_available(
    nssa_text: str,
    *,
    fastvc: bool = True,
    label: str | None = None,
    ca_bin: str | None = None,
    timeout_secs: float = 15.0,
) -> dict[str, Any]:
    """Run `<50ms` shift-left `noble_ca_bridge.guard_nssa_fastvc` when available.

    Fails gracefully (`available=False, ok=True, skipped=True`) if the `rsi-noble-ca` or
    `noble` binary is absent or `nssa_text` is empty so caller pipelines never break on
    hosts without the optional CA/guard toolchain.
    """
    if not str(nssa_text or "").strip():
        return {
            "available": False,
            "ok": True,
            "skipped": True,
            "reason": "empty_nssa",
            "error": "",
            "report": None,
            "elapsed_ms": 0.0,
        }

    resolved_bin = ca_bin or nca.discover_rsi_noble_ca_bin()
    if not resolved_bin or not Path(resolved_bin).is_file():
        return {
            "available": False,
            "ok": True,
            "skipped": True,
            "reason": "ca_bin_missing",
            "error": "",
            "report": None,
            "elapsed_ms": 0.0,
        }

    t0 = time.perf_counter()
    try:
        report = nca.guard_nssa_fastvc(
            nssa_text,
            fastvc=fastvc,
            label=label,
            ca_bin=resolved_bin,
            timeout_secs=timeout_secs,
        )
    except nca.NobleCaBridgeError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "available": False,
            "ok": True,
            "skipped": True,
            "reason": exc.code,
            "error": exc.message[:180],
            "report": None,
            "elapsed_ms": elapsed_ms,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "available": False,
            "ok": True,
            "skipped": True,
            "reason": "exec_unavailable",
            "error": str(exc)[:180],
            "report": None,
            "elapsed_ms": elapsed_ms,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok, err_str = parse_fastvc_guard_report(report)
    return {
        "available": True,
        "ok": ok,
        "skipped": False,
        "reason": "checked",
        "error": "" if ok else err_str,
        "report": report,
        "elapsed_ms": elapsed_ms,
    }


class ThreadSafeNobleVerifierPool:
    """Thread-safe pool of persistent `NobleEvalStreamClient` workers.

    Features:
      - Bounded `queue.Queue` of up to `max_workers` (default `4`) persistent `--stream` workers.
      - Automatic single worker respawn on broken pipe / unexpected stream closure.
      - Automatic fail-safe fallback to `subprocess.run([noble_bin, "eval-json"])` if `--stream`
        fails to start or fails after respawn.
      - Optional shift-left `guard_nssa_fastvc` pre-check when `nssa_text` is provided.
    """

    def __init__(
        self,
        noble_bin: Path | str = DEFAULT_NOBLE_BIN,
        *,
        max_workers: int = 4,
        subprocess_timeout_secs: float = 12.0,
        ca_bin: str | None = None,
        stream_client_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self._noble_bin = Path(noble_bin)
        self._max_workers = max(1, int(max_workers))
        self._subprocess_timeout_secs = max(1.0, float(subprocess_timeout_secs))
        self._ca_bin = ca_bin
        self._stream_client_factory = stream_client_factory or NobleEvalStreamClient

        self._pool: queue.Queue[Any] = queue.Queue(maxsize=self._max_workers)
        self._slots = threading.Semaphore(self._max_workers)
        self._lock = threading.Lock()
        self._live_workers: set[Any] = set()
        self._closed = False

        self._stream_calls = 0
        self._subprocess_fallbacks = 0
        self._respawns = 0
        self._fastvc_rejects = 0

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_workers": self._max_workers,
                "live_workers": len(self._live_workers),
                "idle_workers": self._pool.qsize(),
                "stream_calls": self._stream_calls,
                "subprocess_fallbacks": self._subprocess_fallbacks,
                "respawns": self._respawns,
                "fastvc_rejects": self._fastvc_rejects,
            }

    def __enter__(self) -> "ThreadSafeNobleVerifierPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _spawn_worker(self) -> Any:
        client = self._stream_client_factory(self._noble_bin)
        entered = client.__enter__()
        with self._lock:
            if self._closed:
                # Pool closed while spawning; tear down immediately.
                entered.__exit__(None, None, None)
                raise RuntimeError("E_VERIFIER_POOL_CLOSED: pool closed during worker spawn")
            self._live_workers.add(entered)
        return entered

    def _destroy_worker(self, worker: Any) -> None:
        with self._lock:
            self._live_workers.discard(worker)
        try:
            worker.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass

    def _return_worker(self, worker: Any) -> None:
        should_destroy = False
        with self._lock:
            if self._closed:
                should_destroy = True
            else:
                try:
                    self._pool.put_nowait(worker)
                except queue.Full:
                    should_destroy = True
        if should_destroy:
            self._destroy_worker(worker)

    def _eval_via_subprocess(
        self,
        req: Mapping[str, Any],
        *,
        fallback_reason: str,
        t0: float,
    ) -> tuple[bool, str, dict[str, Any]]:
        with self._lock:
            self._subprocess_fallbacks += 1
        try:
            cp = subprocess.run(
                [str(self._noble_bin), "eval-json"],
                input=json.dumps(req, separators=(",", ":")),
                capture_output=True,
                text=True,
                timeout=self._subprocess_timeout_secs,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (
                False,
                f"E_PROP_COMPILER_ERR:{exc}",
                {
                    "mode": EvalMode.SUBPROCESS.value,
                    "fallback_reason": fallback_reason[:160],
                    "respawned": False,
                    "response": None,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        raw_out = (cp.stdout or "").strip()
        if not raw_out.startswith("{"):
            return (
                False,
                f"E_PROP_NON_JSON:{(cp.stderr or raw_out)[:160]}",
                {
                    "mode": EvalMode.SUBPROCESS.value,
                    "fallback_reason": fallback_reason[:160],
                    "respawned": False,
                    "response": None,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        try:
            resp = json.loads(raw_out)
        except json.JSONDecodeError:
            return (
                False,
                "E_PROP_BAD_COMPILER_JSON",
                {
                    "mode": EvalMode.SUBPROCESS.value,
                    "fallback_reason": fallback_reason[:160],
                    "respawned": False,
                    "response": None,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        ok, err_str = format_noble_eval_outcome(resp)
        return (
            ok,
            err_str,
            {
                "mode": EvalMode.SUBPROCESS.value,
                "fallback_reason": fallback_reason[:160],
                "respawned": False,
                "response": resp,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    def eval_one(
        self,
        source: str,
        fn_name: str,
        *,
        require_ct: bool = False,
        require_pre_count: int = 1,
        cases: Sequence[Mapping[str, Any]] = (),
        require_post_count: int = 0,
        max_nssa_stmts: int = 512,
        nssa_text: str | None = None,
        run_fastvc: bool | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Evaluate one Noble Rust-subset candidate using a pooled `--stream` worker.

        Returns `(ok, error_str, meta)` where `meta["mode"]` is one of:
          - `"stream"`: evaluated by a persistent `NobleEvalStreamClient` worker.
          - `"subprocess"`: evaluated via `eval-json` subprocess fallback.
          - `"fastvc_reject"`: rejected early by `<50ms` `guard_nssa_fastvc` precheck.
        """
        t0 = time.perf_counter()
        if nssa_text is not None and run_fastvc is not False:
            guard = run_fastvc_guard_if_available(
                nssa_text,
                fastvc=True,
                label=f"{fn_name}.nssa",
                ca_bin=self._ca_bin,
            )
            if guard["available"] and not guard["ok"]:
                with self._lock:
                    self._fastvc_rejects += 1
                return (
                    False,
                    str(guard["error"]),
                    {
                        "mode": EvalMode.FASTVC_REJECT.value,
                        "fastvc": guard,
                        "respawned": False,
                        "response": None,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    },
                )

        req = build_noble_eval_request(
            source,
            fn_name,
            require_ct=require_ct,
            require_pre_count=require_pre_count,
            cases=cases,
            require_post_count=require_post_count,
            max_nssa_stmts=max_nssa_stmts,
        )

        self._slots.acquire()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("E_VERIFIER_POOL_CLOSED: ThreadSafeNobleVerifierPool is closed")

            worker: Any = None
            try:
                worker = self._pool.get_nowait()
            except queue.Empty:
                try:
                    worker = self._spawn_worker()
                except (OSError, RuntimeError, ValueError) as exc:
                    return self._eval_via_subprocess(req, fallback_reason=f"spawn_failed:{exc}", t0=t0)

            try:
                resp = worker.eval_one(req)
                self._return_worker(worker)
                with self._lock:
                    self._stream_calls += 1
                ok, err_str = format_noble_eval_outcome(resp)
                return (
                    ok,
                    err_str,
                    {
                        "mode": EvalMode.STREAM.value,
                        "respawned": False,
                        "response": resp,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    },
                )
            except (BrokenPipeError, OSError, RuntimeError, ValueError) as first_exc:
                self._destroy_worker(worker)
                respawned_worker: Any = None
                try:
                    respawned_worker = self._spawn_worker()
                    with self._lock:
                        self._respawns += 1
                    resp = respawned_worker.eval_one(req)
                    self._return_worker(respawned_worker)
                    with self._lock:
                        self._stream_calls += 1
                    ok, err_str = format_noble_eval_outcome(resp)
                    return (
                        ok,
                        err_str,
                        {
                            "mode": EvalMode.STREAM.value,
                            "respawned": True,
                            "respawn_reason": str(first_exc)[:160],
                            "response": resp,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        },
                    )
                except (BrokenPipeError, OSError, RuntimeError, ValueError) as second_exc:
                    if respawned_worker is not None:
                        self._destroy_worker(respawned_worker)
                    return self._eval_via_subprocess(
                        req,
                        fallback_reason=f"stream_failed_after_respawn:{second_exc}",
                        t0=t0,
                    )
        finally:
            self._slots.release()

    def close(self) -> None:
        """Idempotently close and terminate all persistent `--stream` workers."""
        with self._lock:
            self._closed = True
            workers = list(self._live_workers)
            self._live_workers.clear()
            while True:
                try:
                    workers.append(self._pool.get_nowait())
                except queue.Empty:
                    break
        seen_ids: set[int] = set()
        for worker in workers:
            wid = id(worker)
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
            try:
                worker.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass


__all__ = [
    "DEFAULT_META_REPAIR_MIN_GEN_LEGACY",
    "DEFAULT_META_REPAIR_MIN_GEN_V4",
    "DEFAULT_PROPOSE_MAX_TOKENS_LEGACY",
    "DEFAULT_PROPOSE_MAX_TOKENS_V3",
    "DEFAULT_TARGET_NOBLE_VERIFIED",
    "EvalMode",
    "PROPOSE_MAX_TOKENS_MAX",
    "PROPOSE_MAX_TOKENS_MIN",
    "PostTriageGateDecision",
    "TARGET_NOBLE_VERIFIED_MAX",
    "TARGET_NOBLE_VERIFIED_MIN",
    "ThreadSafeNobleVerifierPool",
    "build_noble_eval_request",
    "build_pre_expansion_probe_plan",
    "build_triage_turn0_cache",
    "evaluate_post_triage_goldilocks_gate",
    "format_noble_eval_outcome",
    "lookup_triage_turn0_hit",
    "parse_fastvc_guard_report",
    "resolve_meta_repair_min_gen",
    "resolve_proposal_max_tokens",
    "resolve_search_endpoints",
    "resolve_target_noble_verified",
    "run_fastvc_guard_if_available",
    "select_post_triage_families",
    "should_stop_propose_loop",
    "triage_turn0_cache_key",
]
