"""Phase B1 + B2 (100x RSI): Accumulated DEV-Only Hard-Miss Meta-Bench (`N=24`) & K=4 Axis Planner.

Solves the `M_3` (`18/18` undefeated) meta-evolution bottleneck:
  1. Curates up to `N=24` genuinely hard DEV-only tasks from historical `frontier_dev.jsonl`
     (STRICTLY forbidding any `eval`, `val`, or `lockbox` file reads!) so `M_t -> M_{t+1}`
     evaluation has real statistical power (`+6W:0L` -> `p = 0.0156`).
  2. Plans `K=4` orthogonal evolutionary mutation axes fed directly by live Mneme ALBI
     falsified rules + exact-rational VOI rankings, so parallel tournament candidates explore
     genuinely distinct algorithmic improvements rather than near-duplicates.
  3. Provides a 12-attempt proposer yield circuit-breaker (`should_trip_proposer_circuit_breaker`)
     preventing `ep37`-style 780s low-yield collapses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


FORBIDDEN_BENCH_PATH_TOKENS: tuple[str, ...] = ("eval", "val", "lockbox", "heldout", "anchor")
_FORBIDDEN_BENCH_TASK_ID_RE = re.compile(
    r"(?:^|_)(?:eval|lockbox|heldout|anchor)(?:_|$)|(?:^|_)val_(?!v\d+$)",
    re.I,
)
ALLOWED_NOBLE_MODALITIES: frozenset[str] = frozenset({"noble", "noble_v3"})

EVOLUTIONARY_AXES: tuple[dict[str, str], ...] = (
    {
        "axis_id": "repair_prompt_counterexample",
        "title": "Diagnostic Counterexample Repair Prompting",
        "directive": (
            "Focus mutation on `build_repair_feedback`: parse exact `E_EVAL_WRONG_RETURN` got/expected "
            "deltas and `E_STATIC_*` errors into targeted single-bug hypotheses without changing function "
            "signatures or `/// @pre` contracts."
        ),
    },
    {
        "axis_id": "repair_schedule_annealing",
        "title": "Error-Adaptive Multi-Turn Repair Annealing",
        "directive": (
            "Focus mutation on `plan_repair_schedule`: adapt temperature and mode (`patch` "
            "vs `rewrite_from_spec` — ONLY those two exact mode strings!) by error class and turn index — "
            "use low-temp surgical `patch` for single-bug `E_EVAL_WRONG_RETURN` and higher-temp "
            "`rewrite_from_spec` for `E_STATIC_*`."
        ),
    },
    {
        "axis_id": "sft_and_orpo_weighting",
        "title": "Surprise + Contrastive SFT/ORPO Recipe",
        "directive": (
            "Focus mutation on `select_and_weight_sft` and `plan_training_recipe`: upweight hard "
            "late-turn recoveries (`turn >= 2`) and calibrate `kl_beta` / `train_steps` / `replay_ratio` "
            "strictly within fail-closed bounds to prevent overfitting on small DEV pools."
        ),
    },
    {
        "axis_id": "curriculum_and_warmstart",
        "title": "Mneme-VOI Domain Allocation & Warm-Start Selection",
        "directive": (
            "Focus mutation on `propose_frontier_strategy` and `select_warmstart_parent`: shift domain "
            "allocation toward under-saturated compositional Noble domains with highest Mneme VOI while "
            "guarding against negative transfer on orthogonal domains."
        ),
    },
)


@dataclass(frozen=True)
class MetaAxisDirective:
    candidate_index: int
    axis_id: str
    title: str
    directive: str
    mneme_context: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_multi_axis_meta_directives(
    *,
    k: int = 4,
    mneme_brief: Mapping[str, Any] | None = None,
    epoch_idx: int = 0,
) -> list[MetaAxisDirective]:
    """Generate `k` orthogonal mutation directives grounded in the live Mneme epistemic brief."""
    n = max(1, min(8, int(k)))
    brief_parts: list[str] = []
    if mneme_brief:
        albi = mneme_brief.get("albi_rules") or mneme_brief.get("proposed_rules") or []
        if isinstance(albi, list) and albi:
            brief_parts.append(f"ALBI_rules={len(albi)}")
        voi = mneme_brief.get("voi_top_action") or mneme_brief.get("voi_ranking")
        if voi:
            brief_parts.append(f"VOI={str(voi)[:140]}")
        rep = mneme_brief.get("recent_dev_repair_yield")
        if rep is not None:
            brief_parts.append(f"recent_dev_repair_yield={rep}")
    ctx = "; ".join(brief_parts) if brief_parts else "mneme_brief=none"

    out: list[MetaAxisDirective] = []
    for idx in range(n):
        axis = EVOLUTIONARY_AXES[(idx + int(epoch_idx)) % len(EVOLUTIONARY_AXES)]
        out.append(
            MetaAxisDirective(
                candidate_index=idx,
                axis_id=axis["axis_id"],
                title=axis["title"],
                directive=axis["directive"],
                mneme_context=ctx,
            )
        )
    return out


def curate_dev_hard_miss_bench(
    epoch_dirs: Sequence[Path],
    *,
    max_tasks: int = 24,
    max_per_epoch: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate up to `max_tasks` deduplicated DEV-only Noble tasks across historical epochs.

    STRICT HYGIENE INVARIANT: Reads ONLY `frontier_dev.jsonl` inside each epoch directory.
    Refuses any path containing `eval`, `val`, `lockbox`, or `heldout`.
    """
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_specs: set[str] = set()
    per_domain: dict[str, int] = {}

    # Newest epochs first so the meta-bench tracks the live evolving frontier!
    # Pass 1 per epoch: prioritize proven DEV Turn-0 misses (`is_fix=True` in DEV SFT logs) and
    # enforce <= 1 task per `family_id` so the 24-task bench spans maximum independent families!
    for ep_dir in reversed(list(epoch_dirs)):
        ep_p = Path(ep_dir)
        dev_path = ep_p / "frontier_dev.jsonl"
        resolved_parts = [part.lower() for part in dev_path.resolve().parts]
        if any(tok in part for part in resolved_parts for tok in FORBIDDEN_BENCH_PATH_TOKENS):
            raise RuntimeError(f"E_META_BENCH_FORBIDDEN_PATH: {dev_path}")
        if not dev_path.is_file():
            continue
        proven_miss_tids: set[str] = set()
        for sft_name in ("sft_g_next.jsonl", "sft_frozen.jsonl"):
            sp = ep_p / sft_name
            if sp.is_file():
                for sl in sp.read_text(encoding="utf-8").splitlines():
                    if not sl.strip():
                        continue
                    try:
                        srow = json.loads(sl)
                        if bool(srow.get("is_fix", False)) and srow.get("task_id"):
                            proven_miss_tids.add(str(srow["task_id"]).strip())
                    except (ValueError, TypeError):
                        pass
        ep_rows: list[dict[str, Any]] = []
        for raw in dev_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            row_split = str(row.get("split", "dev")).strip().lower()
            if row_split not in ("dev", "dev_search", "train") or any(tok in row_split for tok in FORBIDDEN_BENCH_PATH_TOKENS):
                raise RuntimeError(f"E_META_BENCH_FORBIDDEN_ROW_SPLIT: {row_split!r}")
            if str(row.get("modality", "noble_v3")).strip().lower() not in ALLOWED_NOBLE_MODALITIES:
                continue
            tid = str(row.get("task_id") or "").strip()
            if _FORBIDDEN_BENCH_TASK_ID_RE.search(tid):
                raise RuntimeError(f"E_META_BENCH_FORBIDDEN_TASK_ID: {tid!r}")
            if tid:
                ep_rows.append(row)
        # Prioritize proven DEV Turn-0 misses first, preserving deterministic order within ties
        ep_rows.sort(key=lambda r: (0 if str(r.get("task_id", "")).strip() in proven_miss_tids else 1))
        taken_ep = 0
        seen_fams_ep: set[str] = set()
        deferred: list[dict[str, Any]] = []
        for row in ep_rows:
            tid = str(row.get("task_id") or "").strip()
            spec_sha = str(row.get("spec_sha256") or hashlib.sha256(str(row.get("prompt", "")).encode("utf-8")).hexdigest()[:16])
            if tid in seen_ids or spec_sha in seen_specs:
                continue
            fam = str(row.get("family_id") or "").strip()
            if fam and fam in seen_fams_ep:
                deferred.append(row)
                continue
            seen_ids.add(tid)
            seen_specs.add(spec_sha)
            if fam:
                seen_fams_ep.add(fam)
            dom = str(row.get("domain") or "unknown")
            per_domain[dom] = per_domain.get(dom, 0) + 1
            selected.append(row)
            taken_ep += 1
            if taken_ep >= int(max_per_epoch) or len(selected) >= int(max_tasks):
                break
        if taken_ep < int(max_per_epoch) and len(selected) < int(max_tasks):
            for row in deferred:
                tid = str(row.get("task_id") or "").strip()
                spec_sha = str(row.get("spec_sha256") or hashlib.sha256(str(row.get("prompt", "")).encode("utf-8")).hexdigest()[:16])
                if tid in seen_ids or spec_sha in seen_specs:
                    continue
                seen_ids.add(tid)
                seen_specs.add(spec_sha)
                dom = str(row.get("domain") or "unknown")
                per_domain[dom] = per_domain.get(dom, 0) + 1
                selected.append(row)
                taken_ep += 1
                if taken_ep >= int(max_per_epoch) or len(selected) >= int(max_tasks):
                    break
        if len(selected) >= int(max_tasks):
            break

    bench_digest = hashlib.sha256(
        json.dumps([r.get("task_id", "") for r in selected], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema": "rsi-lab.dev-hard-miss-meta-bench.v1",
        "source_split": "DEV_ONLY",
        "val_eval_lockbox_overlap": 0,
        "task_count": len(selected),
        "per_domain": dict(sorted(per_domain.items())),
        "bench_sha256": bench_digest,
    }
    return selected, manifest


def should_trip_proposer_circuit_breaker(
    *,
    attempts_done: int,
    verified_count: int,
    probe_window: int = 12,
    min_yield_rate: float = 0.25,
) -> bool:
    """Phase C1: Trip after `probe_window` attempts if verified proposal yield < `min_yield_rate`.

    Prevents `ep37`-style 780s low-yield failures by shifting remaining attempts to high-yield
    classic templates as soon as an overly strict compositional prompt under-yields.
    """
    if int(attempts_done) < int(probe_window) or int(probe_window) <= 0:
        return False
    rate = float(verified_count) / float(max(1, int(attempts_done)))
    return rate < float(min_yield_rate)
