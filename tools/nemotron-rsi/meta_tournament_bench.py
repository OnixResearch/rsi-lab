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
CA_STEP_CACHE_SCHEMA = "rsi-lab.ca-step-cache.v1"
_CA_KEY_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ERR_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_ANON_FN_ID_RE = re.compile(r"\bnoble_ep\d+_[a-zA-Z0-9_]+\b")
_UNIX_PATH_RE = re.compile(r"(?:^|(?<=[\s(\"'=]))/(?:home|tmp|var|nix|usr|etc|opt|workspace|root|Users)/[^\s:,;\"')]+")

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


def _ca_payload_sha256(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_error_code(err_str: str) -> str:
    text = (err_str or "").strip()
    if not text:
        return "E_UNKNOWN"
    head = text.split(":", 1)[0].strip()
    return head if _ERR_CODE_RE.match(head) else "E_UNKNOWN"


def _anonymize_error_snippet(err_str: str, *, max_len: int = 180) -> str:
    compact = " ".join((err_str or "").strip().split())
    if not compact:
        return "E_UNKNOWN"
    compact = _ANON_FN_ID_RE.sub("<noble_fn>", compact)
    compact = _UNIX_PATH_RE.sub("<path>", compact)
    return compact[: max(16, int(max_len))]


def _validate_dev_only_split(raw_split: Any) -> None:
    if raw_split is None:
        return
    s = str(raw_split).strip().lower()
    if not s:
        return
    if s not in ("dev", "dev_search", "train") or any(tok in s for tok in FORBIDDEN_BENCH_PATH_TOKENS):
        raise RuntimeError(f"E_META_DIAG_FORBIDDEN_SPLIT: {raw_split!r}")


def _task_id_of(task: Any) -> str:
    if isinstance(task, Mapping):
        return str(task.get("task_id") or "").strip()
    return str(getattr(task, "task_id", "") or "").strip()


def _default_stable_task_seed(task_id: str) -> int:
    return 2029000000 + int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:6], 16)


def extract_parent_unsolved_diagnostics(
    ca_cache_dir: Path,
    *,
    parent_digest: str,
    max_examples: int = 8,
    tasks: Sequence[Any] | None = None,
    model_id: str | None = None,
    verifier_id: str | None = None,
    decode_cap: int = 8192,
    turn1_temp: float = 0.0,
    turn2_temp: float = 0.35,
    budget_calls: int = 3,
    task_seed_fn: Any = None,
) -> dict[str, Any]:
    """Pure-FCIS DEV-only failure diagnostics from `.ca_meta_step_cache`.

    Scans integrity-verified (`value_sha256`) CA step-cache JSON entries, strictly refusing any
    `lockbox`/`eval`/`val`/`heldout`/`anchor` path, split, or task_id. Identifies
    `meta_parent:{parent_digest[:16]}` entries where `solved == False` (supporting both
    self-describing cache entries and deterministic key reconstruction when `tasks` + `model_id`
    + `verifier_id` are supplied for legacy entries) and cross-references cached
    `meta_turn0_base` `err0` strings for those `task_id`s.
    """
    root = Path(ca_cache_dir)
    resolved_parts = [part.lower() for part in root.resolve().parts]
    if any(tok in part for part in resolved_parts for tok in FORBIDDEN_BENCH_PATH_TOKENS):
        raise RuntimeError(f"E_META_DIAG_FORBIDDEN_PATH: {root}")

    p_digest = str(parent_digest or "").strip()
    parent_tag = f"meta_parent:{p_digest[:16]}" if p_digest else ""
    empty = {
        "source_split": "DEV_ONLY",
        "parent_tag": parent_tag,
        "unsolved_task_ids": [],
        "solved_task_ids": [],
        "error_histogram": {},
        "top_error_samples": [],
        "entries_scanned": 0,
        "tamper_rejects": 0,
    }
    if not p_digest or not root.is_dir():
        return empty

    verified_by_key: dict[str, dict[str, Any]] = {}
    turn0_err_by_tid: dict[str, str] = {}
    solved_set: set[str] = set()
    unsolved_set: set[str] = set()
    entries_scanned = 0
    tamper_rejects = 0

    for entry_path in sorted(root.rglob("*.json")):
        if not entry_path.is_file():
            continue
        entries_scanned += 1
        try:
            doc = json.loads(entry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            tamper_rejects += 1
            continue
        if (
            not isinstance(doc, dict)
            or doc.get("schema") != CA_STEP_CACHE_SCHEMA
            or not isinstance(doc.get("value"), dict)
        ):
            tamper_rejects += 1
            continue
        key = str(doc.get("key") or "")
        if not _CA_KEY_HEX_RE.match(key) or key != entry_path.stem:
            tamper_rejects += 1
            continue
        val = doc["value"]
        expected_sha = str(doc.get("value_sha256") or "")
        if expected_sha != _ca_payload_sha256(val):
            tamper_rejects += 1
            continue

        # Strictly fail closed on any non-DEV split or forbidden task_id!
        _validate_dev_only_split(doc.get("split"))
        _validate_dev_only_split(val.get("split"))
        tid = str(val.get("task_id") or doc.get("task_id") or "").strip()
        if tid and _FORBIDDEN_BENCH_TASK_ID_RE.search(tid):
            raise RuntimeError(f"E_META_DIAG_FORBIDDEN_TASK_ID: {tid!r}")

        verified_by_key[key] = val

        adapter_id = str(val.get("adapter_id") or doc.get("adapter_id") or "").strip()
        if adapter_id == "meta_turn0_base" or (not adapter_id and "ok0" in val and "err0" in val):
            if tid:
                turn0_err_by_tid[tid] = str(val.get("err0") or "").strip()
        elif adapter_id == parent_tag:
            val_sha = str(val.get("adapter_sha256") or doc.get("adapter_sha256") or "").strip()
            if val_sha and len(p_digest) >= 16 and not (val_sha == p_digest or val_sha.startswith(p_digest[:16])):
                continue
            if tid and "solved" in val:
                if bool(val["solved"]):
                    solved_set.add(tid)
                else:
                    unsolved_set.add(tid)
                    if val.get("err0") and tid not in turn0_err_by_tid:
                        turn0_err_by_tid[tid] = str(val.get("err0") or "").strip()

    # Optional legacy key-reconstruction path: unlocks pre-v3 `.ca_meta_step_cache` entries whose
    # `value` payload did not yet embed `adapter_id` / `task_id` metadata.
    if tasks and model_id and verifier_id:
        import ca_step_cache as csc

        seed_fn = task_seed_fn or _default_stable_task_seed
        b_calls = max(1, int(budget_calls))
        for task in tasks:
            tid = _task_id_of(task)
            if not tid:
                continue
            if _FORBIDDEN_BENCH_TASK_ID_RE.search(tid):
                raise RuntimeError(f"E_META_DIAG_FORBIDDEN_TASK_ID: {tid!r}")
            if callable(getattr(task, "format_prompt", None)):
                prompt = str(task.format_prompt())
            elif isinstance(task, Mapping):
                prompt = str(task.get("prompt") or "")
            else:
                continue
            t0_seed = int(seed_fn(tid))
            rep_base_seed = t0_seed + 1000
            t0_key = csc.canonical_eval_cache_key(
                model_id=str(model_id),
                adapter_id="meta_turn0_base",
                adapter_sha256=str(model_id),
                task_id=tid,
                prompt_text=prompt,
                decode_cap=int(decode_cap),
                temperature=0.0,
                seed=t0_seed,
                verifier_id=str(verifier_id),
                extra_salt="turn0",
                split="dev",
            )
            t0_val = verified_by_key.get(t0_key)
            if t0_val is None or bool(t0_val.get("ok0", False)):
                continue
            err0 = str(t0_val.get("err0") or "").strip()
            g0_text = str(t0_val.get("g0_code_fenced") or "")
            turn0_err_by_tid.setdefault(tid, err0)
            t0_state_sha = hashlib.sha256(f"{g0_text}\x00{err0}".encode("utf-8")).hexdigest()[:16]
            p_key = csc.canonical_eval_cache_key(
                model_id=str(model_id),
                adapter_id=parent_tag,
                adapter_sha256=p_digest,
                task_id=tid,
                prompt_text=prompt,
                decode_cap=int(decode_cap),
                temperature=float(turn1_temp),
                seed=rep_base_seed,
                verifier_id=str(verifier_id),
                extra_salt=f"b={b_calls}:t2={float(turn2_temp):.3f}:t0={t0_state_sha}",
                split="dev",
            )
            p_val = verified_by_key.get(p_key)
            if p_val is not None and "solved" in p_val:
                if bool(p_val["solved"]):
                    solved_set.add(tid)
                else:
                    unsolved_set.add(tid)

    # Guarantee disjoint solved vs unsolved sets deterministically.
    unsolved_set.difference_update(solved_set)
    unsolved_task_ids = sorted(unsolved_set)
    solved_task_ids = sorted(solved_set)
    compiled_unsolved_task_ids = [
        tid for tid in unsolved_task_ids if _extract_error_code(turn0_err_by_tid.get(tid, "")).startswith("E_EVAL_")
    ]

    raw_hist: dict[str, int] = {}
    snippets_by_code: dict[str, list[str]] = {}
    for tid in unsolved_task_ids:
        err_raw = turn0_err_by_tid.get(tid, "")
        code = _extract_error_code(err_raw)
        raw_hist[code] = raw_hist.get(code, 0) + 1
        snip = _anonymize_error_snippet(err_raw)
        bucket = snippets_by_code.setdefault(code, [])
        if snip not in bucket:
            bucket.append(snip)

    ordered_codes = sorted(raw_hist.keys(), key=lambda c: (-raw_hist[c], c))
    error_histogram = {c: raw_hist[c] for c in ordered_codes}

    # Round-robin across error codes (highest frequency first) so every failure class is represented.
    cap_ex = max(0, int(max_examples))
    top_error_samples: list[dict[str, Any]] = []
    if cap_ex > 0 and ordered_codes:
        round_idx = 0
        while len(top_error_samples) < cap_ex:
            added_any = False
            for code in ordered_codes:
                snips = snippets_by_code.get(code) or []
                if round_idx < len(snips):
                    top_error_samples.append(
                        {
                            "error_code": code,
                            "count": int(error_histogram[code]),
                            "snippet": snips[round_idx],
                        }
                    )
                    added_any = True
                    if len(top_error_samples) >= cap_ex:
                        break
            if not added_any:
                break
            round_idx += 1

    return {
        "source_split": "DEV_ONLY",
        "parent_tag": parent_tag,
        "unsolved_task_ids": unsolved_task_ids,
        "compiled_unsolved_task_ids": compiled_unsolved_task_ids,
        "solved_task_ids": solved_task_ids,
        "error_histogram": error_histogram,
        "top_error_samples": top_error_samples,
        "entries_scanned": entries_scanned,
        "tamper_rejects": tamper_rejects,
    }


def select_failure_targeted_screen_tasks(
    all_dev_tasks: Sequence[Any],
    *,
    unsolved_task_ids: Sequence[str] | set[str] | frozenset[str],
    max_tasks: int = 4,
    solved_task_ids: Sequence[str] | set[str] | frozenset[str] = (),
    compiled_unsolved_task_ids: Sequence[str] | set[str] | frozenset[str] = (),
    stratified_discriminative: bool = False,
) -> list[Any]:
    """Deterministically select DEV meta-screening tasks.

    - Legacy (`stratified_discriminative=False`): prioritizes DEV tasks where `M_parent`
      is known to fail (`unsolved_task_ids`), preserving deterministic input order.
    - `v5.1` (`stratified_discriminative=True`): builds a balanced discriminative screen
      combining up to `cap // 2` `M_parent`-solved DEV tasks (to immediately catch & kill
      any `M_cand` regression with `losses > 0`) plus remaining slots from `M_parent`
      unsolved DEV tasks prioritizing compiled `E_EVAL_*` near-misses (`compiled_unsolved_task_ids`)
      over static/parse failures. All selected tasks are strictly DEV-only and excluded
      from the disjoint `N=24` gating bench via `screen_task_ids`.
    """
    cap = max(0, int(max_tasks))
    if cap == 0 or not all_dev_tasks:
        return []
    unsolved_set = {str(t).strip() for t in unsolved_task_ids if str(t).strip()}
    solved_set = {str(t).strip() for t in solved_task_ids if str(t).strip()}
    compiled_unsolved_set = {str(t).strip() for t in compiled_unsolved_task_ids if str(t).strip()}

    deduped: list[tuple[str, Any]] = []
    seen_ids: set[str] = set()
    for task in all_dev_tasks:
        tid = _task_id_of(task)
        if tid:
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
        deduped.append((tid, task))

    if stratified_discriminative and (solved_set or compiled_unsolved_set):
        solved_bucket = [t for tid, t in deduped if tid and tid in solved_set]
        compiled_unsolved_bucket = [
            t for tid, t in deduped if tid and tid in compiled_unsolved_set and tid not in solved_set
        ]
        other_unsolved_bucket = [
            t
            for tid, t in deduped
            if tid and tid in unsolved_set and tid not in solved_set and tid not in compiled_unsolved_set
        ]
        fallback_bucket = [
            t for tid, t in deduped if not (tid and (tid in solved_set or tid in unsolved_set))
        ]
        # Reserve >= 50% of M_parent-solved tasks for the disjoint N=24 gating bench (Vault Note 221)
        want_solved = (
            min(cap // 2, max(1, len(solved_bucket) // 2))
            if len(solved_bucket) >= 2
            else 0
        )
        picked_solved = solved_bucket[:want_solved]
        rem = cap - len(picked_solved)
        picked_unsolved = (compiled_unsolved_bucket + other_unsolved_bucket + fallback_bucket + solved_bucket[want_solved:])[:rem]
        return picked_solved + picked_unsolved

    prioritized: list[Any] = []
    fallback: list[Any] = []
    for tid, task in deduped:
        if tid and tid in unsolved_set:
            prioritized.append(task)
        else:
            fallback.append(task)
    return (prioritized + fallback)[:cap]
