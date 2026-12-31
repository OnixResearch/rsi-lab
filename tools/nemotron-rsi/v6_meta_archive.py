"""v6 Meta-RSI Pillar F4: Cross-Epoch DEV-Only MAP-Elites Meta Archive.

Pure Functional Core / Imperative Shell (FCIS) module providing:
  - Immutable `MetaArchiveEntry` value type (`hook_summary <= 600` chars).
  - Pure AST-based `extract_hook_summary(...)` extracting a compact excerpt of
    `select_next_repair_action` (with deterministic fallback for legacy M_0..M_3).
  - Pure MAP-Elites deduplication (`(epoch_id, candidate_sha256)`), bounded archive
    retention (`<= 32` entries preserving top elites + worst regression + recents),
    and strictly aggregate DEV-only prompt block formatting (`format_meta_archive_prompt_block`).
  - Atomic tmp+fsync+replace JSON persistence (`meta_archive.json`, schema
    `"rsi-lab.meta-archive.v1"`).

Zero VAL/lockbox trajectory details and zero host-local paths are ever stored or rendered.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence


META_ARCHIVE_SCHEMA = "rsi-lab.meta-archive.v1"
MAX_META_ARCHIVE_ENTRIES = 32
MAX_HOOK_SUMMARY_CHARS = 600
DEFAULT_META_ARCHIVE_FILENAME = "meta_archive.json"


def _truncate_text(text: str, max_chars: int) -> str:
    cap = max(0, int(max_chars))
    if cap == 0:
        return ""
    cleaned = str(text or "").strip()
    if len(cleaned) <= cap:
        return cleaned
    if cap <= 3:
        return cleaned[:cap]
    return cleaned[: cap - 3].rstrip() + "..."


def _nonneg_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        return default
    return max(0, int(val))


@dataclass(frozen=True)
class MetaArchiveEntry:
    """Strictly aggregate DEV-only record of one evaluated MetaImproverProgram candidate."""

    epoch_id: str
    candidate_sha256: str
    parent_meta_gen: int
    has_select_next: bool
    meta_wins: int
    meta_losses: int
    cand_recovered: int
    parent_recovered: int
    turn0_misses: int
    verdict: str
    runtime_errors: int
    hook_summary: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "epoch_id", str(self.epoch_id).strip())
        object.__setattr__(self, "candidate_sha256", str(self.candidate_sha256).strip())
        object.__setattr__(self, "parent_meta_gen", _nonneg_int(self.parent_meta_gen, 0))
        object.__setattr__(self, "has_select_next", bool(self.has_select_next))
        object.__setattr__(self, "meta_wins", _nonneg_int(self.meta_wins, 0))
        object.__setattr__(self, "meta_losses", _nonneg_int(self.meta_losses, 0))
        object.__setattr__(self, "cand_recovered", _nonneg_int(self.cand_recovered, 0))
        object.__setattr__(self, "parent_recovered", _nonneg_int(self.parent_recovered, 0))
        object.__setattr__(self, "turn0_misses", _nonneg_int(self.turn0_misses, 0))
        object.__setattr__(self, "verdict", str(self.verdict).strip())
        object.__setattr__(
            self,
            "runtime_errors",
            _nonneg_int(self.runtime_errors, 0),
        )
        object.__setattr__(
            self,
            "hook_summary",
            _truncate_text(str(self.hook_summary or ""), MAX_HOOK_SUMMARY_CHARS),
        )

    @property
    def dedup_key(self) -> tuple[str, str]:
        return (self.epoch_id, self.candidate_sha256)

    @property
    def net_gain(self) -> int:
        return self.meta_wins - self.meta_losses

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "candidate_sha256": self.candidate_sha256,
            "parent_meta_gen": self.parent_meta_gen,
            "has_select_next": self.has_select_next,
            "meta_wins": self.meta_wins,
            "meta_losses": self.meta_losses,
            "cand_recovered": self.cand_recovered,
            "parent_recovered": self.parent_recovered,
            "turn0_misses": self.turn0_misses,
            "verdict": self.verdict,
            "runtime_errors": self.runtime_errors,
            "hook_summary": self.hook_summary,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MetaArchiveEntry | None:
        if not isinstance(raw, Mapping):
            return None
        epoch_id = raw.get("epoch_id")
        cand_sha = raw.get("candidate_sha256")
        if not isinstance(epoch_id, str) or not epoch_id.strip():
            return None
        if not isinstance(cand_sha, str) or not cand_sha.strip():
            return None
        int_fields = (
            "parent_meta_gen",
            "meta_wins",
            "meta_losses",
            "cand_recovered",
            "parent_recovered",
            "turn0_misses",
            "runtime_errors",
        )
        parsed_ints: dict[str, int] = {}
        for field in int_fields:
            v = raw.get(field, 0)
            if isinstance(v, bool) or not isinstance(v, int):
                return None
            parsed_ints[field] = max(0, v)
        has_sel = raw.get("has_select_next", False)
        if not isinstance(has_sel, bool):
            return None
        verdict = raw.get("verdict", "")
        hook_summary = raw.get("hook_summary", "")
        if not isinstance(verdict, str) or not isinstance(hook_summary, str):
            return None
        return cls(
            epoch_id=epoch_id,
            candidate_sha256=cand_sha,
            parent_meta_gen=parsed_ints["parent_meta_gen"],
            has_select_next=has_sel,
            meta_wins=parsed_ints["meta_wins"],
            meta_losses=parsed_ints["meta_losses"],
            cand_recovered=parsed_ints["cand_recovered"],
            parent_recovered=parsed_ints["parent_recovered"],
            turn0_misses=parsed_ints["turn0_misses"],
            verdict=verdict,
            runtime_errors=parsed_ints["runtime_errors"],
            hook_summary=hook_summary,
        )


def _extract_func_excerpt(source: str, fn_node: ast.FunctionDef, max_chars: int) -> str:
    lines = source.splitlines()
    start_ln = max(1, int(fn_node.lineno))
    end_ln = min(len(lines), int(fn_node.end_lineno or start_ln))
    fn_lines = lines[start_ln - 1 : end_ln]

    # Strip leading decorative docstring if there are executable statements after it
    if (
        len(fn_node.body) >= 2
        and isinstance(fn_node.body[0], ast.Expr)
        and isinstance(fn_node.body[0].value, ast.Constant)
        and isinstance(fn_node.body[0].value.value, str)
    ):
        doc_start = int(fn_node.body[0].lineno)
        doc_end = int(fn_node.body[0].end_lineno or doc_start)
        rel_start = doc_start - start_ln
        rel_end = doc_end - start_ln
        if 0 < rel_start <= rel_end < len(fn_lines):
            fn_lines = fn_lines[:rel_start] + fn_lines[rel_end + 1 :]

    compact_lines: list[str] = []
    for ln in fn_lines:
        stripped_r = ln.rstrip()
        if not stripped_r and (not compact_lines or not compact_lines[-1]):
            continue
        compact_lines.append(stripped_r)
    return _truncate_text("\n".join(compact_lines), max_chars)


def extract_hook_summary(
    source: str,
    hook_name: str = "select_next_repair_action",
    max_chars: int = MAX_HOOK_SUMMARY_CHARS,
) -> str:
    """Cleanly extract a compact `<= max_chars` excerpt of `hook_name` from Python source."""
    if not source or not source.strip() or max_chars <= 0:
        return ""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return ""

    top_funcs: dict[str, ast.FunctionDef] = {
        stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)
    }
    target = top_funcs.get(hook_name)
    if target is not None:
        return _extract_func_excerpt(source, target, max_chars)

    if hook_name == "select_next_repair_action":
        for fallback_name in ("plan_repair_schedule", "build_repair_feedback"):
            fb_node = top_funcs.get(fallback_name)
            if fb_node is not None:
                return _extract_func_excerpt(source, fb_node, max_chars)
    return ""


def _best_rank_key(entry: MetaArchiveEntry) -> tuple[int, int, int, int, str, str]:
    return (
        entry.meta_wins - entry.meta_losses,
        entry.meta_wins,
        -entry.meta_losses,
        entry.cand_recovered,
        entry.epoch_id,
        entry.candidate_sha256,
    )


def _worst_rank_key(entry: MetaArchiveEntry) -> tuple[int, int, int, int, int, str, str]:
    return (
        entry.meta_losses - entry.meta_wins,
        entry.meta_losses,
        entry.runtime_errors,
        -entry.meta_wins,
        -entry.cand_recovered,
        entry.epoch_id,
        entry.candidate_sha256,
    )


def select_best_archive_entries(
    entries: Sequence[MetaArchiveEntry],
    *,
    max_best: int = 2,
) -> list[MetaArchiveEntry]:
    """Select top `max_best` non-regressing (`meta_wins >= meta_losses`), zero-error elites."""
    cap = max(0, int(max_best))
    if cap == 0:
        return []
    eligible = [
        e for e in entries if e.runtime_errors == 0 and e.meta_wins >= e.meta_losses
    ]
    eligible.sort(key=_best_rank_key, reverse=True)
    return eligible[:cap]


def select_worst_archive_entries(
    entries: Sequence[MetaArchiveEntry],
    *,
    max_worst: int = 1,
) -> list[MetaArchiveEntry]:
    """Select up to `max_worst` worst regressing candidates (`meta_losses > meta_wins`)."""
    cap = max(0, int(max_worst))
    if cap == 0:
        return []
    regressing = [e for e in entries if e.meta_losses > e.meta_wins]
    regressing.sort(key=_worst_rank_key, reverse=True)
    return regressing[:cap]


def deduplicate_and_bound_entries(
    entries: Sequence[MetaArchiveEntry],
    *,
    max_entries: int = MAX_META_ARCHIVE_ENTRIES,
) -> list[MetaArchiveEntry]:
    """Deduplicate by `(epoch_id, candidate_sha256)` (keeping latest) and bound to `<= max_entries`.

    When trimming beyond `max_entries`, preserves top elites and the worst regression
    alongside the most recent entries so cross-epoch MAP-Elites memory never evicts
    its strongest or most cautionary historical candidates.
    """
    cap = max(1, min(MAX_META_ARCHIVE_ENTRIES, int(max_entries)))
    deduped: list[MetaArchiveEntry] = []
    key_to_idx: dict[tuple[str, str], int] = {}
    for entry in entries:
        key = entry.dedup_key
        if key in key_to_idx:
            deduped[key_to_idx[key]] = entry
        else:
            key_to_idx[key] = len(deduped)
            deduped.append(entry)

    if len(deduped) <= cap:
        return deduped

    pinned_keys: set[tuple[str, str]] = set()
    elite_quota = min(4, max(1, cap // 4))
    for e in select_best_archive_entries(deduped, max_best=elite_quota):
        pinned_keys.add(e.dedup_key)
    for e in select_worst_archive_entries(deduped, max_worst=1):
        if len(pinned_keys) < cap:
            pinned_keys.add(e.dedup_key)

    selected_indices: set[int] = {
        idx for idx, e in enumerate(deduped) if e.dedup_key in pinned_keys
    }
    for idx in range(len(deduped) - 1, -1, -1):
        if len(selected_indices) >= cap:
            break
        selected_indices.add(idx)

    return [deduped[idx] for idx in sorted(selected_indices)]


def format_meta_archive_prompt_block(
    entries: Sequence[MetaArchiveEntry],
    *,
    max_best: int = 2,
    max_worst: int = 1,
) -> str:
    """Format a strictly aggregate DEV-only MAP-Elites memory block for `G_t` meta-mutation.

    Shows:
      - Top `max_best` historical zero-error candidates ranked by
        `(meta_wins - meta_losses, meta_wins, -meta_losses, cand_recovered)` + `hook_summary`.
      - Up to `max_worst` worst regressing candidate (`meta_losses > meta_wins`) labeled
        `DO NOT REPEAT THIS REGRESSION` + `hook_summary`.
    Returns `""` when `entries` is empty or yields no displayable rows.
    """
    if not entries:
        return ""
    deduped = deduplicate_and_bound_entries(entries)
    best = select_best_archive_entries(deduped, max_best=max_best)
    worst = select_worst_archive_entries(deduped, max_worst=max_worst)
    if not best and not worst:
        return ""

    lines: list[str] = [
        "Cross-Epoch DEV-Only MAP-Elites Meta Archive (strictly aggregate DEV-Meta history):",
        "Use the top historical mechanisms below as structural building blocks (combine or extend "
        "what recovered misses) and explicitly avoid the regressing patterns.",
    ]

    if best:
        lines.append("\nTop Historical Zero-Error Candidates (build on / recombine these):")
        for rank_idx, entry in enumerate(best, start=1):
            sha_short = entry.candidate_sha256[:12]
            lines.append(
                f"  #{rank_idx} [{entry.epoch_id} | sha={sha_short} | parent=M_{entry.parent_meta_gen} | "
                f"{entry.meta_wins}W:{entry.meta_losses}L (net {entry.net_gain:+d}) | "
                f"recovered={entry.cand_recovered} vs parent={entry.parent_recovered} "
                f"(turn0_misses={entry.turn0_misses}) | select_next={entry.has_select_next} | "
                f"verdict={entry.verdict} | runtime_errors={entry.runtime_errors}]"
            )
            if entry.hook_summary:
                lines.append("```python")
                lines.append(entry.hook_summary)
                lines.append("```")

    if worst:
        lines.append("\nRegressing Historical Candidates:")
        for entry in worst:
            sha_short = entry.candidate_sha256[:12]
            lines.append(
                f"  DO NOT REPEAT THIS REGRESSION: [{entry.epoch_id} | sha={sha_short} | "
                f"parent=M_{entry.parent_meta_gen} | {entry.meta_wins}W:{entry.meta_losses}L "
                f"(net {entry.net_gain:+d}) | recovered={entry.cand_recovered} vs "
                f"parent={entry.parent_recovered} (turn0_misses={entry.turn0_misses}) | "
                f"select_next={entry.has_select_next} | verdict={entry.verdict} | "
                f"runtime_errors={entry.runtime_errors}]"
            )
            if entry.hook_summary:
                lines.append("```python")
                lines.append(entry.hook_summary)
                lines.append("```")

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Imperative Shell: Atomic JSON Persistence (`meta_archive.json`)
# ---------------------------------------------------------------------------


def load_meta_archive(path: Path) -> list[MetaArchiveEntry]:
    """Load `meta_archive.json`; returns `[]` if missing, unreadable, or corrupt."""
    p = Path(path)
    if not p.is_file():
        return []
    try:
        raw_text = p.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(payload, Mapping):
        return []
    if payload.get("schema") != META_ARCHIVE_SCHEMA:
        return []
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        return []

    parsed: list[MetaArchiveEntry] = []
    for item in raw_entries:
        if not isinstance(item, Mapping):
            continue
        entry = MetaArchiveEntry.from_dict(item)
        if entry is not None:
            parsed.append(entry)
    return deduplicate_and_bound_entries(parsed, max_entries=MAX_META_ARCHIVE_ENTRIES)


def save_meta_archive(path: Path, entries: Sequence[MetaArchiveEntry]) -> None:
    """Atomically persist deduplicated & bounded (`<= 32`) archive entries to `path`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    bounded = deduplicate_and_bound_entries(entries, max_entries=MAX_META_ARCHIVE_ENTRIES)
    payload = {
        "schema": META_ARCHIVE_SCHEMA,
        "max_entries": MAX_META_ARCHIVE_ENTRIES,
        "entry_count": len(bounded),
        "entries": [e.to_dict() for e in bounded],
    }
    encoded = json.dumps(payload, indent=2, sort_keys=False) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{p.name}.",
        suffix=".tmp",
        dir=str(p.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, p)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def record_meta_archive_entry(
    path: Path,
    entry: MetaArchiveEntry,
) -> list[MetaArchiveEntry]:
    """Load, append/deduplicate/bound `entry`, save atomically, and return updated archive."""
    existing = load_meta_archive(path)
    updated = deduplicate_and_bound_entries(
        [*existing, entry],
        max_entries=MAX_META_ARCHIVE_ENTRIES,
    )
    save_meta_archive(path, updated)
    return updated
