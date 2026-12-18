#!/usr/bin/env python3
"""Python bridge to `OnixResearch/memory-lab` (`rsi-repair-memory-*`).

Invokes the compiled pure-Rust `memory-lab` binary to perform:
1. Overlap-audited storage of verified `DEV` `noble-ssa/0` failure-to-repair
   patterns (`bug_signature`, `error_code`, `counterexample_pattern`,
   `repair_pattern`) with `0%` DEV/EVAL/LOCKBOX overlap enforcement,
2. Deterministic top-k retrieval under three explicit typed control arms
   (`MemoryArm.ACTIVE`, `MemoryArm.PLACEBO_SHUFFLED`, `MemoryArm.NONE`),
3. Paired 3-arm A/B lift receipts comparing `Active` vs `PlaceboShuffled` vs
   `None` with exact integer one-sided McNemar binomial p-values, zero
   hidden-test leakage enforcement, and SHA-256-sealed `results.json`
   independently verified in Python.

Zero non-stdlib dependencies. Never writes into external repositories.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_RSI_DIR = _THIS_DIR.parent
_DEFAULT_MEMORY_LAB_REPO = Path("/workspace/git/OnixResearch/memory-lab")
_DEFAULT_SEED_DIR = _NEMOTRON_RSI_DIR / "swarm_comm" / "seed_data"

RETRIEVAL_REQUEST_SCHEMA_V1 = "memory-lab.rsi-repair-retrieval-request.v1"
RETRIEVAL_REPORT_SCHEMA_V1 = "memory-lab.rsi-repair-retrieval-report.v1"
AB_INPUT_SCHEMA_V1 = "memory-lab.rsi-repair-ab-input.v1"
AB_RECEIPT_SCHEMA_V1 = "memory-lab.rsi-repair-ab-receipt.v1"
BENCHMARK_REPORT_SCHEMA_V1 = "memory-lab.rsi-repair-memory-benchmark-report.v1"


class MemoryArm(str, Enum):
    """Exhaustive control-arm selector matching Rust `memory_lab::rsi_repair_memory::MemoryArm`."""

    ACTIVE = "active"
    PLACEBO_SHUFFLED = "placebo_shuffled"
    NONE = "none"


class PatternSplit(str, Enum):
    """Exhaustive split taxonomy matching Rust `memory_lab::rsi_repair_memory::PatternSplit`."""

    DEV_BOOTSTRAP = "DEV_BOOTSTRAP"
    DEV_SELF_RECOVERY = "DEV_SELF_RECOVERY"
    DEV_MINED = "DEV_MINED"
    EVAL_SWARM = "EVAL_SWARM"
    EVAL_EDIT = "EVAL_EDIT"
    VAL = "VAL"
    ANCHOR = "ANCHOR"
    LOCKBOX = "LOCKBOX"


class RepairErrorCode(str, Enum):
    """Exhaustive `noble-ssa/0` verifier error codes matching Rust `RepairErrorCode`."""

    E_SSA_PARSE = "E_SSA_PARSE"
    E_SSA_REDEF = "E_SSA_REDEF"
    E_SSA_UNDEF_VAR = "E_SSA_UNDEF_VAR"
    E_SSA_BAD_OP = "E_SSA_BAD_OP"
    E_SSA_MISSING_RET = "E_SSA_MISSING_RET"
    E_SSA_PUBLIC_FAIL = "E_SSA_PUBLIC_FAIL"
    E_SSA_HIDDEN_FAIL = "E_SSA_HIDDEN_FAIL"


class MemoryLabCustodyError(RuntimeError):
    """Raised when `memory-lab` fails closed on overlap, split, or hidden-test leakage."""

    def __init__(self, message: str, result: Any) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class ExclusionBoundary:
    """Held-out EVAL/VAL/ANCHOR/LOCKBOX exclusion set enforcing 0% overlap."""

    fingerprints: tuple[str, ...] = ()
    task_ids: tuple[str, ...] = ()
    families: tuple[str, ...] = ()

    def to_wire_dict(self) -> dict[str, list[str]]:
        return {
            "fingerprints": sorted(set(self.fingerprints)),
            "task_ids": sorted(set(self.task_ids)),
            "families": sorted(set(self.families)),
        }


@dataclass(frozen=True)
class RepairPatternEntry:
    """Verified DEV repair pattern stored in `memory-lab` `RepairPatternStore`."""

    entry_id: str
    source_task_id: str
    split: PatternSplit
    family: str
    content_fingerprint: str
    bug_signature: str
    error_code: RepairErrorCode
    counterexample_pattern: str
    repair_pattern: str
    verified_public_and_hidden: bool = True
    generation_tag: str = "G1"
    alpha_ssa_fingerprint: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "source_task_id": self.source_task_id,
            "split": self.split.value if isinstance(self.split, PatternSplit) else str(self.split),
            "family": self.family,
            "content_fingerprint": self.content_fingerprint,
            "alpha_ssa_fingerprint": self.alpha_ssa_fingerprint,
            "bug_signature": self.bug_signature,
            "error_code": (
                self.error_code.value
                if isinstance(self.error_code, RepairErrorCode)
                else str(self.error_code)
            ),
            "counterexample_pattern": self.counterexample_pattern,
            "repair_pattern": self.repair_pattern,
            "verified_public_and_hidden": bool(self.verified_public_and_hidden),
            "generation_tag": self.generation_tag,
        }


@dataclass(frozen=True)
class RepairQuery:
    """Answer-blind failure query submitted to `memory-lab` retrieval."""

    query_task_id: str
    bug_signature: str
    error_code: RepairErrorCode
    counterexample_pattern: str
    query_fingerprint: str | None = None
    family_hint: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "query_task_id": self.query_task_id,
            "query_fingerprint": self.query_fingerprint,
            "bug_signature": self.bug_signature,
            "error_code": (
                self.error_code.value
                if isinstance(self.error_code, RepairErrorCode)
                else str(self.error_code)
            ),
            "counterexample_pattern": self.counterexample_pattern,
            "family_hint": self.family_hint,
        }


@dataclass(frozen=True)
class ArmTaskOutcome:
    """Single-task outcome under one `MemoryArm`."""

    passed: bool
    public_passed: bool
    hidden_passed: bool
    retrieved_entry_ids: tuple[str, ...] = ()
    memory_context_bytes: int = 0
    hidden_leak_detected: bool = False

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "public_passed": bool(self.public_passed),
            "hidden_passed": bool(self.hidden_passed),
            "retrieved_entry_ids": list(self.retrieved_entry_ids),
            "memory_context_bytes": int(self.memory_context_bytes),
            "hidden_leak_detected": bool(self.hidden_leak_detected),
        }


@dataclass(frozen=True)
class PairedTaskArmOutcomes:
    """Exact 1:1 paired outcomes across Active, PlaceboShuffled, and None for one eval task."""

    task_id: str
    task_fingerprint: str
    active: ArmTaskOutcome
    placebo_shuffled: ArmTaskOutcome
    none: ArmTaskOutcome

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_fingerprint": self.task_fingerprint,
            "active": self.active.to_wire_dict(),
            "placebo_shuffled": self.placebo_shuffled.to_wire_dict(),
            "none": self.none.to_wire_dict(),
        }


@dataclass(frozen=True)
class MemoryRetrievalResult:
    """Structured receipt from `memory-lab rsi-repair-memory-retrieve`."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    receipt_seal_verified: bool
    arm: str
    top_k: int
    shuffle_seed: int
    store_entry_count: int
    store_digest_sha256: str
    exclusions_digest_sha256: str
    receipt_sha256: str
    query_count: int
    total_hits: int
    total_context_bytes: int
    total_self_leak_blocked: int
    error_code: str | None
    detail: str | None
    out_dir: str
    binary_path: str
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    raw_report: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "receipt_seal_verified": self.receipt_seal_verified,
            "arm": self.arm,
            "top_k": self.top_k,
            "shuffle_seed": self.shuffle_seed,
            "store_entry_count": self.store_entry_count,
            "store_digest_sha256": self.store_digest_sha256,
            "exclusions_digest_sha256": self.exclusions_digest_sha256,
            "receipt_sha256": self.receipt_sha256,
            "query_count": self.query_count,
            "total_hits": self.total_hits,
            "total_context_bytes": self.total_context_bytes,
            "total_self_leak_blocked": self.total_self_leak_blocked,
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MemoryAbReceiptResult:
    """Structured receipt from `memory-lab rsi-repair-memory-ab-receipt`."""

    ok: bool
    custody_clean: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    receipt_seal_verified: bool
    experiment_id: str
    generation_tag: str
    eval_split: str
    zero_overlap_verified: bool
    zero_hidden_leak_verified: bool
    store_entry_count: int
    store_digest_sha256: str
    exclusions_digest_sha256: str
    receipt_sha256: str
    eval_task_count: int
    error_code: str | None
    out_dir: str
    binary_path: str
    arms: dict[str, Any] = field(default_factory=dict)
    paired_comparisons: dict[str, Any] = field(default_factory=dict)
    leakage_violations: list[dict[str, Any]] = field(default_factory=list)
    raw_report: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "custody_clean": self.custody_clean,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "receipt_seal_verified": self.receipt_seal_verified,
            "experiment_id": self.experiment_id,
            "generation_tag": self.generation_tag,
            "eval_split": self.eval_split,
            "zero_overlap_verified": self.zero_overlap_verified,
            "zero_hidden_leak_verified": self.zero_hidden_leak_verified,
            "store_entry_count": self.store_entry_count,
            "store_digest_sha256": self.store_digest_sha256,
            "receipt_sha256": self.receipt_sha256,
            "eval_task_count": self.eval_task_count,
            "arms": self.arms,
            "paired_comparisons": self.paired_comparisons,
            "leakage_violations": self.leakage_violations,
        }


@dataclass(frozen=True)
class MemoryBenchmarkResult:
    """Structured receipt from `memory-lab rsi-repair-memory-benchmark`."""

    ok: bool
    returncode: int
    complete_marker_exists: bool
    receipt_seal_verified: bool
    suite_id: str
    all_controls_passed: bool
    store_digest_sha256: str
    receipt_sha256: str
    out_dir: str
    binary_path: str
    raw_report: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_memory_lab_bin(explicit_bin: str | Path | None = None) -> Path:
    """Locate the compiled `memory-lab` binary deterministically."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(Path(explicit_bin))
    env_bin = os.environ.get("MEMORY_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "memory-lab")
        candidates.append(Path(cargo_target) / "debug" / "memory-lab")
    candidates.append(_DEFAULT_MEMORY_LAB_REPO / "target" / "release" / "memory-lab")
    candidates.append(_DEFAULT_MEMORY_LAB_REPO / "target" / "debug" / "memory-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "memory-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "memory-lab")
    which_bin = shutil.which("memory-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `memory-lab` binary. Build it in "
        f"{_DEFAULT_MEMORY_LAB_REPO} via `nix develop -c cargo build --release --locked` "
        "or set MEMORY_LAB_BIN."
    )


def verify_receipt_seal(results_path: Path) -> bool:
    """Independently recompute and verify the trailing SHA-256 `receipt_sha256` seal."""
    raw = results_path.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    expected_sha = parsed.get("receipt_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    marker = f',"receipt_sha256":"{expected_sha}"}}'
    stripped = raw.rstrip("\n")
    if not stripped.endswith(marker):
        return False
    body = stripped[: -len(marker)] + "}"
    actual_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return actual_sha == expected_sha


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _try_alpha_ssa_sha256(ssa_text: str) -> str | None:
    if not ssa_text or "fn " not in ssa_text:
        return None
    if str(_NEMOTRON_RSI_DIR) not in sys.path:
        sys.path.insert(0, str(_NEMOTRON_RSI_DIR))
    try:
        from swarm_comm.noble_ssa_verifier import parse_noble_ssa  # noqa: PLC0415

        return parse_noble_ssa(ssa_text).alpha_normalized_sha256()
    except Exception:
        return None


def build_exclusions_from_files(
    *,
    eval_files: Sequence[str | Path] = (),
    lockbox_files: Sequence[str | Path] = (),
    exclude_families: bool = False,
) -> ExclusionBoundary:
    """Extract held-out task IDs, content fingerprints, and alpha-SSA hashes from EVAL/LOCKBOX files."""
    fps: set[str] = set()
    task_ids: set[str] = set()
    families: set[str] = set()

    def _ingest_record(rec: Mapping[str, Any]) -> None:
        tid = rec.get("id") or rec.get("task_id")
        if isinstance(tid, str) and tid.strip():
            task_ids.add(tid.strip())
        cfp = rec.get("content_fingerprint")
        if isinstance(cfp, str) and len(cfp.strip()) == 64:
            fps.add(cfp.strip().lower())
        ssa = rec.get("initial_ssa")
        if isinstance(ssa, str):
            alpha = _try_alpha_ssa_sha256(ssa)
            if alpha is not None:
                fps.add(alpha)
        if exclude_families:
            fam = rec.get("family")
            if isinstance(fam, str) and fam.strip():
                families.add(fam.strip())

    for path_like in [*eval_files, *lockbox_files]:
        path = Path(path_like)
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        if path.suffix == ".json":
            parsed = json.loads(raw)
            tasks = parsed.get("tasks", []) if isinstance(parsed, dict) else parsed
            for item in tasks:
                if isinstance(item, Mapping):
                    _ingest_record(item)
        else:
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, Mapping):
                    _ingest_record(rec)

    return ExclusionBoundary(
        fingerprints=tuple(sorted(fps)),
        task_ids=tuple(sorted(task_ids)),
        families=tuple(sorted(families)),
    )


_RE_SSA_OP = re.compile(r"i64\.[a-z]+")


def harvest_dev_patterns_from_seed_jsonl(
    dev_jsonl_path: str | Path | None = None,
    *,
    max_entries: int = 64,
    generation_tag: str = "G0*",
) -> list[RepairPatternEntry]:
    """Harvest verified DEV `noble-ssa/0` repair patterns from `dev_bootstrap.jsonl`.

    Extracts only verified (`passed=true` & `hidden_ok=true`) DEV entries and
    strictly strips any hidden-test markers from stored patterns.
    """
    path = Path(dev_jsonl_path) if dev_jsonl_path is not None else (_DEFAULT_SEED_DIR / "dev_bootstrap.jsonl")
    entries: list[RepairPatternEntry] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if len(entries) >= max_entries:
            break
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        split_raw = str(rec.get("split", "DEV_BOOTSTRAP")).upper()
        if not split_raw.startswith("DEV"):
            continue

        messages = rec.get("messages", [])
        diag_obj: dict[str, Any] | None = None
        ce_obj: dict[str, Any] | None = None
        patch_obj: dict[str, Any] | None = None
        verify_obj: dict[str, Any] | None = None
        initial_ssa_text: str | None = None

        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content", ""))
            if role == "user" and "fn " in content and "-> i64 {" in content and initial_ssa_text is None:
                start = content.find("fn ")
                end = content.find("\n}", start)
                if start >= 0 and end > start:
                    initial_ssa_text = content[start : end + 2] + "\n"
            if role != "assistant":
                continue
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            op = parsed.get("op")
            if op == "DIAG":
                diag_obj = parsed
            elif op == "COUNTEREXAMPLE":
                ce_obj = parsed
            elif op == "PATCH_HINT":
                patch_obj = parsed
            elif op == "VERIFY_HASH":
                verify_obj = parsed

        if diag_obj is None or patch_obj is None or verify_obj is None:
            continue
        if not (bool(verify_obj.get("passed")) and bool(verify_obj.get("hidden_ok"))):
            continue

        err_raw = str(diag_obj.get("err", "E_SSA_PUBLIC_FAIL"))
        try:
            err_code = RepairErrorCode(err_raw)
        except ValueError:
            continue

        family = str(rec.get("family", "dev_ssa_family"))
        task_id = str(rec.get("id", f"dev-{len(entries):03d}"))
        cfp = str(rec.get("content_fingerprint", "")).strip().lower()
        if len(cfp) != 64:
            cfp = _sha256_text(f"{task_id}|{family}")
        alpha_fp = _try_alpha_ssa_sha256(initial_ssa_text) if initial_ssa_text else None

        old_expr = str(patch_obj.get("old", "")).strip()
        new_expr = str(patch_obj.get("new", "")).strip()
        action = str(patch_obj.get("action", "replace")).strip()
        ops = sorted(set(_RE_SSA_OP.findall(f"{old_expr} {new_expr} {initial_ssa_text or ''}")))
        cause = str(diag_obj.get("cause", "bv64_mismatch"))
        bug_signature = f"{family} {cause} {' '.join(ops[:6])}".strip()[:480]

        if ce_obj is not None:
            ce_pat = (
                f"{cause} input={ce_obj.get('input', '')} "
                f"expected={ce_obj.get('expected', '')} actual={ce_obj.get('actual', '')}"
            ).strip()[:480]
        else:
            ce_pat = f"{cause} {diag_obj.get('summary', 'public_mismatch')}".strip()[:480]

        repair_pattern = f"{action} {old_expr} -> {new_expr}".strip()[:480]

        entries.append(
            RepairPatternEntry(
                entry_id=f"pat-{task_id}",
                source_task_id=task_id,
                split=PatternSplit(split_raw),
                family=family,
                content_fingerprint=cfp,
                alpha_ssa_fingerprint=alpha_fp,
                bug_signature=bug_signature,
                error_code=err_code,
                counterexample_pattern=ce_pat,
                repair_pattern=repair_pattern,
                verified_public_and_hidden=True,
                generation_tag=generation_tag,
            )
        )

    return entries


def build_eval_queries_from_jsonl(
    eval_jsonl_path: str | Path | None = None,
    *,
    max_queries: int = 40,
) -> list[RepairQuery]:
    """Build answer-blind `RepairQuery` records from `eval_swarm.jsonl` (zero hidden fields)."""
    path = Path(eval_jsonl_path) if eval_jsonl_path is not None else (_DEFAULT_SEED_DIR / "eval_swarm.jsonl")
    queries: list[RepairQuery] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if len(queries) >= max_queries:
            break
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        task_id = str(rec["id"])
        family = str(rec.get("family", "eval_ssa"))
        initial_ssa = str(rec.get("initial_ssa", ""))
        ops = sorted(set(_RE_SSA_OP.findall(initial_ssa)))
        err_raw = str(rec.get("expected_err_code", "E_SSA_PUBLIC_FAIL"))
        try:
            err_code = RepairErrorCode(err_raw)
        except ValueError:
            err_code = RepairErrorCode.E_SSA_PUBLIC_FAIL
        cfp = str(rec.get("content_fingerprint", "")).strip().lower()
        query_fp = cfp if len(cfp) == 64 else None
        bug_signature = f"{family} bv64_mismatch {' '.join(ops[:6])}".strip()[:480]
        ce_pat = f"bv64_mismatch public_vectors={rec.get('public_vectors', [])[:1]}"[:480]
        queries.append(
            RepairQuery(
                query_task_id=task_id,
                query_fingerprint=query_fp,
                bug_signature=bug_signature,
                error_code=err_code,
                counterexample_pattern=ce_pat,
                family_hint=family,
            )
        )
    return queries


def format_retrieved_memory_prompt(
    outcome: Mapping[str, Any],
    *,
    max_bytes: int = 1024,
) -> str:
    """Format a retrieved `memory-lab` outcome into a compact bounded prompt block."""
    arm = str(outcome.get("arm", "none"))
    hits = list(outcome.get("hits", []))
    if arm == MemoryArm.NONE.value or not hits:
        return ""
    lines = [f"[MEMORY_ARM={arm} HITS={len(hits)}]"]
    for hit in hits:
        lines.append(
            f"- {hit['entry_id']} ({hit['error_code']}): sig={hit['bug_signature']} | "
            f"ce={hit['counterexample_pattern']} | fix={hit['repair_pattern']}"
        )
    text = "\n".join(lines)
    encoded = text.encode("utf-8")
    if len(encoded) > max_bytes:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return text


def retrieve_repair_patterns(
    *,
    entries: Sequence[RepairPatternEntry],
    queries: Sequence[RepairQuery],
    arm: MemoryArm,
    exclusions: ExclusionBoundary | None = None,
    top_k: int = 2,
    shuffle_seed: int = 20261203,
    out_dir: str | Path | None = None,
    memory_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> MemoryRetrievalResult:
    """Invoke live `memory-lab rsi-repair-memory-retrieve` and verify its SHA-256 seal."""
    if not isinstance(arm, MemoryArm):
        raise TypeError(f"arm must be a MemoryArm enum member, got {type(arm).__name__}")
    binary = find_memory_lab_bin(memory_lab_bin)
    excl = exclusions if exclusions is not None else ExclusionBoundary()

    payload = {
        "schema": RETRIEVAL_REQUEST_SCHEMA_V1,
        "exclusions": excl.to_wire_dict(),
        "entries": [e.to_wire_dict() for e in entries],
        "arm": arm.value,
        "top_k": int(top_k),
        "shuffle_seed": int(shuffle_seed),
        "queries": [q.to_wire_dict() for q in queries],
    }

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    temp_input_dir = tempfile.TemporaryDirectory(prefix="memory-lab-retrieve-in-")
    try:
        input_path = Path(temp_input_dir.name) / "retrieve_request.json"
        input_path.write_text(
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="memory-lab-retrieve-out-")
            target_out = Path(temp_parent.name) / "run"
        else:
            target_out = Path(out_dir)

        proc = subprocess.run(
            [
                str(binary),
                "rsi-repair-memory-retrieve",
                "--input",
                str(input_path),
                "--out",
                str(target_out),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        report: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            report = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_receipt_seal(results_path)

        verdict = str(report.get("verdict", "ERROR"))
        passed_flag = bool(report.get("passed", False))
        ok = proc.returncode == 0 and passed_flag and verdict == "PASS" and complete_exists and seal_ok

        result = MemoryRetrievalResult(
            ok=ok,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            receipt_seal_verified=seal_ok,
            arm=str(report.get("arm", arm.value)),
            top_k=int(report.get("top_k", top_k)),
            shuffle_seed=int(report.get("shuffle_seed", shuffle_seed)),
            store_entry_count=int(report.get("store_entry_count", 0)),
            store_digest_sha256=str(report.get("store_digest_sha256", "")),
            exclusions_digest_sha256=str(report.get("exclusions_digest_sha256", "")),
            receipt_sha256=str(report.get("receipt_sha256", "")),
            query_count=int(report.get("query_count", 0)),
            total_hits=int(report.get("total_hits", 0)),
            total_context_bytes=int(report.get("total_context_bytes", 0)),
            total_self_leak_blocked=int(report.get("total_self_leak_blocked", 0)),
            error_code=report.get("error_code"),
            detail=report.get("detail"),
            out_dir=str(target_out),
            binary_path=str(binary),
            outcomes=list(report.get("outcomes", [])),
            raw_report=report,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        temp_input_dir.cleanup()
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise MemoryLabCustodyError(
            f"memory-lab retrieval rejected (verdict={result.verdict}, "
            f"error_code={result.error_code}): {result.detail or result.stderr.strip()}",
            result,
        )
    return result


def evaluate_memory_ab_lift(
    *,
    experiment_id: str,
    generation_tag: str,
    eval_split: PatternSplit,
    entries: Sequence[RepairPatternEntry],
    records: Sequence[PairedTaskArmOutcomes],
    exclusions: ExclusionBoundary | None = None,
    out_dir: str | Path | None = None,
    memory_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> MemoryAbReceiptResult:
    """Invoke live `memory-lab rsi-repair-memory-ab-receipt` and verify its SHA-256 seal."""
    if not isinstance(eval_split, PatternSplit):
        raise TypeError(
            f"eval_split must be a PatternSplit enum member, got {type(eval_split).__name__}"
        )
    binary = find_memory_lab_bin(memory_lab_bin)
    excl = exclusions if exclusions is not None else ExclusionBoundary()

    payload = {
        "schema": AB_INPUT_SCHEMA_V1,
        "experiment_id": experiment_id,
        "generation_tag": generation_tag,
        "eval_split": eval_split.value,
        "exclusions": excl.to_wire_dict(),
        "entries": [e.to_wire_dict() for e in entries],
        "records": [r.to_wire_dict() for r in records],
    }

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    temp_input_dir = tempfile.TemporaryDirectory(prefix="memory-lab-ab-in-")
    try:
        input_path = Path(temp_input_dir.name) / "ab_input.json"
        input_path.write_text(
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="memory-lab-ab-out-")
            target_out = Path(temp_parent.name) / "run"
        else:
            target_out = Path(out_dir)

        proc = subprocess.run(
            [
                str(binary),
                "rsi-repair-memory-ab-receipt",
                "--input",
                str(input_path),
                "--out",
                str(target_out),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        report: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            report = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_receipt_seal(results_path)

        verdict = str(report.get("verdict", "ERROR"))
        custody_clean = bool(report.get("custody_clean", False))
        ok = proc.returncode == 0 and custody_clean and complete_exists and seal_ok

        result = MemoryAbReceiptResult(
            ok=ok,
            custody_clean=custody_clean,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            receipt_seal_verified=seal_ok,
            experiment_id=str(report.get("experiment_id", experiment_id)),
            generation_tag=str(report.get("generation_tag", generation_tag)),
            eval_split=str(report.get("eval_split", eval_split.value)),
            zero_overlap_verified=bool(report.get("zero_overlap_verified", False)),
            zero_hidden_leak_verified=bool(report.get("zero_hidden_leak_verified", False)),
            store_entry_count=int(report.get("store_entry_count", 0)),
            store_digest_sha256=str(report.get("store_digest_sha256", "")),
            exclusions_digest_sha256=str(report.get("exclusions_digest_sha256", "")),
            receipt_sha256=str(report.get("receipt_sha256", "")),
            eval_task_count=int(report.get("eval_task_count", 0)),
            error_code=report.get("error_code"),
            out_dir=str(target_out),
            binary_path=str(binary),
            arms=dict(report.get("arms", {})),
            paired_comparisons=dict(report.get("paired_comparisons", {})),
            leakage_violations=list(report.get("leakage_violations", [])),
            raw_report=report,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        temp_input_dir.cleanup()
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise MemoryLabCustodyError(
            f"memory-lab A/B receipt failed closed (verdict={result.verdict}, "
            f"violations={len(result.leakage_violations)}): {result.stderr.strip()}",
            result,
        )
    return result


def run_repair_memory_benchmark(
    *,
    out_dir: str | Path | None = None,
    memory_lab_bin: str | Path | None = None,
    timeout_s: float = 60.0,
) -> MemoryBenchmarkResult:
    """Invoke live `memory-lab rsi-repair-memory-benchmark` and verify its SHA-256 seal."""
    binary = find_memory_lab_bin(memory_lab_bin)
    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    try:
        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="memory-lab-bench-")
            target_out = Path(temp_parent.name) / "run"
        else:
            target_out = Path(out_dir)

        proc = subprocess.run(
            [str(binary), "rsi-repair-memory-benchmark", "--out", str(target_out)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        report: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            report = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_receipt_seal(results_path)

        all_controls_passed = bool(report.get("all_controls_passed", False))
        ok = proc.returncode == 0 and all_controls_passed and complete_exists and seal_ok
        return MemoryBenchmarkResult(
            ok=ok,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            receipt_seal_verified=seal_ok,
            suite_id=str(report.get("suite_id", "")),
            all_controls_passed=all_controls_passed,
            store_digest_sha256=str(report.get("store_digest_sha256", "")),
            receipt_sha256=str(report.get("receipt_sha256", "")),
            out_dir=str(target_out),
            binary_path=str(binary),
            raw_report=report,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run `OnixResearch/memory-lab` RSI failure-pattern memory benchmark & live retrieval."
    )
    parser.add_argument(
        "--verify-nemotron",
        action="store_true",
        help="Run built-in benchmark and 3-arm retrieval on real Nemotron seed_data (dev_bootstrap vs eval_swarm).",
    )
    parser.add_argument("--memory-lab-bin", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_nemotron:
        bench = run_repair_memory_benchmark(memory_lab_bin=args.memory_lab_bin)
        dev_entries = harvest_dev_patterns_from_seed_jsonl()
        eval_queries = build_eval_queries_from_jsonl()
        exclusions = build_exclusions_from_files(
            eval_files=[_DEFAULT_SEED_DIR / "eval_swarm.jsonl"]
        )
        arm_results = {
            arm.value: retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=arm,
                exclusions=exclusions,
                top_k=2,
                memory_lab_bin=args.memory_lab_bin,
            ).to_summary_dict()
            for arm in (MemoryArm.ACTIVE, MemoryArm.PLACEBO_SHUFFLED, MemoryArm.NONE)
        }
        payload = {
            "benchmark": bench.to_summary_dict(),
            "seed_retrieval_by_arm": arm_results,
            "all_passed": bench.ok and all(r["ok"] for r in arm_results.values()),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    bench = run_repair_memory_benchmark(memory_lab_bin=args.memory_lab_bin)
    print(json.dumps(bench.to_summary_dict(), indent=2, sort_keys=True))
    return 0 if bench.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
