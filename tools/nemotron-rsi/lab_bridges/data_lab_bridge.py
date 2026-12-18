#!/usr/bin/env python3
"""Python bridge to `OnixResearch/data-lab` (`curate-noble-ssa-nwsp` & `audit-multigen-lineage`).

Invokes the compiled pure-Rust `data-lab` binary to perform:
1. Structural alpha-normalized `noble-ssa/0` fingerprinting (`%p0/%p1`, `%v0/%v1`)
   and within-split / within-generation deduplication accounting,
2. Fail-closed `NWSP-1` wire-frame byte & schema hygiene checks (`json_256` <=256 B
   and strict `u1_64` <=64 B) plus secret/path/IP/`<think>`/markdown firewalls,
3. Multi-channel `0%` DEV / EVAL / ANCHOR / LOCKBOX overlap enforcement (failing
   closed with non-zero exit, absent `COMPLETE` marker, and exact violating IDs
   & fingerprints on any leak),
4. Multi-generation autonomous self-distillation lineage & contamination auditing
   (`G0* -> G1 -> G2 -> ...` vs `DEV_GUARD` / `EVAL_CONFIRM` / `LOCKBOX`):
   alpha-normalized SSA duplicates, cross-generation overlap, family imbalance
   (`> 50%` / `max_family_share_bps`), `teacher_calls != 0` contamination, and
   `0%` held-out leakage fail-closed,
5. Deterministic SHA-256-sealed manifest emission (`curation_manifest.json` /
   `lineage_manifest.json`) and independent Python-side seal verification.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_RSI_DIR = _THIS_DIR.parent
_DEFAULT_DATA_LAB_REPO = Path("/workspace/git/OnixResearch/data-lab")
_DEFAULT_SEED_DIR = _NEMOTRON_RSI_DIR / "swarm_comm" / "seed_data"


class DataLabCustodyError(RuntimeError):
    """Raised when `data-lab` fails closed on overlap or NWSP-1 hygiene violations."""

    def __init__(self, message: str, result: DataLabCurationResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class DataLabCurationResult:
    """Structured receipt from a `data-lab curate-noble-ssa-nwsp` execution."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    corpus_id: str
    total_records: int
    cross_split_overlap_count: int
    nwsp_hygiene_violation_count: int
    corpus_fingerprint_sha256: str
    manifest_sha256: str
    manifest_seal_verified: bool
    out_dir: str
    binary_path: str
    manifest: dict[str, Any] = field(default_factory=dict)
    overlap_violations: list[dict[str, Any]] = field(default_factory=list)
    nwsp_violations: list[dict[str, Any]] = field(default_factory=list)
    within_split_ssa_duplicates: list[dict[str, Any]] = field(default_factory=list)
    split_summaries: list[dict[str, Any]] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "corpus_id": self.corpus_id,
            "total_records": self.total_records,
            "cross_split_overlap_count": self.cross_split_overlap_count,
            "nwsp_hygiene_violation_count": self.nwsp_hygiene_violation_count,
            "corpus_fingerprint_sha256": self.corpus_fingerprint_sha256,
            "manifest_sha256": self.manifest_sha256,
            "manifest_seal_verified": self.manifest_seal_verified,
            "split_summaries": self.split_summaries,
            "overlap_violations": self.overlap_violations,
            "nwsp_violations": self.nwsp_violations,
        }


def find_data_lab_bin(explicit_bin: str | Path | None = None) -> Path:
    """Locate the compiled `data-lab` binary deterministically."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(Path(explicit_bin))
    env_bin = os.environ.get("DATA_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "data-lab")
        candidates.append(Path(cargo_target) / "debug" / "data-lab")
    candidates.append(_DEFAULT_DATA_LAB_REPO / "target" / "release" / "data-lab")
    candidates.append(_DEFAULT_DATA_LAB_REPO / "target" / "debug" / "data-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "data-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "data-lab")
    which_bin = shutil.which("data-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `data-lab` binary. Build it in "
        f"{_DEFAULT_DATA_LAB_REPO} via `nix develop -c cargo build --release --locked` "
        "or set DATA_LAB_BIN."
    )


def verify_curation_manifest_seal(manifest_path: Path) -> bool:
    """Independently recompute and verify the SHA-256 seal on `curation_manifest.json`."""
    raw = manifest_path.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    expected_sha = parsed.get("manifest_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    marker = f',"manifest_sha256":"{expected_sha}"}}'
    stripped = raw.rstrip("\n")
    if not stripped.endswith(marker):
        return False
    body = stripped[: -len(marker)] + "}"
    actual_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return actual_sha == expected_sha


def curate_and_audit_datasets(
    *,
    dev_files: Sequence[str | Path] = (),
    eval_files: Sequence[str | Path] = (),
    anchor_files: Sequence[str | Path] = (),
    lockbox_files: Sequence[str | Path] = (),
    out_dir: str | Path | None = None,
    corpus_id: str = "nemotron-rsi-curated",
    data_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 120.0,
) -> DataLabCurationResult:
    """Run `data-lab curate-noble-ssa-nwsp` across split files and return custody receipt."""
    binary = find_data_lab_bin(data_lab_bin)

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="data-lab-bridge-")
        target_out = Path(temp_parent.name) / "curation-run"
    else:
        target_out = Path(out_dir)

    cmd: list[str] = [str(binary), "curate-noble-ssa-nwsp"]
    for p in dev_files:
        cmd.extend(["--dev", str(Path(p).resolve())])
    for p in eval_files:
        cmd.extend(["--eval", str(Path(p).resolve())])
    for p in anchor_files:
        cmd.extend(["--anchor", str(Path(p).resolve())])
    for p in lockbox_files:
        cmd.extend(["--lockbox", str(Path(p).resolve())])
    if corpus_id:
        cmd.extend(["--corpus-id", corpus_id])
    cmd.extend(["--out", str(target_out)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        manifest_path = target_out / "curation_manifest.json"
        complete_exists = (target_out / "COMPLETE").is_file()

        manifest: dict[str, Any] = {}
        seal_ok = False
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            seal_ok = verify_curation_manifest_seal(manifest_path)

        verdict = str(manifest.get("verdict", "ERROR"))
        passed_flag = bool(manifest.get("passed", False))
        ok = (
            proc.returncode == 0
            and passed_flag
            and verdict == "PASS"
            and complete_exists
            and seal_ok
        )

        result = DataLabCurationResult(
            ok=ok,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            corpus_id=str(manifest.get("corpus_id", corpus_id)),
            total_records=int(manifest.get("total_records", 0)),
            cross_split_overlap_count=int(manifest.get("cross_split_overlap_count", -1)),
            nwsp_hygiene_violation_count=int(manifest.get("nwsp_hygiene_violation_count", -1)),
            corpus_fingerprint_sha256=str(manifest.get("corpus_fingerprint_sha256", "")),
            manifest_sha256=str(manifest.get("manifest_sha256", "")),
            manifest_seal_verified=seal_ok,
            out_dir=str(target_out),
            binary_path=str(binary),
            manifest=manifest,
            overlap_violations=list(manifest.get("overlap_violations", [])),
            nwsp_violations=list(manifest.get("nwsp_violations", [])),
            within_split_ssa_duplicates=list(manifest.get("within_split_ssa_duplicates", [])),
            split_summaries=list(manifest.get("split_summaries", [])),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise DataLabCustodyError(
            f"data-lab custody gate rejected corpus '{result.corpus_id}' "
            f"(verdict={result.verdict}, overlaps={result.cross_split_overlap_count}, "
            f"nwsp_violations={result.nwsp_hygiene_violation_count}): {result.stderr.strip()}",
            result,
        )
    return result


def audit_nemotron_seed_data(
    *,
    seed_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    data_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
) -> DataLabCurationResult:
    """Audit live `tools/nemotron-rsi/swarm_comm/seed_data/{dev_bootstrap,eval_swarm}.jsonl`."""
    sdir = Path(seed_dir) if seed_dir is not None else _DEFAULT_SEED_DIR
    dev_path = sdir / "dev_bootstrap.jsonl"
    eval_path = sdir / "eval_swarm.jsonl"
    return curate_and_audit_datasets(
        dev_files=[dev_path],
        eval_files=[eval_path],
        out_dir=out_dir,
        corpus_id="nemotron-seed-data-v1",
        data_lab_bin=data_lab_bin,
        fail_on_reject=fail_on_reject,
    )


def audit_nemotron_unified_bootstrap(
    *,
    bootstrap_dir: str | Path | None = None,
    eval_swarm_path: str | Path | None = None,
    lockbox_files: Sequence[str | Path] = (),
    out_dir: str | Path | None = None,
    data_lab_bin: str | Path | None = None,
    seed: int = 20261202,
    fail_on_reject: bool = False,
) -> DataLabCurationResult:
    """Audit full unified Track A+B Nemotron curriculum (`edit_curriculum.py` + `seed_data`)."""
    es_path = (
        Path(eval_swarm_path)
        if eval_swarm_path is not None
        else _DEFAULT_SEED_DIR / "eval_swarm.jsonl"
    )
    temp_build: tempfile.TemporaryDirectory[str] | None = None
    try:
        if bootstrap_dir is None:
            if str(_NEMOTRON_RSI_DIR) not in sys.path:
                sys.path.insert(0, str(_NEMOTRON_RSI_DIR))
            import edit_curriculum as ec  # noqa: PLC0415

            temp_build = tempfile.TemporaryDirectory(prefix="nemotron-unified-build-")
            bdir = Path(temp_build.name)
            ec.build_unified_bootstrap_jsonl(
                bdir,
                eval_swarm_path=es_path,
                seed=seed,
            )
        else:
            bdir = Path(bootstrap_dir)

        return curate_and_audit_datasets(
            dev_files=[bdir / "unified_bootstrap_train.jsonl"],
            eval_files=[es_path, bdir / "eval_edit_probes.jsonl"],
            anchor_files=[bdir / "chat_anchors_36.jsonl"],
            lockbox_files=lockbox_files,
            out_dir=out_dir,
            corpus_id="nemotron-unified-bootstrap-v1",
            data_lab_bin=data_lab_bin,
            fail_on_reject=fail_on_reject,
        )
    finally:
        if temp_build is not None:
            temp_build.cleanup()


def verify_lineage_manifest_seal(manifest_path: Path) -> bool:
    """Independently recompute and verify the SHA-256 seal on `lineage_manifest.json`."""
    return verify_curation_manifest_seal(manifest_path)


class DataLabLineageError(RuntimeError):
    """Raised when `data-lab audit-multigen-lineage` fails closed."""

    def __init__(self, message: str, result: DataLabLineageResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class DataLabLineageResult:
    """Structured receipt from a `data-lab audit-multigen-lineage` execution."""

    ok: bool
    clean: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    corpus_id: str
    total_records: int
    mined_generation_count: int
    held_out_split_count: int
    held_out_leak_count: int
    cross_held_out_overlap_count: int
    cross_generation_overlap_count: int
    within_generation_alpha_ssa_duplicate_count: int
    teacher_contamination_count: int
    family_imbalance_flagged: bool
    family_imbalance_flag_count: int
    corpus_fingerprint_sha256: str
    manifest_sha256: str
    manifest_seal_verified: bool
    out_dir: str
    binary_path: str
    violation_codes: list[str] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)
    generation_summaries: list[dict[str, Any]] = field(default_factory=list)
    held_out_summaries: list[dict[str, Any]] = field(default_factory=list)
    held_out_leaks: list[dict[str, Any]] = field(default_factory=list)
    cross_held_out_overlaps: list[dict[str, Any]] = field(default_factory=list)
    cross_generation_overlaps: list[dict[str, Any]] = field(default_factory=list)
    within_generation_ssa_duplicates: list[dict[str, Any]] = field(default_factory=list)
    teacher_contaminations: list[dict[str, Any]] = field(default_factory=list)
    family_imbalance_flags: list[dict[str, Any]] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "clean": self.clean,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "corpus_id": self.corpus_id,
            "total_records": self.total_records,
            "mined_generation_count": self.mined_generation_count,
            "held_out_split_count": self.held_out_split_count,
            "held_out_leak_count": self.held_out_leak_count,
            "cross_held_out_overlap_count": self.cross_held_out_overlap_count,
            "cross_generation_overlap_count": self.cross_generation_overlap_count,
            "within_generation_alpha_ssa_duplicate_count": self.within_generation_alpha_ssa_duplicate_count,
            "teacher_contamination_count": self.teacher_contamination_count,
            "family_imbalance_flagged": self.family_imbalance_flagged,
            "family_imbalance_flag_count": self.family_imbalance_flag_count,
            "violation_codes": self.violation_codes,
            "corpus_fingerprint_sha256": self.corpus_fingerprint_sha256,
            "manifest_sha256": self.manifest_sha256,
            "manifest_seal_verified": self.manifest_seal_verified,
            "generation_summaries": self.generation_summaries,
            "held_out_summaries": self.held_out_summaries,
            "held_out_leaks": self.held_out_leaks,
            "cross_held_out_overlaps": self.cross_held_out_overlaps,
            "cross_generation_overlaps": self.cross_generation_overlaps,
            "within_generation_ssa_duplicates": self.within_generation_ssa_duplicates,
            "teacher_contaminations": self.teacher_contaminations,
            "family_imbalance_flags": self.family_imbalance_flags,
        }


def _normalize_generation_label(gen: str | int) -> str:
    if isinstance(gen, int):
        if gen < 1:
            raise ValueError(f"generation index must be >= 1, got {gen}")
        return f"G{gen}"
    raw = str(gen).strip()
    if not raw:
        raise ValueError("generation label must be non-empty")
    return raw


def _flatten_generation_files(
    generation_files: (
        Mapping[str | int, str | Path | Sequence[str | Path]]
        | Sequence[tuple[str | int, str | Path]]
    ),
) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    if isinstance(generation_files, Mapping):
        for gen_key, paths_val in generation_files.items():
            label = _normalize_generation_label(gen_key)
            if isinstance(paths_val, (str, Path)):
                pairs.append((label, Path(paths_val).resolve()))
            else:
                for p in paths_val:
                    pairs.append((label, Path(p).resolve()))
    else:
        for gen_key, path_val in generation_files:
            pairs.append((_normalize_generation_label(gen_key), Path(path_val).resolve()))
    return pairs


def audit_multigen_lineage(
    *,
    generation_files: (
        Mapping[str | int, str | Path | Sequence[str | Path]]
        | Sequence[tuple[str | int, str | Path]]
    ) = (),
    dev_guard_files: Sequence[str | Path] = (),
    eval_confirm_files: Sequence[str | Path] = (),
    lockbox_files: Sequence[str | Path] = (),
    out_dir: str | Path | None = None,
    corpus_id: str = "nemotron-multigen-rsi",
    max_family_share_bps: int | None = None,
    require_teacher_calls: bool = False,
    strict_family_balance: bool = False,
    strict_within_gen_dups: bool = False,
    forbid_heldout_family_overlap: bool = False,
    allow_cross_gen_overlap: bool = False,
    data_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 120.0,
) -> DataLabLineageResult:
    """Run `data-lab audit-multigen-lineage` across mined generations and held-out manifests."""
    binary = find_data_lab_bin(data_lab_bin)

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="data-lab-lineage-")
        target_out = Path(temp_parent.name) / "lineage-run"
    else:
        target_out = Path(out_dir)

    cmd: list[str] = [str(binary), "audit-multigen-lineage"]
    for gen_label, path_val in _flatten_generation_files(generation_files):
        cmd.extend(["--gen", f"{gen_label}={path_val}"])
    for p in dev_guard_files:
        cmd.extend(["--dev-guard", str(Path(p).resolve())])
    for p in eval_confirm_files:
        cmd.extend(["--eval-confirm", str(Path(p).resolve())])
    for p in lockbox_files:
        cmd.extend(["--lockbox", str(Path(p).resolve())])
    if corpus_id:
        cmd.extend(["--corpus-id", corpus_id])
    if max_family_share_bps is not None:
        cmd.extend(["--max-family-share-bps", str(int(max_family_share_bps))])
    if require_teacher_calls:
        cmd.append("--require-teacher-calls")
    if strict_family_balance:
        cmd.append("--strict-family-balance")
    if strict_within_gen_dups:
        cmd.append("--strict-within-gen-dups")
    if forbid_heldout_family_overlap:
        cmd.append("--forbid-heldout-family-overlap")
    if allow_cross_gen_overlap:
        cmd.append("--allow-cross-gen-overlap")
    cmd.extend(["--out", str(target_out)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        manifest_path = target_out / "lineage_manifest.json"
        complete_exists = (target_out / "COMPLETE").is_file()

        manifest: dict[str, Any] = {}
        seal_ok = False
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            seal_ok = verify_lineage_manifest_seal(manifest_path)

        verdict = str(manifest.get("verdict", "ERROR"))
        passed_flag = bool(manifest.get("passed", False))
        clean_flag = bool(manifest.get("clean", False))
        ok = (
            proc.returncode == 0
            and passed_flag
            and verdict in ("PASS", "PASS_WITH_WARNINGS")
            and complete_exists
            and seal_ok
        )

        result = DataLabLineageResult(
            ok=ok,
            clean=ok and clean_flag and verdict == "PASS",
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            corpus_id=str(manifest.get("corpus_id", corpus_id)),
            total_records=int(manifest.get("total_records", 0)),
            mined_generation_count=int(manifest.get("mined_generation_count", 0)),
            held_out_split_count=int(manifest.get("held_out_split_count", 0)),
            held_out_leak_count=int(manifest.get("held_out_leak_count", -1)),
            cross_held_out_overlap_count=int(manifest.get("cross_held_out_overlap_count", -1)),
            cross_generation_overlap_count=int(manifest.get("cross_generation_overlap_count", -1)),
            within_generation_alpha_ssa_duplicate_count=int(
                manifest.get("within_generation_alpha_ssa_duplicate_count", -1)
            ),
            teacher_contamination_count=int(manifest.get("teacher_contamination_count", -1)),
            family_imbalance_flagged=bool(manifest.get("family_imbalance_flagged", False)),
            family_imbalance_flag_count=int(manifest.get("family_imbalance_flag_count", -1)),
            corpus_fingerprint_sha256=str(manifest.get("corpus_fingerprint_sha256", "")),
            manifest_sha256=str(manifest.get("manifest_sha256", "")),
            manifest_seal_verified=seal_ok,
            out_dir=str(target_out),
            binary_path=str(binary),
            violation_codes=list(manifest.get("violation_codes", [])),
            manifest=manifest,
            generation_summaries=list(manifest.get("generation_summaries", [])),
            held_out_summaries=list(manifest.get("held_out_summaries", [])),
            held_out_leaks=list(manifest.get("held_out_leaks", [])),
            cross_held_out_overlaps=list(manifest.get("cross_held_out_overlaps", [])),
            cross_generation_overlaps=list(manifest.get("cross_generation_overlaps", [])),
            within_generation_ssa_duplicates=list(
                manifest.get("within_generation_ssa_duplicates", [])
            ),
            teacher_contaminations=list(manifest.get("teacher_contaminations", [])),
            family_imbalance_flags=list(manifest.get("family_imbalance_flags", [])),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise DataLabLineageError(
            f"data-lab multigen lineage gate rejected corpus '{result.corpus_id}' "
            f"(verdict={result.verdict}, codes={result.violation_codes}, "
            f"held_out_leaks={result.held_out_leak_count}, "
            f"cross_gen={result.cross_generation_overlap_count}, "
            f"teacher_contam={result.teacher_contamination_count}): {result.stderr.strip()}",
            result,
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run `OnixResearch/data-lab` noble-ssa/0 + NWSP-1 curation & multi-generation lineage custody checks."
    )
    parser.add_argument(
        "--verify-nemotron",
        action="store_true",
        help="Verify both real seed_data and freshly built edit_curriculum unified bootstrap datasets.",
    )
    parser.add_argument(
        "--audit-multigen",
        action="store_true",
        help="Run `audit-multigen-lineage` across --gen G<N>=FILE, --dev-guard, --eval-confirm, and --lockbox.",
    )
    parser.add_argument("--dev", action="append", default=[], help="DEV JSONL dataset path")
    parser.add_argument("--eval", action="append", default=[], help="EVAL JSONL dataset path")
    parser.add_argument("--anchor", action="append", default=[], help="ANCHOR JSONL dataset path")
    parser.add_argument(
        "--lockbox", action="append", default=[], help="LOCKBOX JSONL or manifest JSON path"
    )
    parser.add_argument(
        "--gen",
        action="append",
        default=[],
        help="Mined generation dataset in G<N>=FILE format (for --audit-multigen)",
    )
    parser.add_argument(
        "--dev-guard",
        action="append",
        default=[],
        help="Held-out DEV_GUARD JSONL/JSON path (for --audit-multigen)",
    )
    parser.add_argument(
        "--eval-confirm",
        action="append",
        default=[],
        help="Held-out EVAL_CONFIRM JSONL/JSON path (for --audit-multigen)",
    )
    parser.add_argument("--max-family-share-bps", type=int, default=None)
    parser.add_argument("--require-teacher-calls", action="store_true")
    parser.add_argument("--strict-family-balance", action="store_true")
    parser.add_argument("--strict-within-gen-dups", action="store_true")
    parser.add_argument("--forbid-heldout-family-overlap", action="store_true")
    parser.add_argument("--allow-cross-gen-overlap", action="store_true")
    parser.add_argument("--corpus-id", default="nemotron-rsi-curated")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--data-lab-bin", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_nemotron:
        seed_res = audit_nemotron_seed_data(data_lab_bin=args.data_lab_bin)
        unified_res = audit_nemotron_unified_bootstrap(data_lab_bin=args.data_lab_bin)
        payload = {
            "seed_data": seed_res.to_summary_dict(),
            "unified_bootstrap": unified_res.to_summary_dict(),
            "all_passed": seed_res.ok and unified_res.ok,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.audit_multigen:
        gen_pairs: list[tuple[str, str]] = []
        for spec in args.gen:
            if "=" not in spec:
                parser.error(f"--gen expects G<N>=FILE, got {spec!r}")
            glabel, gpath = spec.split("=", 1)
            gen_pairs.append((glabel, gpath))
        lres = audit_multigen_lineage(
            generation_files=gen_pairs,
            dev_guard_files=args.dev_guard,
            eval_confirm_files=args.eval_confirm,
            lockbox_files=args.lockbox,
            out_dir=args.out,
            corpus_id=args.corpus_id,
            max_family_share_bps=args.max_family_share_bps,
            require_teacher_calls=args.require_teacher_calls,
            strict_family_balance=args.strict_family_balance,
            strict_within_gen_dups=args.strict_within_gen_dups,
            forbid_heldout_family_overlap=args.forbid_heldout_family_overlap,
            allow_cross_gen_overlap=args.allow_cross_gen_overlap,
            data_lab_bin=args.data_lab_bin,
        )
        print(json.dumps(lres.to_summary_dict(), indent=2, sort_keys=True))
        return 0 if lres.ok else 1

    res = curate_and_audit_datasets(
        dev_files=args.dev,
        eval_files=args.eval,
        anchor_files=args.anchor,
        lockbox_files=args.lockbox,
        out_dir=args.out,
        corpus_id=args.corpus_id,
        data_lab_bin=args.data_lab_bin,
    )
    print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
