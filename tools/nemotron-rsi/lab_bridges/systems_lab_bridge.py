#!/usr/bin/env python3
"""Python bridge to `OnixResearch/systems-lab` Dual-Spark checkpoint custody primitives.

Invokes the compiled pure-Rust `systems-lab` binary to perform:
1. `snapshot-checkpoint`: deterministic SHA-256 checkpoint manifest capture (before/after
   parent immutability receipts) with zero host-local path leakage,
2. `audit-checkpoint-custody`: Hardlink Custody Audit (`fs.protected_hardlinks=1`
   ownership compatibility before `cp -al`, parent SHA-256 immutability, world-readable
   `a+rX` clone permissions catching `0600 root:root` manifests, untouched shard inode
   sharing & edited shard CoW isolation, symlink escape rejection) + Zero-Copy Shard
   Sync Planner (minimal edited-shard transfer set + `rm -f` before `tar -xf` list +
   wire-time/budget bounds) + Typed Bounded Health-Probe Contract,
3. `plan-health-probe`: bounded HTTP cold-start / hot-reuse health-probe state machine,
4. `checkpoint-custody-suite`: deterministic bounded contract harness verifying all
   Dual-Spark custody & negative controls.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

_DEFAULT_SYSTEMS_LAB_REPO = Path("/workspace/git/OnixResearch/systems-lab")
_FORBIDDEN_HOST_MARKERS = ("/home/", "/Users/", "/root/", "/nix/store/")


class SystemsLabCustodyError(RuntimeError):
    """Raised when `systems-lab` fails closed on a custody, sync, or health-probe check."""

    def __init__(self, message: str, result: Any) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class SystemsLabSnapshotResult:
    """Structured receipt from `systems-lab snapshot-checkpoint`."""

    ok: bool
    returncode: int
    complete_marker_exists: bool
    bundle_seal_verified: bool
    label: str
    entry_count: int
    total_regular_bytes: int
    manifest_sha256: str
    snapshot_path: str
    out_dir: str
    binary_path: str
    snapshot: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "bundle_seal_verified": self.bundle_seal_verified,
            "label": self.label,
            "entry_count": self.entry_count,
            "total_regular_bytes": self.total_regular_bytes,
            "manifest_sha256": self.manifest_sha256,
        }


@dataclass(frozen=True)
class SystemsLabCustodyResult:
    """Structured receipt from `systems-lab audit-checkpoint-custody`."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    bundle_seal_verified: bool
    base_manifest_sha256: str
    clone_manifest_sha256: str
    parent_before_manifest_sha256: str | None
    parent_after_manifest_sha256: str | None
    parent_immutability_verified: bool | None
    untouched_hardlinked_shards: list[str]
    edited_isolated_shards: list[str]
    custody_violations: list[dict[str, Any]]
    sync_violations: list[dict[str, Any]]
    hardlink_from_base: list[dict[str, Any]]
    transfer_files: list[dict[str, Any]]
    remove_from_dest_before_extract: list[str]
    total_clone_bytes: int
    hardlinked_saved_bytes: int
    transfer_bytes: int
    savings_bps: int
    estimated_wire_secs_ceil: int
    health_probe_contract: dict[str, Any]
    out_dir: str
    binary_path: str
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def all_violation_codes(self) -> list[str]:
        return [
            str(v.get("code", ""))
            for v in (*self.custody_violations, *self.sync_violations)
            if v.get("code")
        ]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "bundle_seal_verified": self.bundle_seal_verified,
            "base_manifest_sha256": self.base_manifest_sha256,
            "clone_manifest_sha256": self.clone_manifest_sha256,
            "parent_before_manifest_sha256": self.parent_before_manifest_sha256,
            "parent_after_manifest_sha256": self.parent_after_manifest_sha256,
            "parent_immutability_verified": self.parent_immutability_verified,
            "untouched_hardlinked_shards": self.untouched_hardlinked_shards,
            "edited_isolated_shards": self.edited_isolated_shards,
            "custody_violations": self.custody_violations,
            "sync_violations": self.sync_violations,
            "transfer_files": [f["rel_path"] for f in self.transfer_files],
            "remove_from_dest_before_extract": self.remove_from_dest_before_extract,
            "total_clone_bytes": self.total_clone_bytes,
            "hardlinked_saved_bytes": self.hardlinked_saved_bytes,
            "transfer_bytes": self.transfer_bytes,
            "savings_bps": self.savings_bps,
            "estimated_wire_secs_ceil": self.estimated_wire_secs_ceil,
            "health_probe_contract": self.health_probe_contract,
        }


@dataclass(frozen=True)
class SystemsLabHealthProbeResult:
    """Structured receipt from `systems-lab plan-health-probe`."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    bundle_seal_verified: bool
    phase: str
    requested_model_label: str
    decision_kind: str
    decision: dict[str, Any]
    policy: dict[str, Any]
    out_dir: str
    binary_path: str
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "bundle_seal_verified": self.bundle_seal_verified,
            "phase": self.phase,
            "requested_model_label": self.requested_model_label,
            "decision_kind": self.decision_kind,
            "decision": self.decision,
            "policy": self.policy,
        }


@dataclass(frozen=True)
class SystemsLabSuiteResult:
    """Structured receipt from `systems-lab checkpoint-custody-suite`."""

    ok: bool
    returncode: int
    complete_marker_exists: bool
    bundle_seal_verified: bool
    all_checks_passed: bool
    valid_custody_passed: int
    negative_controls_rejected: int
    zero_copy_sync_savings_bps: int
    out_dir: str
    binary_path: str
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "bundle_seal_verified": self.bundle_seal_verified,
            "all_checks_passed": self.all_checks_passed,
            "valid_custody_passed": self.valid_custody_passed,
            "negative_controls_rejected": self.negative_controls_rejected,
            "zero_copy_sync_savings_bps": self.zero_copy_sync_savings_bps,
        }


def find_systems_lab_bin(explicit_bin: str | Path | None = None) -> Path:
    """Locate the compiled `systems-lab` binary deterministically."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(Path(explicit_bin))
    env_bin = os.environ.get("SYSTEMS_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "systems-lab")
        candidates.append(Path(cargo_target) / "debug" / "systems-lab")
    candidates.append(_DEFAULT_SYSTEMS_LAB_REPO / "target" / "release" / "systems-lab")
    candidates.append(_DEFAULT_SYSTEMS_LAB_REPO / "target" / "debug" / "systems-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "systems-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "systems-lab")
    which_bin = shutil.which("systems-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `systems-lab` binary. Build it in "
        f"{_DEFAULT_SYSTEMS_LAB_REPO} via `nix develop -c cargo build --release --locked` "
        "or set SYSTEMS_LAB_BIN."
    )


def verify_evidence_bundle(out_dir: Path, *, expect_complete: bool | None = None) -> bool:
    """Independently verify SHA-256 artifact digests, `COMPLETE` state, and zero path leaks."""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    if any(marker in manifest_raw for marker in _FORBIDDEN_HOST_MARKERS):
        return False
    try:
        manifest = json.loads(manifest_raw)
    except json.JSONDecodeError:
        return False

    digests = manifest.get("artifact_sha256")
    if not isinstance(digests, dict) or not digests:
        return False

    complete_path = out_dir / "COMPLETE"
    complete_exists = complete_path.is_file()
    if expect_complete is True and not complete_exists:
        return False
    if expect_complete is False and complete_exists:
        return False
    if complete_exists and complete_path.stat().st_size != 0:
        return False

    for name, expected_sha in digests.items():
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return False
        artifact_path = out_dir / name
        if not artifact_path.is_file():
            return False
        raw_bytes = artifact_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != expected_sha:
            return False
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return False
        if any(marker in text for marker in _FORBIDDEN_HOST_MARKERS):
            return False
    return True


def snapshot_checkpoint(
    checkpoint_dir: str | Path,
    *,
    label: str = "checkpoint",
    hash_mode: str = "full",
    out_dir: str | Path,
    systems_lab_bin: str | Path | None = None,
    timeout_s: float = 180.0,
) -> SystemsLabSnapshotResult:
    """Capture a canonical SHA-256 checkpoint snapshot bundle via `systems-lab snapshot-checkpoint`."""
    binary = find_systems_lab_bin(systems_lab_bin)
    target_out = Path(out_dir)

    cmd = [
        str(binary),
        "snapshot-checkpoint",
        "--dir",
        str(Path(checkpoint_dir).resolve()),
        "--label",
        label,
        "--hash-mode",
        hash_mode,
        "--out",
        str(target_out),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    snapshot_path = target_out / "snapshot.json"
    complete_exists = (target_out / "COMPLETE").is_file()
    seal_ok = verify_evidence_bundle(target_out, expect_complete=True) if proc.returncode == 0 else False
    snapshot: dict[str, Any] = {}
    if snapshot_path.is_file():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    ok = proc.returncode == 0 and complete_exists and seal_ok and bool(snapshot)
    return SystemsLabSnapshotResult(
        ok=ok,
        returncode=proc.returncode,
        complete_marker_exists=complete_exists,
        bundle_seal_verified=seal_ok,
        label=str(snapshot.get("label", label)),
        entry_count=int(snapshot.get("entry_count", 0)),
        total_regular_bytes=int(snapshot.get("total_regular_bytes", 0)),
        manifest_sha256=str(snapshot.get("manifest_sha256", "")),
        snapshot_path=str(snapshot_path),
        out_dir=str(target_out),
        binary_path=str(binary),
        snapshot=snapshot,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def audit_checkpoint_custody(
    base_dir: str | Path,
    clone_dir: str | Path,
    *,
    base_label: str = "base",
    clone_label: str = "clone",
    parent_before_manifest: str | Path | None = None,
    parent_after_dir: str | Path | None = None,
    clone_manifest: str | Path | None = None,
    caller_uid: int | None = None,
    protected_hardlinks: str = "auto",
    hash_mode: str = "full",
    required_clone_files: Sequence[str] | None = None,
    max_transfer_bytes: int | None = None,
    link_bandwidth_mbps: int | None = None,
    transfer_timeout_secs: int | None = None,
    connect_timeout_secs: int | None = None,
    request_timeout_secs: int | None = None,
    subprocess_guard_slack_secs: int | None = None,
    poll_interval_secs: int | None = None,
    overall_deadline_secs: int | None = None,
    reuse_hot_target: bool | None = None,
    out_dir: str | Path | None = None,
    systems_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 180.0,
) -> SystemsLabCustodyResult:
    """Run `systems-lab audit-checkpoint-custody` and verify the sealed custody receipt."""
    binary = find_systems_lab_bin(systems_lab_bin)

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="systems-lab-custody-")
        target_out = Path(temp_parent.name) / "custody-audit"
    else:
        target_out = Path(out_dir)

    cmd: list[str] = [
        str(binary),
        "audit-checkpoint-custody",
        "--base-dir",
        str(Path(base_dir).resolve()),
        "--clone-dir",
        str(Path(clone_dir).resolve()),
        "--base-label",
        base_label,
        "--clone-label",
        clone_label,
        "--protected-hardlinks",
        protected_hardlinks,
        "--hash-mode",
        hash_mode,
    ]
    if parent_before_manifest is not None:
        cmd.extend(["--parent-before-manifest", str(Path(parent_before_manifest).resolve())])
    if parent_after_dir is not None:
        cmd.extend(["--parent-after-dir", str(Path(parent_after_dir).resolve())])
    if clone_manifest is not None:
        cmd.extend(["--clone-manifest", str(Path(clone_manifest).resolve())])
    if caller_uid is not None:
        cmd.extend(["--caller-uid", str(caller_uid)])
    if required_clone_files is not None:
        if len(required_clone_files) == 0:
            cmd.append("--no-default-required-files")
        else:
            for rf in required_clone_files:
                cmd.extend(["--require-file", rf])
    if max_transfer_bytes is not None:
        cmd.extend(["--max-transfer-bytes", str(max_transfer_bytes)])
    if link_bandwidth_mbps is not None:
        cmd.extend(["--link-bandwidth-mbps", str(link_bandwidth_mbps)])
    if transfer_timeout_secs is not None:
        cmd.extend(["--transfer-timeout-secs", str(transfer_timeout_secs)])
    if connect_timeout_secs is not None:
        cmd.extend(["--connect-timeout-secs", str(connect_timeout_secs)])
    if request_timeout_secs is not None:
        cmd.extend(["--request-timeout-secs", str(request_timeout_secs)])
    if subprocess_guard_slack_secs is not None:
        cmd.extend(["--subprocess-guard-slack-secs", str(subprocess_guard_slack_secs)])
    if poll_interval_secs is not None:
        cmd.extend(["--poll-interval-secs", str(poll_interval_secs)])
    if overall_deadline_secs is not None:
        cmd.extend(["--overall-deadline-secs", str(overall_deadline_secs)])
    if reuse_hot_target is not None:
        cmd.extend(["--reuse-hot-target", "true" if reuse_hot_target else "false"])
    cmd.extend(["--out", str(target_out)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        results: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_evidence_bundle(
                target_out,
                expect_complete=(proc.returncode == 0),
            )

        verdict = str(results.get("verdict", "ERROR"))
        passed_flag = bool(results.get("passed", False))
        custody = results.get("custody_audit") or {}
        sync_plan = results.get("shard_sync_plan") or {}
        health = results.get("health_probe_contract") or {}

        ok = (
            proc.returncode == 0
            and passed_flag
            and verdict == "PASS"
            and complete_exists
            and seal_ok
        )
        result = SystemsLabCustodyResult(
            ok=ok,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            bundle_seal_verified=seal_ok,
            base_manifest_sha256=str(custody.get("base_manifest_sha256", "")),
            clone_manifest_sha256=str(custody.get("clone_manifest_sha256", "")),
            parent_before_manifest_sha256=custody.get("parent_before_manifest_sha256"),
            parent_after_manifest_sha256=custody.get("parent_after_manifest_sha256"),
            parent_immutability_verified=custody.get("parent_immutability_verified"),
            untouched_hardlinked_shards=list(custody.get("untouched_hardlinked_shards", [])),
            edited_isolated_shards=list(custody.get("edited_isolated_shards", [])),
            custody_violations=list(custody.get("violations", [])),
            sync_violations=list(sync_plan.get("violations", [])),
            hardlink_from_base=list(sync_plan.get("hardlink_from_base", [])),
            transfer_files=list(sync_plan.get("transfer_files", [])),
            remove_from_dest_before_extract=list(
                sync_plan.get("remove_from_dest_before_extract", [])
            ),
            total_clone_bytes=int(sync_plan.get("total_clone_bytes", 0)),
            hardlinked_saved_bytes=int(sync_plan.get("hardlinked_saved_bytes", 0)),
            transfer_bytes=int(sync_plan.get("transfer_bytes", 0)),
            savings_bps=int(sync_plan.get("savings_bps", 0)),
            estimated_wire_secs_ceil=int(sync_plan.get("estimated_wire_secs_ceil", 0)),
            health_probe_contract=dict(health),
            out_dir=str(target_out),
            binary_path=str(binary),
            results=results,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise SystemsLabCustodyError(
            f"systems-lab custody gate rejected clone '{clone_label}' "
            f"(verdict={result.verdict}, codes={result.all_violation_codes()}): "
            f"{result.stderr.strip()}",
            result,
        )
    return result


def plan_health_probe(
    *,
    phase: str,
    requested_model: str,
    observed: str,
    served_model: str | None = None,
    container_pid: int | None = None,
    http_status: int | None = None,
    elapsed_secs: int = 0,
    connect_timeout_secs: int | None = None,
    request_timeout_secs: int | None = None,
    subprocess_guard_slack_secs: int | None = None,
    poll_interval_secs: int | None = None,
    overall_deadline_secs: int | None = None,
    reuse_hot_target: bool | None = None,
    out_dir: str | Path | None = None,
    systems_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> SystemsLabHealthProbeResult:
    """Evaluate bounded health-probe policy and state transition via `systems-lab plan-health-probe`."""
    binary = find_systems_lab_bin(systems_lab_bin)

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="systems-lab-health-")
        target_out = Path(temp_parent.name) / "health-probe-plan"
    else:
        target_out = Path(out_dir)

    cmd: list[str] = [
        str(binary),
        "plan-health-probe",
        "--phase",
        phase,
        "--requested-model",
        requested_model,
        "--observed",
        observed,
        "--elapsed-secs",
        str(elapsed_secs),
    ]
    if served_model is not None:
        cmd.extend(["--served-model", served_model])
    if container_pid is not None:
        cmd.extend(["--container-pid", str(container_pid)])
    if http_status is not None:
        cmd.extend(["--http-status", str(http_status)])
    if connect_timeout_secs is not None:
        cmd.extend(["--connect-timeout-secs", str(connect_timeout_secs)])
    if request_timeout_secs is not None:
        cmd.extend(["--request-timeout-secs", str(request_timeout_secs)])
    if subprocess_guard_slack_secs is not None:
        cmd.extend(["--subprocess-guard-slack-secs", str(subprocess_guard_slack_secs)])
    if poll_interval_secs is not None:
        cmd.extend(["--poll-interval-secs", str(poll_interval_secs)])
    if overall_deadline_secs is not None:
        cmd.extend(["--overall-deadline-secs", str(overall_deadline_secs)])
    if reuse_hot_target is not None:
        cmd.extend(["--reuse-hot-target", "true" if reuse_hot_target else "false"])
    cmd.extend(["--out", str(target_out)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        results: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_evidence_bundle(
                target_out,
                expect_complete=(proc.returncode == 0),
            )
        verdict = str(results.get("verdict", "INVALID_ARGS" if proc.returncode == 2 else "ERROR"))
        decision = dict(results.get("decision") or {})
        policy = dict(results.get("policy") or {})
        ok = proc.returncode == 0 and verdict == "PASS" and complete_exists and seal_ok
        result = SystemsLabHealthProbeResult(
            ok=ok,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            bundle_seal_verified=seal_ok,
            phase=str(results.get("phase", phase)),
            requested_model_label=str(results.get("requested_model_label", requested_model)),
            decision_kind=str(decision.get("decision", "")),
            decision=decision,
            policy=policy,
            out_dir=str(target_out),
            binary_path=str(binary),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise SystemsLabCustodyError(
            f"systems-lab health-probe contract rejected request "
            f"(verdict={result.verdict}, decision={result.decision}): {result.stderr.strip()}",
            result,
        )
    return result


def run_checkpoint_custody_suite(
    *,
    out_dir: str | Path | None = None,
    systems_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 120.0,
) -> SystemsLabSuiteResult:
    """Run deterministic `systems-lab checkpoint-custody-suite` contract harness."""
    binary = find_systems_lab_bin(systems_lab_bin)
    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="systems-lab-suite-")
        target_out = Path(temp_parent.name) / "custody-suite"
    else:
        target_out = Path(out_dir)

    try:
        proc = subprocess.run(
            [str(binary), "checkpoint-custody-suite", "--out", str(target_out)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        results_path = target_out / "results.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        results: dict[str, Any] = {}
        seal_ok = False
        if results_path.is_file():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            seal_ok = verify_evidence_bundle(target_out, expect_complete=True)
        all_passed = bool(results.get("all_checks_passed", False))
        ok = proc.returncode == 0 and all_passed and complete_exists and seal_ok
        result = SystemsLabSuiteResult(
            ok=ok,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            bundle_seal_verified=seal_ok,
            all_checks_passed=all_passed,
            valid_custody_passed=int(results.get("valid_custody_passed", 0)),
            negative_controls_rejected=int(results.get("negative_controls_rejected", 0)),
            zero_copy_sync_savings_bps=int(results.get("zero_copy_sync_savings_bps", 0)),
            out_dir=str(target_out),
            binary_path=str(binary),
            results=results,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not result.ok:
        raise SystemsLabCustodyError(
            f"systems-lab checkpoint-custody-suite failed: {result.stderr.strip()}",
            result,
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run `OnixResearch/systems-lab` Dual-Spark checkpoint custody & health-probe primitives."
    )
    parser.add_argument(
        "--verify-suite",
        action="store_true",
        help="Run the deterministic `systems-lab checkpoint-custody-suite` contract harness.",
    )
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--clone-dir", type=Path, default=None)
    parser.add_argument("--parent-before-manifest", type=Path, default=None)
    parser.add_argument("--caller-uid", type=int, default=None)
    parser.add_argument("--protected-hardlinks", default="auto")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--systems-lab-bin", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_suite:
        res = run_checkpoint_custody_suite(
            out_dir=args.out,
            systems_lab_bin=args.systems_lab_bin,
        )
        print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
        return 0 if res.ok else 1

    if args.base_dir is None or args.clone_dir is None:
        parser.error("provide either `--verify-suite` or both `--base-dir` and `--clone-dir`")

    res = audit_checkpoint_custody(
        args.base_dir,
        args.clone_dir,
        parent_before_manifest=args.parent_before_manifest,
        caller_uid=args.caller_uid,
        protected_hardlinks=args.protected_hardlinks,
        out_dir=args.out,
        systems_lab_bin=args.systems_lab_bin,
    )
    print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
