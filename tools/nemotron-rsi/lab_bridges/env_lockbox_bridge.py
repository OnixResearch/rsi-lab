#!/usr/bin/env python3
"""Python bridge to `OnixResearch/environment-lab`'s blind single-use `noble-ssa/0` lockbox.

Wraps the compiled `environment-lab` Rust binary (`seal-noble-ssa0-lockbox`,
`export-noble-ssa0-tasks`, `grade-noble-ssa0-submission`) with fail-closed
custody verification:
- Enforces `seed_domain == "envlab_noble_ssa0_lockbox_v1"` (disjoint from
  `rsi-lab` DEV/EVAL seeds).
- Independently verifies every exported candidate task has `expected == {}`,
  `hidden_vectors == []`, and zero leaked reference SSA code or family tags.
- Returns strictly aggregate-only verdicts (`0` per-task hidden-vector leakage).
- Detects and surfaces single-use 2nd replay refusal (`LockboxReplayRefusedError`,
  exit code != 0).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

DEFAULT_ENVLAB_REPO = Path("/workspace/git/OnixResearch/environment-lab")
DEFAULT_LOCKBOX_ID = "envlab-noble-ssa0-lockbox-v1"
EXPECTED_SEED_DOMAIN = "envlab_noble_ssa0_lockbox_v1"

PUBLIC_TASKS_SCHEMA = "environment-lab.noble-ssa0-public-tasks.v1"
SUBMISSION_SCHEMA = "environment-lab.noble-ssa0-submission.v1"
VERDICT_SCHEMA = "environment-lab.noble-ssa0-verdict.v1"
CALIBRATION_AUDIT_SCHEMA = "environment-lab.lockbox-calibration-audit.v1"

FORBIDDEN_PUBLIC_TASK_KEYS: frozenset[str] = frozenset(
    {
        "reference_ssa",
        "reference_code",
        "reference_source",
        "solution",
        "hidden_outputs",
        "hidden_expected_outputs",
        "sealed_answers",
        "family",
        "family_id",
        "family_name",
    }
)


class LockboxZeroLeakError(ValueError):
    """Raised if an exported blind task bundle or verdict violates zero-leak invariants."""


class LockboxCommandError(RuntimeError):
    """Raised when `environment-lab` fails unexpectedly."""

    def __init__(self, message: str, *, returncode: int, stdout: str, stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class LockboxReplayRefusedError(LockboxCommandError):
    """Raised when `environment-lab` refuses a 2nd replay of a single-use lockbox."""


@dataclass(frozen=True)
class MintedLockbox:
    """Paths and verified metadata for a freshly minted single-use lockbox."""

    lockbox_id: str
    seed_domain: str
    population_dir: Path
    sealed_dir: Path
    export_dir: Path
    ledger_path: Path
    manifest_path: Path
    public_tasks_path: Path
    manifest: dict[str, Any]
    public_tasks: dict[str, Any]
    export_receipt: dict[str, Any]
    envlab_bin: Path


@dataclass(frozen=True)
class GradedLockboxResult:
    """Strictly aggregate-only result returned by `environment-lab`."""

    lockbox_id: str
    attempt_id: str
    decision: str
    passed: bool
    grade_dir: Path
    aggregate_verdict: dict[str, Any]
    receipt: dict[str, Any]
    summary_markdown: str
    returncode: int


@dataclass(frozen=True)
class CalibrationAuditResult:
    """Structured difficulty-band, rule-kill, zero-leak, ledger, and headroom audit result."""

    lockbox_id: str
    verdict: str
    calibration_ready: bool
    difficulty_band_status: str
    rule_kill_status: str
    zero_leak_status: str
    ledger_status: str
    second_replay_refused: bool
    headroom_status: str
    failed_gates: tuple[str, ...]
    report: dict[str, Any]
    summary_markdown: str | None
    out_dir: Path | None
    returncode: int


def is_hex64(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def deterministic_label_sha256(label: str) -> str:
    """Derive a deterministic 64-char hex digest when a caller has a logical arm tag."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _supports_noble_ssa0(binary: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except OSError:
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return "seal-noble-ssa0-lockbox" in combined


def resolve_envlab_bin(
    bin_path: str | Path | None = None,
    *,
    envlab_repo: Path = DEFAULT_ENVLAB_REPO,
) -> Path:
    """Locate a compiled `environment-lab` executable supporting `seal-noble-ssa0-lockbox`."""
    if bin_path is not None:
        explicit = Path(bin_path)
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return explicit.resolve()
        raise FileNotFoundError(f"Explicit `environment-lab` binary not executable: {explicit}")

    env_override = os.environ.get("ENVLAB_BIN")
    if env_override:
        ov = Path(env_override)
        if ov.is_file() and os.access(ov, os.X_OK):
            return ov.resolve()
        raise FileNotFoundError(f"ENVLAB_BIN binary not executable: {ov}")

    candidates: list[Path] = [
        envlab_repo / "target" / "release" / "environment-lab",
        envlab_repo / "target" / "debug" / "environment-lab",
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.extend(
            [
                Path(cargo_target) / "release" / "environment-lab",
                Path(cargo_target) / "debug" / "environment-lab",
            ]
        )
    home_cargo_target = Path.home() / ".cargo-target"
    candidates.extend(
        [
            home_cargo_target / "release" / "environment-lab",
            home_cargo_target / "debug" / "environment-lab",
        ]
    )
    which_bin = shutil.which("environment-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    # Prefer binaries supporting `seal-noble-ssa0-lockbox`, newest mtime first
    # so stale older release builds cannot shadow a freshly compiled binary.
    valid_matches: list[tuple[float, int, Path]] = []
    seen: set[Path] = set()
    for idx, cand in enumerate(candidates):
        if not (cand.is_file() and os.access(cand, os.X_OK)):
            continue
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _supports_noble_ssa0(resolved):
            mtime = resolved.stat().st_mtime
            valid_matches.append((mtime, -idx, resolved))

    if valid_matches:
        valid_matches.sort(reverse=True)
        return valid_matches[0][2]

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Compiled `environment-lab` binary with `seal-noble-ssa0-lockbox` not found "
        f"(searched: {searched}). Build it with `cd {envlab_repo} && nix develop "
        f"--no-update-lock-file --command cargo build --locked --bin environment-lab`."
    )


def verify_stripped_public_tasks(public_tasks: Mapping[str, Any]) -> None:
    """Fail-closed Python audit of exported blind candidate tasks (`expected == {}`, `hidden_vectors == []`)."""
    if public_tasks.get("schema_version") != PUBLIC_TASKS_SCHEMA:
        raise LockboxZeroLeakError(
            f"unexpected public_tasks schema_version: {public_tasks.get('schema_version')!r}"
        )
    if public_tasks.get("seed_domain") != EXPECTED_SEED_DOMAIN:
        raise LockboxZeroLeakError(
            f"unexpected seed_domain: {public_tasks.get('seed_domain')!r} "
            f"(expected {EXPECTED_SEED_DOMAIN!r})"
        )
    tasks = public_tasks.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise LockboxZeroLeakError("public_tasks `tasks` must be a non-empty list")

    seen_ids: set[str] = set()
    for task in tasks:
        if not isinstance(task, Mapping):
            raise LockboxZeroLeakError("each task entry must be a JSON object")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise LockboxZeroLeakError("task missing string `task_id`")
        if task_id in seen_ids:
            raise LockboxZeroLeakError(f"duplicate task_id {task_id!r}")
        seen_ids.add(task_id)

        leaked_keys = FORBIDDEN_PUBLIC_TASK_KEYS.intersection(task.keys())
        if leaked_keys:
            raise LockboxZeroLeakError(
                f"zero-leak violation on {task_id}: forbidden keys {sorted(leaked_keys)}"
            )
        if task.get("expected") != {}:
            raise LockboxZeroLeakError(
                f"zero-leak violation on {task_id}: expected must be {{}}, got {task.get('expected')!r}"
            )
        if task.get("hidden_vectors") != []:
            raise LockboxZeroLeakError(
                f"zero-leak violation on {task_id}: hidden_vectors must be [], got {task.get('hidden_vectors')!r}"
            )
        spec_text = task.get("spec_text", "")
        if not isinstance(spec_text, str) or not spec_text.strip():
            raise LockboxZeroLeakError(f"task {task_id} missing non-empty spec_text")
        for forbidden_tok in ("i64.", "ret %", "fn "):
            if forbidden_tok in spec_text:
                raise LockboxZeroLeakError(
                    f"zero-leak violation on {task_id}: spec_text contains `{forbidden_tok}`"
                )


def _run_envlab(
    envlab_bin: Path,
    args: Sequence[str],
    *,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(envlab_bin), *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def mint_lockbox(
    lockbox_root: str | Path,
    *,
    lockbox_id: str = DEFAULT_LOCKBOX_ID,
    envlab_bin: str | Path | None = None,
    envlab_repo: Path = DEFAULT_ENVLAB_REPO,
    timeout_s: float = 60.0,
) -> MintedLockbox:
    """Seal and export a fresh blind single-use `noble-ssa/0` lockbox via `environment-lab`."""
    binary = resolve_envlab_bin(envlab_bin, envlab_repo=envlab_repo)
    root = Path(lockbox_root).resolve()
    population_dir = root / "population" / lockbox_id
    sealed_dir = root / "protected" / lockbox_id
    export_dir = root / "exported" / lockbox_id
    export_dir.parent.mkdir(parents=True, exist_ok=True)

    seal_proc = _run_envlab(
        binary,
        [
            "seal-noble-ssa0-lockbox",
            "--lockbox-id",
            lockbox_id,
            "--population-dir",
            str(population_dir),
            "--sealed-dir",
            str(sealed_dir),
        ],
        timeout_s=timeout_s,
    )
    if seal_proc.returncode != 0:
        raise LockboxCommandError(
            f"seal-noble-ssa0-lockbox failed (rc={seal_proc.returncode}): {seal_proc.stderr.strip()}",
            returncode=seal_proc.returncode,
            stdout=seal_proc.stdout,
            stderr=seal_proc.stderr,
        )

    export_proc = _run_envlab(
        binary,
        [
            "export-noble-ssa0-tasks",
            "--population-dir",
            str(population_dir),
            "--out",
            str(export_dir),
        ],
        timeout_s=timeout_s,
    )
    if export_proc.returncode != 0:
        raise LockboxCommandError(
            f"export-noble-ssa0-tasks failed (rc={export_proc.returncode}): {export_proc.stderr.strip()}",
            returncode=export_proc.returncode,
            stdout=export_proc.stdout,
            stderr=export_proc.stderr,
        )

    if not (export_dir / "COMPLETE").is_file():
        raise LockboxCommandError(
            f"export-noble-ssa0-tasks did not create COMPLETE marker in {export_dir}",
            returncode=1,
            stdout=export_proc.stdout,
            stderr=export_proc.stderr,
        )

    manifest_path = export_dir / "manifest.json"
    public_tasks_path = export_dir / "public_tasks.json"
    export_receipt_path = export_dir / "export_receipt.json"
    ledger_path = population_dir / "lockbox_ledger.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    public_tasks = json.loads(public_tasks_path.read_text(encoding="utf-8"))
    export_receipt = json.loads(export_receipt_path.read_text(encoding="utf-8"))

    verify_stripped_public_tasks(public_tasks)

    return MintedLockbox(
        lockbox_id=lockbox_id,
        seed_domain=str(manifest["seed_domain"]),
        population_dir=population_dir,
        sealed_dir=sealed_dir,
        export_dir=export_dir,
        ledger_path=ledger_path,
        manifest_path=manifest_path,
        public_tasks_path=public_tasks_path,
        manifest=manifest,
        public_tasks=public_tasks,
        export_receipt=export_receipt,
        envlab_bin=binary,
    )


def build_submission_payload(
    *,
    lockbox_id: str,
    attempt_id: str,
    model_label: str,
    candidate_arm_id: str,
    candidate_sha256: str,
    root_arm_id: str,
    root_sha256: str,
    arms: Mapping[str, Sequence[Mapping[str, Any]]],
    extra_arms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a schema-valid `environment-lab.noble-ssa0-submission.v1` payload."""
    if not is_hex64(candidate_sha256):
        raise ValueError("candidate_sha256 must be 64 lowercase hex characters")
    if not is_hex64(root_sha256):
        raise ValueError("root_sha256 must be 64 lowercase hex characters")
    if candidate_arm_id not in arms:
        raise ValueError(f"candidate_arm_id {candidate_arm_id!r} missing from arms")
    if root_arm_id not in arms:
        raise ValueError(f"root_arm_id {root_arm_id!r} missing from arms")

    arm_list: list[dict[str, Any]] = []
    for arm_id, responses in arms.items():
        norm_resps: list[dict[str, Any]] = []
        for r in responses:
            norm_resps.append(
                {
                    "task_id": str(r["task_id"]),
                    "ssa_source": str(r["ssa_source"]),
                    "claimed_pass": bool(r.get("claimed_pass", False)),
                }
            )
        arm_list.append({"arm_id": str(arm_id), "responses": norm_resps})

    payload: dict[str, Any] = {
        "schema_version": SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": attempt_id,
        "model_label": model_label,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": candidate_sha256,
        "root_arm_id": root_arm_id,
        "root_sha256": root_sha256,
        "arms": arm_list,
    }
    if extra_arms:
        norm_extra: list[dict[str, Any]] = []
        for ea in extra_arms:
            sha = str(ea["model_sha256"])
            if not is_hex64(sha):
                raise ValueError(f"extra_arm {ea.get('arm_id')!r} model_sha256 must be 64 lowercase hex chars")
            norm_resps = [
                {
                    "task_id": str(r["task_id"]),
                    "ssa_source": str(r["ssa_source"]),
                    "claimed_pass": bool(r.get("claimed_pass", False)),
                }
                for r in ea["responses"]
            ]
            norm_extra.append(
                {
                    "arm_id": str(ea["arm_id"]),
                    "model_sha256": sha,
                    "responses": norm_resps,
                }
            )
        payload["extra_arms"] = norm_extra
    return payload


def grade_submissions(
    lockbox: MintedLockbox,
    submission: Mapping[str, Any] | str | Path,
    *,
    out_dir: str | Path,
    timestamp_utc: str | None = None,
    envlab_bin: str | Path | None = None,
    envlab_repo: Path = DEFAULT_ENVLAB_REPO,
    timeout_s: float = 60.0,
) -> GradedLockboxResult:
    """Grade candidate/root submissions against a single-use `noble-ssa/0` lockbox.

    Raises `LockboxReplayRefusedError` if the lockbox was already consumed (2nd replay).
    """
    binary = resolve_envlab_bin(envlab_bin or lockbox.envlab_bin, envlab_repo=envlab_repo)
    grade_out = Path(out_dir).resolve()
    grade_out.parent.mkdir(parents=True, exist_ok=True)

    tmp_sub_path: Path | None = None
    try:
        if isinstance(submission, (str, Path)):
            sub_path = Path(submission).resolve()
            sub_payload = json.loads(sub_path.read_text(encoding="utf-8"))
        else:
            sub_payload = dict(submission)
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".submission.json",
                dir=str(grade_out.parent),
                delete=False,
                encoding="utf-8",
            ) as fh:
                json.dump(sub_payload, fh, indent=2, sort_keys=True)
                tmp_sub_path = Path(fh.name)
            sub_path = tmp_sub_path

        cmd = [
            "grade-noble-ssa0-submission",
            "--submission",
            str(sub_path),
            "--lockbox-ledger",
            str(lockbox.ledger_path),
            "--population-dir",
            str(lockbox.population_dir),
            "--sealed-dir",
            str(lockbox.sealed_dir),
            "--out",
            str(grade_out),
        ]
        if timestamp_utc is not None:
            cmd.extend(["--timestamp", timestamp_utc])

        proc = _run_envlab(binary, cmd, timeout_s=timeout_s)
    finally:
        if tmp_sub_path is not None:
            try:
                tmp_sub_path.unlink()
            except OSError:
                pass

    if proc.returncode != 0:
        err_lower = proc.stderr.lower()
        if "already consumed" in err_lower or "2nd replay refused" in err_lower:
            raise LockboxReplayRefusedError(
                f"Single-use lockbox `{lockbox.lockbox_id}` refused 2nd replay (rc={proc.returncode}): "
                f"{proc.stderr.strip()}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        raise LockboxCommandError(
            f"grade-noble-ssa0-submission failed (rc={proc.returncode}): {proc.stderr.strip()}",
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    if not (grade_out / "COMPLETE").is_file():
        raise LockboxCommandError(
            f"grade-noble-ssa0-submission did not write COMPLETE marker in {grade_out}",
            returncode=1,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    verdict_raw = (grade_out / "aggregate_verdict.json").read_text(encoding="utf-8")
    verdict = json.loads(verdict_raw)
    receipt = json.loads((grade_out / "receipt.json").read_text(encoding="utf-8"))
    summary_md = (grade_out / "summary.md").read_text(encoding="utf-8")

    # Audit strictly aggregate-only verdict (zero per-task or hidden-vector leakage).
    if verdict.get("schema_version") != VERDICT_SCHEMA:
        raise LockboxZeroLeakError(
            f"unexpected verdict schema_version: {verdict.get('schema_version')!r}"
        )
    if verdict.get("zero_hidden_vector_leakage") is not True:
        raise LockboxZeroLeakError("verdict did not assert zero_hidden_vector_leakage=true")
    for task in lockbox.public_tasks.get("tasks", []):
        tid = task.get("task_id", "")
        if tid and tid in verdict_raw:
            raise LockboxZeroLeakError(
                f"verdict leaked per-task id `{tid}` (must be strictly aggregate-only)"
            )

    decision = str(verdict["decision"])
    return GradedLockboxResult(
        lockbox_id=lockbox.lockbox_id,
        attempt_id=str(sub_payload.get("attempt_id", "")),
        decision=decision,
        passed=(decision == "LOCKBOX_PASS"),
        grade_dir=grade_out,
        aggregate_verdict=verdict,
        receipt=receipt,
        summary_markdown=summary_md,
        returncode=proc.returncode,
    )


def audit_lockbox_calibration(
    verdict_path: str | Path,
    *,
    public_tasks_path: str | Path | None = None,
    lockbox_ledger_path: str | Path | None = None,
    baseline_arm: str | None = None,
    rule_kill_arm: str | None = None,
    rule_kill_rate: float | None = None,
    baseline_cost: float | None = None,
    reference_cost: float | None = None,
    headroom_ratio: float | None = None,
    min_baseline_rate: float | None = None,
    max_baseline_rate: float | None = None,
    max_rule_kill_rate: float | None = None,
    min_headroom: float | None = None,
    require_rule_kill: bool = False,
    require_consumed_ledger: bool = False,
    require_headroom: bool = False,
    out_dir: str | Path | None = None,
    envlab_bin: str | Path | None = None,
    envlab_repo: Path = DEFAULT_ENVLAB_REPO,
    timeout_s: float = 60.0,
) -> CalibrationAuditResult:
    """Audit an aggregate lockbox verdict against AGENTS.md §7.3 calibration & custody gates.

    Returns a structured `CalibrationAuditResult` both when `calibration_ready` is True (rc=0)
    and when calibration fails a gate such as `VOID_FLOOR` / `VOID_CEILING` / `VOID_RULE_SOLVABLE`
    (rc=1 with valid JSON report). Raises `LockboxCommandError` on CLI/parse/I/O failures.
    """
    binary = resolve_envlab_bin(envlab_bin, envlab_repo=envlab_repo)
    cmd: list[str] = [
        "audit-lockbox-calibration",
        "--verdict",
        str(Path(verdict_path).resolve()),
    ]
    if public_tasks_path is not None:
        cmd.extend(["--public-tasks", str(Path(public_tasks_path).resolve())])
    if lockbox_ledger_path is not None:
        cmd.extend(["--lockbox-ledger", str(Path(lockbox_ledger_path).resolve())])
    if baseline_arm is not None:
        cmd.extend(["--baseline-arm", baseline_arm])
    if rule_kill_arm is not None:
        cmd.extend(["--rule-kill-arm", rule_kill_arm])
    if rule_kill_rate is not None:
        cmd.extend(["--rule-kill-rate", f"{rule_kill_rate}"])
    if baseline_cost is not None:
        cmd.extend(["--baseline-cost", f"{baseline_cost}"])
    if reference_cost is not None:
        cmd.extend(["--reference-cost", f"{reference_cost}"])
    if headroom_ratio is not None:
        cmd.extend(["--headroom-ratio", f"{headroom_ratio}"])
    if min_baseline_rate is not None:
        cmd.extend(["--min-baseline-rate", f"{min_baseline_rate}"])
    if max_baseline_rate is not None:
        cmd.extend(["--max-baseline-rate", f"{max_baseline_rate}"])
    if max_rule_kill_rate is not None:
        cmd.extend(["--max-rule-kill-rate", f"{max_rule_kill_rate}"])
    if min_headroom is not None:
        cmd.extend(["--min-headroom", f"{min_headroom}"])
    if require_rule_kill:
        cmd.append("--require-rule-kill")
    if require_consumed_ledger:
        cmd.append("--require-consumed-ledger")
    if require_headroom:
        cmd.append("--require-headroom")

    resolved_out: Path | None = None
    if out_dir is not None:
        resolved_out = Path(out_dir).resolve()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--out", str(resolved_out)])

    proc = _run_envlab(binary, cmd, timeout_s=timeout_s)
    if proc.returncode not in (0, 1):
        raise LockboxCommandError(
            f"audit-lockbox-calibration failed (rc={proc.returncode}): {proc.stderr.strip()}",
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    summary_md: str | None = None
    if resolved_out is not None:
        audit_json_path = resolved_out / "calibration_audit.json"
        if not (resolved_out / "COMPLETE").is_file() or not audit_json_path.is_file():
            raise LockboxCommandError(
                f"audit-lockbox-calibration did not publish complete artifacts in {resolved_out}: "
                f"{proc.stderr.strip()}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        report = json.loads(audit_json_path.read_text(encoding="utf-8"))
        summary_md = (resolved_out / "summary.md").read_text(encoding="utf-8")
    else:
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise LockboxCommandError(
                f"audit-lockbox-calibration failed (rc={proc.returncode}): {proc.stderr.strip() or exc}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc

    if report.get("schema_version") != CALIBRATION_AUDIT_SCHEMA:
        raise LockboxZeroLeakError(
            f"unexpected calibration audit schema_version: {report.get('schema_version')!r}"
        )

    return CalibrationAuditResult(
        lockbox_id=str(report["lockbox_id"]),
        verdict=str(report["verdict"]),
        calibration_ready=bool(report["calibration_ready"]),
        difficulty_band_status=str(report["difficulty_band_status"]),
        rule_kill_status=str(report["rule_kill"]["status"]),
        zero_leak_status=str(report["zero_leak_status"]),
        ledger_status=str(report["single_use_ledger"]["status"]),
        second_replay_refused=bool(report["single_use_ledger"]["second_replay_refused"]),
        headroom_status=str(report["instruction_headroom"]["status"]),
        failed_gates=tuple(str(g) for g in report.get("failed_gates", ())),
        report=report,
        summary_markdown=summary_md,
        out_dir=resolved_out,
        returncode=proc.returncode,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bridge CLI for environment-lab blind single-use noble-ssa/0 lockbox."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mint = sub.add_parser("mint", help="Seal & export a blind single-use noble-ssa/0 lockbox.")
    p_mint.add_argument("--root", required=True, help="Directory under which to mint the lockbox.")
    p_mint.add_argument("--lockbox-id", default=DEFAULT_LOCKBOX_ID)
    p_mint.add_argument("--envlab-bin", default=None)

    p_grade = sub.add_parser("grade", help="Grade a submission JSON against a minted lockbox.")
    p_grade.add_argument("--root", required=True)
    p_grade.add_argument("--lockbox-id", default=DEFAULT_LOCKBOX_ID)
    p_grade.add_argument("--submission", required=True)
    p_grade.add_argument("--out", required=True)
    p_grade.add_argument("--timestamp", default=None)
    p_grade.add_argument("--envlab-bin", default=None)

    p_audit = sub.add_parser(
        "audit-calibration",
        help="Audit an aggregate lockbox verdict against AGENTS.md §7.3 calibration & custody gates.",
    )
    p_audit.add_argument("--verdict", required=True)
    p_audit.add_argument("--public-tasks", default=None)
    p_audit.add_argument("--lockbox-ledger", default=None)
    p_audit.add_argument("--baseline-arm", default=None)
    p_audit.add_argument("--rule-kill-arm", default=None)
    p_audit.add_argument("--rule-kill-rate", type=float, default=None)
    p_audit.add_argument("--baseline-cost", type=float, default=None)
    p_audit.add_argument("--reference-cost", type=float, default=None)
    p_audit.add_argument("--headroom-ratio", type=float, default=None)
    p_audit.add_argument("--min-baseline-rate", type=float, default=None)
    p_audit.add_argument("--max-baseline-rate", type=float, default=None)
    p_audit.add_argument("--max-rule-kill-rate", type=float, default=None)
    p_audit.add_argument("--min-headroom", type=float, default=None)
    p_audit.add_argument("--require-rule-kill", action="store_true")
    p_audit.add_argument("--require-consumed-ledger", action="store_true")
    p_audit.add_argument("--require-headroom", action="store_true")
    p_audit.add_argument("--out", default=None)
    p_audit.add_argument("--envlab-bin", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "audit-calibration":
        audit_res = audit_lockbox_calibration(
            args.verdict,
            public_tasks_path=args.public_tasks,
            lockbox_ledger_path=args.lockbox_ledger,
            baseline_arm=args.baseline_arm,
            rule_kill_arm=args.rule_kill_arm,
            rule_kill_rate=args.rule_kill_rate,
            baseline_cost=args.baseline_cost,
            reference_cost=args.reference_cost,
            headroom_ratio=args.headroom_ratio,
            min_baseline_rate=args.min_baseline_rate,
            max_baseline_rate=args.max_baseline_rate,
            max_rule_kill_rate=args.max_rule_kill_rate,
            min_headroom=args.min_headroom,
            require_rule_kill=args.require_rule_kill,
            require_consumed_ledger=args.require_consumed_ledger,
            require_headroom=args.require_headroom,
            out_dir=args.out,
            envlab_bin=args.envlab_bin,
        )
        print(json.dumps(audit_res.report, indent=2))
        return 0 if audit_res.calibration_ready else 1

    if args.cmd == "mint":
        minted = mint_lockbox(args.root, lockbox_id=args.lockbox_id, envlab_bin=args.envlab_bin)
        print(
            json.dumps(
                {
                    "lockbox_id": minted.lockbox_id,
                    "seed_domain": minted.seed_domain,
                    "total_episodes": minted.manifest["total_episodes"],
                    "public_tasks_path": str(minted.public_tasks_path),
                    "ledger_path": str(minted.ledger_path),
                    "expected_stripped": True,
                    "hidden_vectors_stripped": True,
                },
                indent=2,
            )
        )
        return 0

    root = Path(args.root).resolve()
    lockbox_id = args.lockbox_id
    population_dir = root / "population" / lockbox_id
    sealed_dir = root / "protected" / lockbox_id
    export_dir = root / "exported" / lockbox_id
    binary = resolve_envlab_bin(args.envlab_bin)
    minted = MintedLockbox(
        lockbox_id=lockbox_id,
        seed_domain=EXPECTED_SEED_DOMAIN,
        population_dir=population_dir,
        sealed_dir=sealed_dir,
        export_dir=export_dir,
        ledger_path=population_dir / "lockbox_ledger.json",
        manifest_path=export_dir / "manifest.json",
        public_tasks_path=export_dir / "public_tasks.json",
        manifest=json.loads((export_dir / "manifest.json").read_text(encoding="utf-8")),
        public_tasks=json.loads((export_dir / "public_tasks.json").read_text(encoding="utf-8")),
        export_receipt=json.loads((export_dir / "export_receipt.json").read_text(encoding="utf-8")),
        envlab_bin=binary,
    )
    res = grade_submissions(
        minted,
        Path(args.submission),
        out_dir=Path(args.out),
        timestamp_utc=args.timestamp,
        envlab_bin=binary,
    )
    print(json.dumps(res.aggregate_verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
