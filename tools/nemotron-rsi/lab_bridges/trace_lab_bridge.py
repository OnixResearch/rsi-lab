"""Bridge exporting NWSP-1 `SwarmRunReceipt` traces to `trace-lab` and invoking
the live Rust `trace-lab validate-nwsp1-trace` causal-hop validator.

Zero non-stdlib dependencies. Never mutates or writes into external repos;
writes bounded temporary JSON artifacts only inside `tempfile` (or an explicit
caller-provided output directory) and runs the compiled `trace-lab` CLI binary.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, is_dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping

NWSP1_TRACE_SCHEMA_V1 = "trace-lab.nwsp1-causal-hop-trace.v1"
NWSP1_REPORT_SCHEMA_V1 = "trace-lab.nwsp1-causal-hop-report.v1"
NWSP1_EPISODE_SET_SCHEMA_V1 = "trace-lab.nwsp1-episode-set.v1"
NWSP1_EPISODE_DIFF_REPORT_SCHEMA_V1 = "trace-lab.nwsp1-episode-diff-report.v1"
DEFAULT_MAX_WIRE_BYTES = 256
STRICT_U1_MAX_WIRE_BYTES = 64
DEFAULT_MIN_DISTINCTNESS_BP = 9000

# Exact fail-closed error codes emitted by `trace-lab validate-nwsp1-trace`.
E_TRACE_EMPTY_HOPS = "E_TRACE_EMPTY_HOPS"
E_TRACE_WIRE_CAP_CONFIG = "E_TRACE_WIRE_CAP_CONFIG"
E_TRACE_NON_MONOTONIC_HOP = "E_TRACE_NON_MONOTONIC_HOP"
E_TRACE_NON_MONOTONIC_ROUND = "E_TRACE_NON_MONOTONIC_ROUND"
E_TRACE_BROKEN_PARENT_CAUSALITY = "E_TRACE_BROKEN_PARENT_CAUSALITY"
E_TRACE_CAUSAL_ORDER = "E_TRACE_CAUSAL_ORDER"
E_TRACE_WIRE_OVERSIZED = "E_TRACE_WIRE_OVERSIZED"
E_TRACE_HIDDEN_ORACLE_LEAK = "E_TRACE_HIDDEN_ORACLE_LEAK"
E_TRACE_PROMOTE_WITHOUT_VERIFY_HASH = "E_TRACE_PROMOTE_WITHOUT_VERIFY_HASH"
E_TRACE_PROMOTE_UNVERIFIED_PUBLIC = "E_TRACE_PROMOTE_UNVERIFIED_PUBLIC"
E_TRACE_PROMOTE_HIDDEN_FAILED = "E_TRACE_PROMOTE_HIDDEN_FAILED"
E_TRACE_EDIT_WITHOUT_PASSING_VERIFY = "E_TRACE_EDIT_WITHOUT_PASSING_VERIFY"
E_TRACE_ROLE_OPCODE_MISMATCH = "E_TRACE_ROLE_OPCODE_MISMATCH"
E_TRACE_REJECTED_HOP_MISSING_ERROR = "E_TRACE_REJECTED_HOP_MISSING_ERROR"

# Exact fail-closed diagnostic alert codes emitted by `trace-lab diff-nwsp1-episodes`.
E_DIFF_EMPTY_EPISODE_SET = "E_DIFF_EMPTY_EPISODE_SET"
E_DIFF_BASELINE_TRACE_INVALID = "E_DIFF_BASELINE_TRACE_INVALID"
E_DIFF_CANDIDATE_TRACE_INVALID = "E_DIFF_CANDIDATE_TRACE_INVALID"
E_DIFF_CANDIDATE_ENTROPY_COLLAPSE = "E_DIFF_CANDIDATE_ENTROPY_COLLAPSE"
E_DIFF_CANDIDATE_PUBLIC_SMOKE_SKIP = "E_DIFF_CANDIDATE_PUBLIC_SMOKE_SKIP"
E_DIFF_CANDIDATE_ZERO_PATCH_EPISODES = "E_DIFF_CANDIDATE_ZERO_PATCH_EPISODES"

# Per-episode anomaly flag codes emitted inside `nwsp1_episode_diff.json`.
E_DIFF_ENTROPY_COLLAPSE = "E_DIFF_ENTROPY_COLLAPSE"
E_DIFF_PUBLIC_SMOKE_SKIP = "E_DIFF_PUBLIC_SMOKE_SKIP"
E_DIFF_ZERO_PATCH_EPISODE = "E_DIFF_ZERO_PATCH_EPISODE"
E_DIFF_TRACE_VALIDATION_FAILED = "E_DIFF_TRACE_VALIDATION_FAILED"
E_DIFF_HIDDEN_ORACLE_LEAK = "E_DIFF_HIDDEN_ORACLE_LEAK"
E_DIFF_WIRE_REJECTION = "E_DIFF_WIRE_REJECTION"

_FORBIDDEN_HIDDEN_KEYS = frozenset(
    {
        "hidden_ok",
        "hidden_checks",
        "hidden_expected",
        "hidden_passed",
        "hidden_test",
        "hidden_oracle",
    }
)


@dataclass(frozen=True)
class TraceLabValidationResult:
    """Structured result returned by the live `trace-lab validate-nwsp1-trace` CLI."""

    valid: bool
    exit_code: int
    verdict: str
    primary_issue: str | None
    error_codes: tuple[str, ...]
    violations: tuple[dict[str, Any], ...]
    trace_id: str
    task_id: str
    wire_mode: str
    max_wire_bytes: int
    accepted_hops: int
    rejected_hops: int
    max_accepted_wire_bytes: int
    hidden_oracle_leaked: bool
    verified_public_and_hidden: bool
    final_decision: str
    causal_chain_ops: tuple[str, ...]
    run_json: dict[str, Any]
    report_json: dict[str, Any] | None
    trace_lab_bin: str
    input_blake3: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceLabEpisodeDiffResult:
    """Structured result returned by the live `trace-lab diff-nwsp1-episodes` CLI."""

    clean: bool
    exit_code: int
    verdict: str
    primary_issue: str | None
    alert_codes: tuple[str, ...]
    baseline_alert_codes: tuple[str, ...]
    baseline_label: str
    candidate_label: str
    outcome_classification: str
    paired_count: int
    n11_both_pass: int
    n10_candidate_gains: int
    n01_candidate_regressions: int
    n00_both_fail: int
    net_gain: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    exact_mcnemar_p_one_sided: float
    gain_task_ids: tuple[str, ...]
    regression_task_ids: tuple[str, ...]
    candidate_entropy_collapsed: bool
    candidate_distinctness_rate: float
    candidate_collapsed_task_ids: tuple[str, ...]
    candidate_public_smoke_skip_count: int
    candidate_public_smoke_skip_task_ids: tuple[str, ...]
    candidate_zero_patch_episode_count: int
    candidate_zero_patch_task_ids: tuple[str, ...]
    baseline_rejected_hops: int
    candidate_rejected_hops: int
    wire_rejection_deltas: tuple[dict[str, Any], ...]
    regression_root_causes: dict[str, int]
    gain_resolved_baseline_causes: dict[str, int]
    run_json: dict[str, Any]
    report_json: dict[str, Any] | None
    summary_md: str
    trace_lab_bin: str
    baseline_blake3: str | None
    candidate_blake3: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Unsupported receipt object type: {type(obj).__name__}")


def export_swarm_receipt_to_trace(
    receipt: Any,
    *,
    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    strict_u1: bool = False,
    trace_id: str | None = None,
    hidden_oracle_leaked: bool = False,
) -> dict[str, Any]:
    """Convert an NWSP-1 `SwarmRunReceipt` (or its dict form) into a
    `trace-lab.nwsp1-causal-hop-trace.v1` JSON dictionary.
    """
    data = _coerce_mapping(receipt)
    task_id = str(data["task_id"])
    mode = str(data.get("mode", "swarm_3role"))
    receipt_sha256 = str(data.get("receipt_sha256", "")) or None
    public_passed = bool(data["public_passed"])
    hidden_passed = bool(data["hidden_passed"])
    final_decision = str(data["final_decision"])
    final_reason = str(data.get("final_reason", "UNSPECIFIED"))

    effective_strict = strict_u1 or max_wire_bytes <= STRICT_U1_MAX_WIRE_BYTES
    wire_mode = "u1_strict_64" if effective_strict else "json_256"
    resolved_cap = (
        min(int(max_wire_bytes), STRICT_U1_MAX_WIRE_BYTES)
        if strict_u1
        else int(max_wire_bytes)
    )

    resolved_trace_id = trace_id or (
        f"nwsp1-{task_id}-{receipt_sha256[:12]}"
        if receipt_sha256
        else f"nwsp1-{task_id}"
    )

    raw_hops = list(data.get("hops", ()))
    raw_frames = list(data.get("accepted_frames", ()))

    accepted_cursor = 0
    last_accepted_hop_index: int | None = None
    exported_hops: list[dict[str, Any]] = []
    any_hidden_leak = bool(hidden_oracle_leaked)

    for raw_hop in raw_hops:
        hop = _coerce_mapping(raw_hop)
        hop_index = int(hop["hop_index"])
        round_index = int(hop["round_index"])
        accepted = bool(hop["accepted"])
        op = hop.get("op")
        expected_op = hop.get("expected_op")
        wire_format = str(hop.get("wire_format") or ("u1" if effective_strict else "json"))
        wire_bytes = int(hop["raw_bytes"]) if "raw_bytes" in hop else int(hop["wire_bytes"])

        frame_dict: dict[str, Any] | None = None
        if accepted and accepted_cursor < len(raw_frames):
            frame_dict = _coerce_mapping(raw_frames[accepted_cursor])
            accepted_cursor += 1

        payload_keys = sorted(str(k) for k in frame_dict.keys()) if frame_dict else []
        hop_leaked = bool(hop.get("hidden_oracle_leaked", False))
        if (
            op in ("CLAIM", "DIAG", "COUNTEREXAMPLE", "PATCH_HINT")
            and any(k in _FORBIDDEN_HIDDEN_KEYS for k in payload_keys)
        ):
            hop_leaked = True
        if hop_leaked:
            any_hidden_leak = True

        entry: dict[str, Any] = {
            "hop_index": hop_index,
            "parent_hop_index": last_accepted_hop_index,
            "round_index": round_index,
            "sender_role": str(hop["sender_role"]),
            "receiver_role": str(hop["receiver_role"]),
            "op": str(op) if op is not None else None,
            "expected_op": str(expected_op) if expected_op is not None else None,
            "wire_format": wire_format,
            "wire_bytes": wire_bytes,
            "accepted": accepted,
            "error_code": str(hop["error_code"]) if hop.get("error_code") else None,
            "frame_sha256": str(hop["frame_sha256"]) if hop.get("frame_sha256") else None,
            "hidden_oracle_leaked": hop_leaked,
        }
        if payload_keys:
            entry["payload_keys"] = payload_keys
        if accepted and op == "VERIFY_HASH":
            if frame_dict is not None and "passed" in frame_dict and "hidden_ok" in frame_dict:
                entry["verify_passed"] = bool(frame_dict["passed"])
                entry["verify_hidden_ok"] = bool(frame_dict["hidden_ok"])
            elif "verify_passed" in hop and "verify_hidden_ok" in hop:
                entry["verify_passed"] = bool(hop["verify_passed"])
                entry["verify_hidden_ok"] = bool(hop["verify_hidden_ok"])
        if accepted and op == "VERDICT":
            if frame_dict is not None and "decision" in frame_dict:
                entry["verdict_decision"] = str(frame_dict["decision"])
            elif hop.get("verdict_decision"):
                entry["verdict_decision"] = str(hop["verdict_decision"])

        exported_hops.append(entry)
        if accepted:
            last_accepted_hop_index = hop_index

    trace_obj: dict[str, Any] = {
        "schema": NWSP1_TRACE_SCHEMA_V1,
        "trace_id": resolved_trace_id,
        "task_id": task_id,
        "mode": mode,
        "wire_mode": wire_mode,
        "max_wire_bytes": resolved_cap,
        "hidden_oracle_leaked": any_hidden_leak,
        "public_passed": public_passed,
        "hidden_passed": hidden_passed,
        "final_decision": final_decision,
        "final_reason": final_reason,
        "hops": exported_hops,
    }
    if receipt_sha256:
        trace_obj["receipt_sha256"] = receipt_sha256
    return trace_obj


def discover_trace_lab_bin(
    trace_lab_bin: str | Path | None = None,
    trace_lab_repo: str | Path | None = None,
) -> Path | None:
    """Locate a compiled `trace-lab` CLI binary without building or mutating repos."""
    candidates: list[Path] = []
    if trace_lab_bin is not None:
        candidates.append(Path(trace_lab_bin))

    env_bin = os.environ.get("TRACE_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "trace-lab")
        candidates.append(Path(cargo_target) / "debug" / "trace-lab")

    repo_root = (
        Path(trace_lab_repo)
        if trace_lab_repo is not None
        else Path.home() / "git" / "OnixResearch" / "trace-lab"
    )
    candidates.append(repo_root / "target" / "release" / "trace-lab")
    candidates.append(repo_root / "target" / "debug" / "trace-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "trace-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "trace-lab")

    which_bin = shutil.which("trace-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def validate_trace_with_trace_lab(
    trace: Mapping[str, Any],
    *,
    trace_lab_bin: str | Path | None = None,
    trace_lab_repo: str | Path | None = None,
    strict_u1: bool = False,
    max_wire_bytes: int | None = None,
    out_dir: str | Path | None = None,
    timeout_s: float = 30.0,
) -> TraceLabValidationResult:
    """Run the live `trace-lab validate-nwsp1-trace` Rust binary on a trace dict."""
    binary = discover_trace_lab_bin(
        trace_lab_bin=trace_lab_bin,
        trace_lab_repo=trace_lab_repo,
    )
    if binary is None:
        raise FileNotFoundError(
            "Compiled `trace-lab` binary not found. Build it in trace-lab via "
            "`cargo build --locked` or pass `trace_lab_bin=` / `TRACE_LAB_BIN`."
        )

    serialized = json.dumps(trace, indent=2, sort_keys=False).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="trace-lab-nwsp1-") as tmp:
        tmp_path = Path(tmp)
        input_file = tmp_path / "trace.json"
        input_file.write_bytes(serialized)

        run_out_dir = Path(out_dir) if out_dir is not None else (tmp_path / "out")

        cmd = [
            str(binary),
            "validate-nwsp1-trace",
            "--input",
            str(input_file),
        ]
        if strict_u1:
            cmd.append("--strict-u1")
        if max_wire_bytes is not None:
            cmd.extend(["--max-wire-bytes", str(int(max_wire_bytes))])
        cmd.extend(["--out", str(run_out_dir)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        run_json_path = run_out_dir / "run.json"
        report_json_path = run_out_dir / "nwsp1_validation.json"

        run_json: dict[str, Any] = {}
        report_json: dict[str, Any] | None = None
        if run_json_path.is_file():
            run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
        if report_json_path.is_file():
            report_json = json.loads(report_json_path.read_text(encoding="utf-8"))

        verdict = str(run_json.get("verdict") or proc.stdout.strip() or "error")
        primary_issue = (
            str(run_json["issue"]) if run_json.get("issue") is not None else None
        )
        error_codes = tuple(str(c) for c in (run_json.get("error_codes") or ()))
        violations = tuple(
            dict(v) for v in ((report_json or {}).get("violations") or ())
        )
        causal_chain_ops = tuple(
            str(op) for op in ((report_json or {}).get("causal_chain_ops") or ())
        )

        return TraceLabValidationResult(
            valid=(proc.returncode == 0 and verdict == "valid"),
            exit_code=int(proc.returncode),
            verdict=verdict,
            primary_issue=primary_issue,
            error_codes=error_codes,
            violations=violations,
            trace_id=str(run_json.get("trace_id") or trace.get("trace_id", "")),
            task_id=str(run_json.get("task_id") or trace.get("task_id", "")),
            wire_mode=str(run_json.get("wire_mode") or trace.get("wire_mode", "")),
            max_wire_bytes=int(
                run_json.get("max_wire_bytes") or trace.get("max_wire_bytes", 0)
            ),
            accepted_hops=int(run_json.get("accepted_hops", 0)),
            rejected_hops=int(run_json.get("rejected_hops", 0)),
            max_accepted_wire_bytes=int(run_json.get("max_accepted_wire_bytes", 0)),
            hidden_oracle_leaked=bool(run_json.get("hidden_oracle_leaked", False)),
            verified_public_and_hidden=bool(
                run_json.get("verified_public_and_hidden", False)
            ),
            final_decision=str(
                run_json.get("final_decision") or trace.get("final_decision", "")
            ),
            causal_chain_ops=causal_chain_ops,
            run_json=run_json,
            report_json=report_json,
            trace_lab_bin=str(binary),
            input_blake3=(
                str(run_json["input_blake3"])
                if run_json.get("input_blake3") is not None
                else None
            ),
        )


def validate_swarm_receipt(
    receipt: Any,
    *,
    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    strict_u1: bool = False,
    trace_id: str | None = None,
    hidden_oracle_leaked: bool = False,
    trace_lab_bin: str | Path | None = None,
    trace_lab_repo: str | Path | None = None,
    out_dir: str | Path | None = None,
    timeout_s: float = 30.0,
) -> TraceLabValidationResult:
    """Export a `SwarmRunReceipt` to `trace-lab` JSON and validate it live."""
    trace = export_swarm_receipt_to_trace(
        receipt,
        max_wire_bytes=max_wire_bytes,
        strict_u1=strict_u1,
        trace_id=trace_id,
        hidden_oracle_leaked=hidden_oracle_leaked,
    )
    return validate_trace_with_trace_lab(
        trace,
        trace_lab_bin=trace_lab_bin,
        trace_lab_repo=trace_lab_repo,
        strict_u1=strict_u1,
        max_wire_bytes=max_wire_bytes if not strict_u1 else None,
        out_dir=out_dir,
        timeout_s=timeout_s,
    )


def export_swarm_receipts_to_episode_set(
    receipts: Iterable[Any],
    *,
    label: str,
    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    strict_u1: bool = False,
) -> dict[str, Any]:
    """Export an iterable of `SwarmRunReceipt` objects (or pre-exported NWSP-1 trace
    dicts) into a `trace-lab.nwsp1-episode-set.v1` JSON dictionary.
    """
    if not label:
        raise ValueError("Episode set label must be non-empty")

    episodes: list[dict[str, Any]] = []
    for item in receipts:
        if isinstance(item, Mapping) and item.get("schema") == NWSP1_TRACE_SCHEMA_V1:
            episodes.append(dict(item))
        else:
            episodes.append(
                export_swarm_receipt_to_trace(
                    item,
                    max_wire_bytes=max_wire_bytes,
                    strict_u1=strict_u1,
                )
            )
    return {
        "schema": NWSP1_EPISODE_SET_SCHEMA_V1,
        "label": str(label),
        "episodes": episodes,
    }


def diff_episode_sets_with_trace_lab(
    baseline_set: Mapping[str, Any],
    candidate_set: Mapping[str, Any],
    *,
    trace_lab_bin: str | Path | None = None,
    trace_lab_repo: str | Path | None = None,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    strict_u1: bool = False,
    max_wire_bytes: int | None = None,
    min_distinctness_bp: int = DEFAULT_MIN_DISTINCTNESS_BP,
    out_dir: str | Path | None = None,
    timeout_s: float = 30.0,
) -> TraceLabEpisodeDiffResult:
    """Run the live `trace-lab diff-nwsp1-episodes` Rust binary on two episode sets."""
    binary = discover_trace_lab_bin(
        trace_lab_bin=trace_lab_bin,
        trace_lab_repo=trace_lab_repo,
    )
    if binary is None:
        raise FileNotFoundError(
            "Compiled `trace-lab` binary not found. Build it in trace-lab via "
            "`cargo build --release --locked` or pass `trace_lab_bin=` / `TRACE_LAB_BIN`."
        )

    base_bytes = json.dumps(baseline_set, indent=2, sort_keys=False).encode("utf-8")
    cand_bytes = json.dumps(candidate_set, indent=2, sort_keys=False).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="trace-lab-nwsp1-diff-") as tmp:
        tmp_path = Path(tmp)
        base_file = tmp_path / "baseline.json"
        cand_file = tmp_path / "candidate.json"
        base_file.write_bytes(base_bytes)
        cand_file.write_bytes(cand_bytes)

        run_out_dir = Path(out_dir) if out_dir is not None else (tmp_path / "out")

        cmd = [
            str(binary),
            "diff-nwsp1-episodes",
            "--baseline",
            str(base_file),
            "--candidate",
            str(cand_file),
            "--min-distinctness-bp",
            str(int(min_distinctness_bp)),
        ]
        if baseline_label is not None:
            cmd.extend(["--baseline-label", str(baseline_label)])
        if candidate_label is not None:
            cmd.extend(["--candidate-label", str(candidate_label)])
        if strict_u1:
            cmd.append("--strict-u1")
        if max_wire_bytes is not None:
            cmd.extend(["--max-wire-bytes", str(int(max_wire_bytes))])
        cmd.extend(["--out", str(run_out_dir)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        run_json_path = run_out_dir / "run.json"
        report_json_path = run_out_dir / "nwsp1_episode_diff.json"
        summary_md_path = run_out_dir / "summary.md"

        run_json: dict[str, Any] = {}
        report_json: dict[str, Any] | None = None
        summary_md = ""
        if run_json_path.is_file():
            run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
        if report_json_path.is_file():
            report_json = json.loads(report_json_path.read_text(encoding="utf-8"))
        if summary_md_path.is_file():
            summary_md = summary_md_path.read_text(encoding="utf-8")

        paired = (report_json or {}).get("paired") or {}
        cand_arm = (report_json or {}).get("candidate") or {}
        cand_entropy = cand_arm.get("entropy_collapse") or {}
        cand_skip = cand_arm.get("public_smoke_skip") or {}

        verdict = str(run_json.get("verdict") or proc.stdout.strip() or "error")
        primary_issue = (
            str(run_json["issue"]) if run_json.get("issue") is not None else None
        )
        alert_codes = tuple(str(c) for c in (run_json.get("alert_codes") or ()))
        baseline_alert_codes = tuple(
            str(c) for c in (run_json.get("baseline_alert_codes") or ())
        )
        wire_deltas = tuple(
            dict(d) for d in ((report_json or {}).get("wire_rejection_deltas") or ())
        )
        reg_causes = {
            str(k): int(v)
            for k, v in ((report_json or {}).get("regression_root_causes") or {}).items()
        }
        gain_causes = {
            str(k): int(v)
            for k, v in (
                (report_json or {}).get("gain_resolved_baseline_causes") or {}
            ).items()
        }

        return TraceLabEpisodeDiffResult(
            clean=(proc.returncode == 0 and verdict == "clean"),
            exit_code=int(proc.returncode),
            verdict=verdict,
            primary_issue=primary_issue,
            alert_codes=alert_codes,
            baseline_alert_codes=baseline_alert_codes,
            baseline_label=str(
                run_json.get("baseline_label")
                or baseline_label
                or baseline_set.get("label", "")
            ),
            candidate_label=str(
                run_json.get("candidate_label")
                or candidate_label
                or candidate_set.get("label", "")
            ),
            outcome_classification=str(
                run_json.get("outcome_classification")
                or paired.get("outcome_classification", "no_paired_episodes")
            ),
            paired_count=int(run_json.get("paired_count", 0)),
            n11_both_pass=int(run_json.get("n11_both_pass", 0)),
            n10_candidate_gains=int(run_json.get("n10_candidate_gains", 0)),
            n01_candidate_regressions=int(run_json.get("n01_candidate_regressions", 0)),
            n00_both_fail=int(run_json.get("n00_both_fail", 0)),
            net_gain=int(run_json.get("net_gain", 0)),
            baseline_pass_rate=float(run_json.get("baseline_pass_rate", 0.0)),
            candidate_pass_rate=float(run_json.get("candidate_pass_rate", 0.0)),
            exact_mcnemar_p_one_sided=float(
                run_json.get("exact_mcnemar_p_one_sided", 1.0)
            ),
            gain_task_ids=tuple(str(t) for t in (paired.get("gain_task_ids") or ())),
            regression_task_ids=tuple(
                str(t) for t in (paired.get("regression_task_ids") or ())
            ),
            candidate_entropy_collapsed=bool(
                run_json.get("candidate_entropy_collapsed", False)
            ),
            candidate_distinctness_rate=float(
                run_json.get("candidate_distinctness_rate", 1.0)
            ),
            candidate_collapsed_task_ids=tuple(
                str(t) for t in (cand_entropy.get("collapsed_task_ids") or ())
            ),
            candidate_public_smoke_skip_count=int(
                run_json.get("candidate_public_smoke_skip_count", 0)
            ),
            candidate_public_smoke_skip_task_ids=tuple(
                str(t) for t in (cand_skip.get("public_smoke_skip_task_ids") or ())
            ),
            candidate_zero_patch_episode_count=int(
                run_json.get("candidate_zero_patch_episode_count", 0)
            ),
            candidate_zero_patch_task_ids=tuple(
                str(t) for t in (cand_skip.get("zero_patch_task_ids") or ())
            ),
            baseline_rejected_hops=int(run_json.get("baseline_rejected_hops", 0)),
            candidate_rejected_hops=int(run_json.get("candidate_rejected_hops", 0)),
            wire_rejection_deltas=wire_deltas,
            regression_root_causes=reg_causes,
            gain_resolved_baseline_causes=gain_causes,
            run_json=run_json,
            report_json=report_json,
            summary_md=summary_md,
            trace_lab_bin=str(binary),
            baseline_blake3=(
                str(run_json["baseline_blake3"])
                if run_json.get("baseline_blake3") is not None
                else None
            ),
            candidate_blake3=(
                str(run_json["candidate_blake3"])
                if run_json.get("candidate_blake3") is not None
                else None
            ),
        )


def diff_swarm_receipts(
    baseline_receipts: Iterable[Any],
    candidate_receipts: Iterable[Any],
    *,
    baseline_label: str = "G0*",
    candidate_label: str = "G1",
    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    strict_u1: bool = False,
    min_distinctness_bp: int = DEFAULT_MIN_DISTINCTNESS_BP,
    trace_lab_bin: str | Path | None = None,
    trace_lab_repo: str | Path | None = None,
    out_dir: str | Path | None = None,
    timeout_s: float = 30.0,
) -> TraceLabEpisodeDiffResult:
    """Export two sequences of `SwarmRunReceipt` (or NWSP-1 traces) and diff them live."""
    baseline_set = export_swarm_receipts_to_episode_set(
        baseline_receipts,
        label=baseline_label,
        max_wire_bytes=max_wire_bytes,
        strict_u1=strict_u1,
    )
    candidate_set = export_swarm_receipts_to_episode_set(
        candidate_receipts,
        label=candidate_label,
        max_wire_bytes=max_wire_bytes,
        strict_u1=strict_u1,
    )
    return diff_episode_sets_with_trace_lab(
        baseline_set,
        candidate_set,
        trace_lab_bin=trace_lab_bin,
        trace_lab_repo=trace_lab_repo,
        strict_u1=strict_u1,
        max_wire_bytes=max_wire_bytes if not strict_u1 else None,
        min_distinctness_bp=min_distinctness_bp,
        out_dir=out_dir,
        timeout_s=timeout_s,
    )


def _load_episode_set_file(
    path: Path,
    *,
    default_label: str,
    max_wire_bytes: int,
    strict_u1: bool,
) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and raw.get("schema") == NWSP1_EPISODE_SET_SCHEMA_V1:
        return dict(raw)
    if isinstance(raw, list):
        return export_swarm_receipts_to_episode_set(
            raw,
            label=default_label,
            max_wire_bytes=max_wire_bytes,
            strict_u1=strict_u1,
        )
    raise ValueError(
        f"Unsupported episode-set JSON in {path}: expected {NWSP1_EPISODE_SET_SCHEMA_V1} object or list of receipts"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export NWSP-1 SwarmRunReceipt traces to trace-lab format and run live "
            "`trace-lab validate-nwsp1-trace` or `trace-lab diff-nwsp1-episodes`."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to single SwarmRunReceipt JSON (or already-exported nwsp1 trace JSON).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Path to baseline episode-set JSON (or list of SwarmRunReceipts) for diff mode.",
    )
    parser.add_argument(
        "--candidate",
        default=None,
        help="Path to candidate episode-set JSON (or list of SwarmRunReceipts) for diff mode.",
    )
    parser.add_argument(
        "--baseline-label",
        default=None,
        help="Optional baseline arm label override for diff mode (e.g. G0*).",
    )
    parser.add_argument(
        "--candidate-label",
        default=None,
        help="Optional candidate arm label override for diff mode (e.g. G1).",
    )
    parser.add_argument(
        "--min-distinctness-bp",
        type=int,
        default=DEFAULT_MIN_DISTINCTNESS_BP,
        help="Minimum multi-round distinctness in basis points (default: 9000 = 90%%).",
    )
    parser.add_argument(
        "--strict-u1",
        action="store_true",
        help="Enforce strict <=64 B U1-Typed wire mode.",
    )
    parser.add_argument(
        "--max-wire-bytes",
        type=int,
        default=DEFAULT_MAX_WIRE_BYTES,
        help="Maximum allowed accepted wire bytes (default: 256; 64 for strict U1).",
    )
    parser.add_argument(
        "--trace-lab-bin",
        default=None,
        help="Optional explicit path to compiled trace-lab binary.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional fresh output directory for trace-lab artifacts.",
    )
    args = parser.parse_args(argv)

    if args.baseline is not None or args.candidate is not None:
        if args.input is not None:
            parser.error("--input cannot be combined with --baseline/--candidate")
        if args.baseline is None or args.candidate is None:
            parser.error("Diff mode requires both --baseline and --candidate")
        base_set = _load_episode_set_file(
            Path(args.baseline),
            default_label=args.baseline_label or "baseline",
            max_wire_bytes=args.max_wire_bytes,
            strict_u1=args.strict_u1,
        )
        cand_set = _load_episode_set_file(
            Path(args.candidate),
            default_label=args.candidate_label or "candidate",
            max_wire_bytes=args.max_wire_bytes,
            strict_u1=args.strict_u1,
        )
        diff_res = diff_episode_sets_with_trace_lab(
            base_set,
            cand_set,
            trace_lab_bin=args.trace_lab_bin,
            baseline_label=args.baseline_label,
            candidate_label=args.candidate_label,
            strict_u1=args.strict_u1,
            max_wire_bytes=args.max_wire_bytes if not args.strict_u1 else None,
            min_distinctness_bp=args.min_distinctness_bp,
            out_dir=args.out,
        )
        print(json.dumps(diff_res.to_dict(), indent=2, sort_keys=True))
        return diff_res.exit_code

    if args.input is None:
        parser.error("Provide --input for single-trace validation or --baseline + --candidate for diff mode")

    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if raw.get("schema") == NWSP1_TRACE_SCHEMA_V1:
        trace = raw
    else:
        trace = export_swarm_receipt_to_trace(
            raw,
            max_wire_bytes=args.max_wire_bytes,
            strict_u1=args.strict_u1,
        )

    res = validate_trace_with_trace_lab(
        trace,
        trace_lab_bin=args.trace_lab_bin,
        strict_u1=args.strict_u1,
        max_wire_bytes=args.max_wire_bytes if not args.strict_u1 else None,
        out_dir=args.out,
    )
    print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    return res.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
