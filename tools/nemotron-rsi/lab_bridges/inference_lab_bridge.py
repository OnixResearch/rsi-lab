#!/usr/bin/env python3
"""Python bridge to `OnixResearch/inference-lab` (`nemotron-ssm-rsi`).

Invokes the compiled pure-Rust `inference-lab` binary to execute:
1. Deterministic batch-jitter audit across concurrency tiers `1, 4, 8`
   (catching Mamba-2 continuous-batching regressions like Spark vLLM 8x
   shifting `r32` Solo from `14/24` to `9/24`),
2. Delta hot-reload latency benchmark contract (`< 10s` p95 SLA vs cold
   container reload, retaining failed trials and checking weight digest
   parity + incarnation freshness),
3. `Nemotron-Latent-v1` Mamba-2 SSM-state snapshot/norm-match/placebo-shuffle/
   counterfactual-swap/inject contract (enforcing Nemotron-3.5-Lightning's
   23-layer Mamba-2 topology, L2 norm matching <= 1e-4, and bounded gain),
4. Independent Python-side SHA-256 verification of `manifest.json` + 0-byte
   `COMPLETE` marker, plus offline `dry_run=True` command/payload planning.

Zero non-stdlib dependencies. Never touches Spark GPUs or mutates external repos.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

# Exact Nemotron-3.5-Lightning-30B-A3B Mamba-2 layer indices (23 of 52 layers).
NEMOTRON_MAMBA2_LAYERS: tuple[int, ...] = (
    0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50,
)
NEMOTRON_ATTN_LAYERS: tuple[int, ...] = (5, 12, 19, 26, 33, 42)
DEFAULT_HOT_RELOAD_TARGET_MS = 10_000.0
EXIT_CODE_GATE_REJECTED = 3

# Exact fail-closed error codes emitted by `inference-lab nemotron-ssm-rsi`.
E_JITTER_EMPTY_SAMPLES = "E_JITTER_EMPTY_SAMPLES"
E_JITTER_CAPACITY_EXCEEDED = "E_JITTER_CAPACITY_EXCEEDED"
E_JITTER_MISSING_B1_REFERENCE = "E_JITTER_MISSING_B1_REFERENCE"
E_JITTER_DUPLICATE_TASK_TIER = "E_JITTER_DUPLICATE_TASK_TIER"
E_JITTER_TASK_SET_MISMATCH = "E_JITTER_TASK_SET_MISMATCH"
E_JITTER_NON_FINITE_METRIC = "E_JITTER_NON_FINITE_METRIC"
E_JITTER_TOKEN_DIVERGENCE = "E_JITTER_TOKEN_DIVERGENCE"
E_JITTER_PASS_RATE_DROP = "E_JITTER_PASS_RATE_DROP"
E_JITTER_LOGIT_MAX_ABS_EXCEEDED = "E_JITTER_LOGIT_MAX_ABS_EXCEEDED"

E_RELOAD_EMPTY_TRIALS = "E_RELOAD_EMPTY_TRIALS"
E_RELOAD_CAPACITY_EXCEEDED = "E_RELOAD_CAPACITY_EXCEEDED"
E_RELOAD_MISSING_COLD_BASELINE = "E_RELOAD_MISSING_COLD_BASELINE"
E_RELOAD_MISSING_DELTA_CANDIDATE = "E_RELOAD_MISSING_DELTA_CANDIDATE"
E_RELOAD_INVALID_TIMING = "E_RELOAD_INVALID_TIMING"
E_RELOAD_EXCEEDS_10S_TARGET = "E_RELOAD_EXCEEDS_10S_TARGET"
E_RELOAD_NO_SPEEDUP_OVER_COLD = "E_RELOAD_NO_SPEEDUP_OVER_COLD"
E_RELOAD_WEIGHT_DIGEST_MISMATCH = "E_RELOAD_WEIGHT_DIGEST_MISMATCH"
E_RELOAD_STALE_INCARNATION = "E_RELOAD_STALE_INCARNATION"
E_RELOAD_HEALTH_PROBE_FAILED = "E_RELOAD_HEALTH_PROBE_FAILED"

E_SSM_EMPTY_SNAPSHOT = "E_SSM_EMPTY_SNAPSHOT"
E_SSM_CAPACITY_EXCEEDED = "E_SSM_CAPACITY_EXCEEDED"
E_SSM_NON_MAMBA_LAYER = "E_SSM_NON_MAMBA_LAYER"
E_SSM_DUPLICATE_LAYER = "E_SSM_DUPLICATE_LAYER"
E_SSM_SHAPE_MISMATCH = "E_SSM_SHAPE_MISMATCH"
E_SSM_NON_FINITE_VALUE = "E_SSM_NON_FINITE_VALUE"
E_SSM_ZERO_NORM_STATE = "E_SSM_ZERO_NORM_STATE"
E_SSM_NORM_MISMATCH = "E_SSM_NORM_MISMATCH"
E_SSM_COUNTERFACTUAL_FIXED_POINT = "E_SSM_COUNTERFACTUAL_FIXED_POINT"
E_SSM_COUNTERFACTUAL_NOT_PERMUTATION = "E_SSM_COUNTERFACTUAL_NOT_PERMUTATION"
E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH = "E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH"
E_SSM_LAYER_SET_MISMATCH = "E_SSM_LAYER_SET_MISMATCH"
E_SSM_EXCESSIVE_INJECTION_GAIN = "E_SSM_EXCESSIVE_INJECTION_GAIN"
E_SSM_INVALID_DIGEST = "E_SSM_INVALID_DIGEST"
E_SSM_WIRE_BUDGET_EXCEEDED = "E_SSM_WIRE_BUDGET_EXCEEDED"

VALID_SSM_ARMS = frozenset(
    {
        "none",
        "active_transfer",
        "placebo_norm_matched",
        "counterfactual_swap",
        "equal_bandwidth_text",
        "blend_with_zeros",
    }
)
VALID_CONV_STATE_POLICIES = frozenset({"zero_scout_leak", "matched_all_arms"})
VALID_INJECTION_POINTS = frozenset({"pre_prefill_t0", "post_prefill_blend"})


class InferenceLabGateError(RuntimeError):
    """Raised when `inference-lab` fails closed on a contract gate with `fail_on_reject=True`."""

    def __init__(self, message: str, result: Any) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class InferenceLabHarnessResult:
    """Structured receipt from `inference-lab nemotron-ssm-rsi --out ...`."""

    ok: bool
    returncode: int
    dry_run: bool
    complete_marker_exists: bool
    manifest_verified: bool
    execution_class: str
    jitter_pass_verdict: str
    jitter_spark_r32_verdict: str
    hot_reload_verdict: str
    ssm_valid_arm_count: int
    negative_controls_rejected: int
    negative_controls_total: int
    out_dir: str
    binary_path: str
    planned_command: tuple[str, ...] = ()
    results: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "dry_run": self.dry_run,
            "complete_marker_exists": self.complete_marker_exists,
            "manifest_verified": self.manifest_verified,
            "execution_class": self.execution_class,
            "jitter_pass_verdict": self.jitter_pass_verdict,
            "jitter_spark_r32_verdict": self.jitter_spark_r32_verdict,
            "hot_reload_verdict": self.hot_reload_verdict,
            "ssm_valid_arm_count": self.ssm_valid_arm_count,
            "negative_controls_rejected": self.negative_controls_rejected,
            "negative_controls_total": self.negative_controls_total,
        }


@dataclass(frozen=True)
class BatchJitterAuditResult:
    """Structured receipt from `inference-lab nemotron-ssm-rsi --audit-batch-jitter`."""

    ok: bool
    verdict: str
    returncode: int
    dry_run: bool
    complete_marker_exists: bool
    manifest_verified: bool
    run_id: str
    recommended_max_concurrency: int
    b1_pass_count: int
    b1_total_tasks: int
    error_codes: tuple[str, ...]
    detail: str
    audit_digest_sha256: str
    tiers: tuple[dict[str, Any], ...]
    out_dir: str
    binary_path: str
    planned_command: tuple[str, ...] = ()
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HotReloadBenchmarkResult:
    """Structured receipt from `inference-lab nemotron-ssm-rsi --bench-hot-reload`."""

    ok: bool
    verdict: str
    returncode: int
    dry_run: bool
    complete_marker_exists: bool
    manifest_verified: bool
    run_id: str
    target_max_p95_ms: float
    cold_p50_ms: float | None
    delta_swap_p50_ms: float | None
    delta_swap_p95_ms: float | None
    speedup_vs_cold: float | None
    error_codes: tuple[str, ...]
    detail: str
    benchmark_digest_sha256: str
    mode_summaries: tuple[dict[str, Any], ...]
    out_dir: str
    binary_path: str
    planned_command: tuple[str, ...] = ()
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SsmStateContractResult:
    """Structured receipt from `inference-lab nemotron-ssm-rsi --validate-ssm-state`."""

    ok: bool
    verdict: str
    returncode: int
    dry_run: bool
    complete_marker_exists: bool
    manifest_verified: bool
    request_id: str
    arm: str
    alpha: float
    filler_tokens: int
    total_wire_bytes: int
    max_norm_match_abs_err: float
    mean_sender_vs_injected_cosine: float
    error_codes: tuple[str, ...]
    detail: str
    receipt_digest_sha256: str
    layer_metrics: tuple[dict[str, Any], ...]
    out_dir: str
    binary_path: str
    planned_command: tuple[str, ...] = ()
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    conv_state_policy: str = "zero_scout_leak"
    injection_point: str = "post_prefill_blend"
    filler_corpus_sha256: str | None = None
    raw_tensor_sha256: str | None = None
    max_wire_bytes: int | None = None
    max_norm_match_rel_err: float = 0.0
    max_head_norm_match_rel_err: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_inference_lab_bin(
    explicit_bin: str | Path | None = None,
    inference_lab_repo: str | Path | None = None,
) -> Path:
    """Locate the compiled `inference-lab` binary deterministically without building."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(Path(explicit_bin))
    env_bin = os.environ.get("INFERENCE_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "inference-lab")
        candidates.append(Path(cargo_target) / "debug" / "inference-lab")

    repo_root = (
        Path(inference_lab_repo)
        if inference_lab_repo is not None
        else Path.home() / "git" / "OnixResearch" / "inference-lab"
    )
    candidates.append(repo_root / "target" / "release" / "inference-lab")
    candidates.append(repo_root / "target" / "debug" / "inference-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "inference-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "inference-lab")

    which_bin = shutil.which("inference-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `inference-lab` binary. Build it in "
        f"{repo_root} via `nix develop -c cargo build --release --locked` "
        "or set INFERENCE_LAB_BIN."
    )


def verify_manifest_sha256(out_dir: str | Path) -> bool:
    """Independently verify `manifest.json` file SHA-256 digests and 0-byte `COMPLETE` marker.

    Fails closed if `results.json` is not explicitly listed and verified in `manifest.json`.
    """
    root = Path(out_dir)
    manifest_path = root / "manifest.json"
    complete_path = root / "COMPLETE"
    if not manifest_path.is_file() or not complete_path.is_file():
        return False
    if complete_path.stat().st_size != 0:
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        return False
    seen_names: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            return False
        name = entry.get("name")
        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or name in seen_names
            or not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or not all(ch in "0123456789abcdef" for ch in expected_sha)
            or not isinstance(expected_bytes, int)
            or expected_bytes < 0
        ):
            return False
        seen_names.add(name)
        file_path = root / name
        if not file_path.is_file():
            return False
        raw = file_path.read_bytes()
        if len(raw) != expected_bytes:
            return False
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            return False
    if "results.json" not in seen_names:
        return False
    return True


def _resolve_bin_or_dry(
    explicit_bin: str | Path | None,
    inference_lab_repo: str | Path | None,
    dry_run: bool,
) -> Path:
    if dry_run:
        try:
            return find_inference_lab_bin(explicit_bin, inference_lab_repo)
        except FileNotFoundError:
            return Path(explicit_bin) if explicit_bin is not None else Path("inference-lab")
    return find_inference_lab_bin(explicit_bin, inference_lab_repo)


def run_nemotron_ssm_harness(
    *,
    out_dir: str | Path | None = None,
    inference_lab_bin: str | Path | None = None,
    inference_lab_repo: str | Path | None = None,
    dry_run: bool = False,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> InferenceLabHarnessResult:
    """Run the bounded contract harness `inference-lab nemotron-ssm-rsi --out ...`."""
    binary = _resolve_bin_or_dry(inference_lab_bin, inference_lab_repo, dry_run)
    if dry_run:
        target_str = str(out_dir) if out_dir is not None else "<fresh-temp-out>"
        cmd = (str(binary), "nemotron-ssm-rsi", "--out", target_str)
        return InferenceLabHarnessResult(
            ok=True,
            returncode=0,
            dry_run=True,
            complete_marker_exists=False,
            manifest_verified=False,
            execution_class="dry_run",
            jitter_pass_verdict="DRY_RUN",
            jitter_spark_r32_verdict="DRY_RUN",
            hot_reload_verdict="DRY_RUN",
            ssm_valid_arm_count=0,
            negative_controls_rejected=0,
            negative_controls_total=0,
            out_dir=target_str,
            binary_path=str(binary),
            planned_command=cmd,
        )

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    if out_dir is None:
        temp_parent = tempfile.TemporaryDirectory(prefix="inference-lab-harness-")
        target_out = Path(temp_parent.name) / "nemotron-ssm-rsi"
    else:
        target_out = Path(out_dir)

    cmd = [str(binary), "nemotron-ssm-rsi", "--out", str(target_out)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        complete_exists = (target_out / "COMPLETE").is_file()
        manifest_ok = verify_manifest_sha256(target_out)
        results_path = target_out / "results.json"
        manifest_path = target_out / "manifest.json"
        results = (
            json.loads(results_path.read_text(encoding="utf-8"))
            if results_path.is_file()
            else {}
        )
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )

        jitter_pass_v = str(results.get("batch_jitter_pass", {}).get("verdict", "ERROR"))
        jitter_reg_v = str(
            results.get("batch_jitter_spark_r32_regression", {}).get("verdict", "ERROR")
        )
        hot_reload_v = str(results.get("hot_reload_benchmark", {}).get("verdict", "ERROR"))
        ssm_arms = list(results.get("ssm_arm_receipts", ()))
        ssm_valid = sum(1 for a in ssm_arms if bool(a.get("valid", False)))
        neg_controls = list(results.get("negative_controls", ()))
        neg_rejected = sum(1 for c in neg_controls if c.get("outcome") != "accepted")

        ok = (
            proc.returncode == 0
            and complete_exists
            and manifest_ok
            and jitter_pass_v == "PASS_DETERMINISTIC"
            and jitter_reg_v == "FAIL_BATCH_JITTER_DIVERGENCE"
            and hot_reload_v == "PASS_UNDER_TARGET"
            and ssm_valid == len(ssm_arms)
            and ssm_valid >= 6
            and neg_rejected == len(neg_controls)
            and len(neg_controls) > 0
        )

        res = InferenceLabHarnessResult(
            ok=ok,
            returncode=proc.returncode,
            dry_run=False,
            complete_marker_exists=complete_exists,
            manifest_verified=manifest_ok,
            execution_class=str(results.get("execution_class", "")),
            jitter_pass_verdict=jitter_pass_v,
            jitter_spark_r32_verdict=jitter_reg_v,
            hot_reload_verdict=hot_reload_v,
            ssm_valid_arm_count=ssm_valid,
            negative_controls_rejected=neg_rejected,
            negative_controls_total=len(neg_controls),
            out_dir=str(target_out),
            binary_path=str(binary),
            planned_command=tuple(cmd),
            results=results,
            manifest=manifest,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_parent is not None:
            temp_parent.cleanup()

    if fail_on_reject and not res.ok:
        raise InferenceLabGateError(
            f"inference-lab default harness failed (rc={res.returncode}): {res.stderr.strip()}",
            res,
        )
    return res


def audit_batch_jitter(
    observations: Sequence[Mapping[str, Any]],
    *,
    run_id: str = "nemotron-batch-jitter-audit",
    model_digest: str = "sha256:nemotron-3.5-lightning-30b-a3b-bf16",
    mamba_backend: str = "flashinfer",
    mamba_ssm_cache_dtype: str = "float16",
    policy: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    inference_lab_bin: str | Path | None = None,
    inference_lab_repo: str | Path | None = None,
    dry_run: bool = False,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> BatchJitterAuditResult:
    """Audit batch sizes `1, 4, 8` via `inference-lab nemotron-ssm-rsi --audit-batch-jitter`."""
    payload: dict[str, Any] = {
        "run_id": run_id,
        "model_digest": model_digest,
        "mamba_backend": mamba_backend,
        "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
        "observations": [dict(o) for o in observations],
    }
    if policy is not None:
        payload["policy"] = dict(policy)

    binary = _resolve_bin_or_dry(inference_lab_bin, inference_lab_repo, dry_run)
    if dry_run:
        target_str = str(out_dir) if out_dir is not None else "<fresh-temp-out>"
        cmd = (
            str(binary),
            "nemotron-ssm-rsi",
            "--audit-batch-jitter",
            "--input",
            "<temp-payload.json>",
            "--out",
            target_str,
        )
        return BatchJitterAuditResult(
            ok=True,
            verdict="DRY_RUN",
            returncode=0,
            dry_run=True,
            complete_marker_exists=False,
            manifest_verified=False,
            run_id=run_id,
            recommended_max_concurrency=1,
            b1_pass_count=0,
            b1_total_tasks=0,
            error_codes=(),
            detail=f"dry_run prepared {len(observations)} batch observations",
            audit_digest_sha256="",
            tiers=(),
            out_dir=target_str,
            binary_path=str(binary),
            planned_command=cmd,
            results={"input_payload": payload},
        )

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    with tempfile.TemporaryDirectory(prefix="inference-lab-jitter-in-") as in_tmp:
        input_path = Path(in_tmp) / "batch_jitter_input.json"
        input_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="inference-lab-jitter-out-")
            target_out = Path(temp_parent.name) / "audit"
        else:
            target_out = Path(out_dir)

        cmd = [
            str(binary),
            "nemotron-ssm-rsi",
            "--audit-batch-jitter",
            "--input",
            str(input_path),
            "--out",
            str(target_out),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            complete_exists = (target_out / "COMPLETE").is_file()
            manifest_ok = verify_manifest_sha256(target_out)
            results_path = target_out / "results.json"
            results = (
                json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.is_file()
                else {}
            )
            verdict = str(results.get("verdict", "ERROR"))
            passed_flag = bool(results.get("passed", False))
            ok = (
                proc.returncode == 0
                and passed_flag
                and verdict == "PASS_DETERMINISTIC"
                and complete_exists
                and manifest_ok
            )
            res = BatchJitterAuditResult(
                ok=ok,
                verdict=verdict,
                returncode=proc.returncode,
                dry_run=False,
                complete_marker_exists=complete_exists,
                manifest_verified=manifest_ok,
                run_id=str(results.get("run_id", run_id)),
                recommended_max_concurrency=int(
                    results.get("recommended_max_concurrency", 1)
                ),
                b1_pass_count=int(results.get("b1_pass_count", 0)),
                b1_total_tasks=int(results.get("b1_total_tasks", 0)),
                error_codes=tuple(str(c) for c in results.get("error_codes", ())),
                detail=str(results.get("detail", proc.stderr.strip())),
                audit_digest_sha256=str(results.get("audit_digest", {}).get("hex", "")),
                tiers=tuple(dict(t) for t in results.get("tiers", ())),
                out_dir=str(target_out),
                binary_path=str(binary),
                planned_command=tuple(cmd),
                results=results,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        finally:
            if temp_parent is not None:
                temp_parent.cleanup()

    if fail_on_reject and not res.ok:
        raise InferenceLabGateError(
            f"batch-jitter gate rejected run '{res.run_id}' "
            f"(verdict={res.verdict}, errors={list(res.error_codes)}, "
            f"recommended_max_concurrency={res.recommended_max_concurrency}): {res.detail}",
            res,
        )
    return res


def benchmark_delta_hot_reload(
    trials: Sequence[Mapping[str, Any]],
    *,
    run_id: str = "nemotron-delta-hot-reload",
    policy: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    inference_lab_bin: str | Path | None = None,
    inference_lab_repo: str | Path | None = None,
    dry_run: bool = False,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> HotReloadBenchmarkResult:
    """Evaluate delta hot-reload trials (< 10s SLA) via `inference-lab --bench-hot-reload`."""
    payload: dict[str, Any] = {
        "run_id": run_id,
        "trials": [dict(t) for t in trials],
    }
    if policy is not None:
        payload["policy"] = dict(policy)

    binary = _resolve_bin_or_dry(inference_lab_bin, inference_lab_repo, dry_run)
    if dry_run:
        target_str = str(out_dir) if out_dir is not None else "<fresh-temp-out>"
        cmd = (
            str(binary),
            "nemotron-ssm-rsi",
            "--bench-hot-reload",
            "--input",
            "<temp-payload.json>",
            "--out",
            target_str,
        )
        return HotReloadBenchmarkResult(
            ok=True,
            verdict="DRY_RUN",
            returncode=0,
            dry_run=True,
            complete_marker_exists=False,
            manifest_verified=False,
            run_id=run_id,
            target_max_p95_ms=float(
                (policy or {}).get("target_max_p95_ms", DEFAULT_HOT_RELOAD_TARGET_MS)
            ),
            cold_p50_ms=None,
            delta_swap_p50_ms=None,
            delta_swap_p95_ms=None,
            speedup_vs_cold=None,
            error_codes=(),
            detail=f"dry_run prepared {len(trials)} hot-reload trials",
            benchmark_digest_sha256="",
            mode_summaries=(),
            out_dir=target_str,
            binary_path=str(binary),
            planned_command=cmd,
            results={"input_payload": payload},
        )

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    with tempfile.TemporaryDirectory(prefix="inference-lab-reload-in-") as in_tmp:
        input_path = Path(in_tmp) / "hot_reload_input.json"
        input_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="inference-lab-reload-out-")
            target_out = Path(temp_parent.name) / "reload"
        else:
            target_out = Path(out_dir)

        cmd = [
            str(binary),
            "nemotron-ssm-rsi",
            "--bench-hot-reload",
            "--input",
            str(input_path),
            "--out",
            str(target_out),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            complete_exists = (target_out / "COMPLETE").is_file()
            manifest_ok = verify_manifest_sha256(target_out)
            results_path = target_out / "results.json"
            results = (
                json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.is_file()
                else {}
            )
            verdict = str(results.get("verdict", "ERROR"))
            passed_flag = bool(results.get("passed", False))
            ok = (
                proc.returncode == 0
                and passed_flag
                and verdict == "PASS_UNDER_TARGET"
                and complete_exists
                and manifest_ok
            )
            res = HotReloadBenchmarkResult(
                ok=ok,
                verdict=verdict,
                returncode=proc.returncode,
                dry_run=False,
                complete_marker_exists=complete_exists,
                manifest_verified=manifest_ok,
                run_id=str(results.get("run_id", run_id)),
                target_max_p95_ms=float(
                    results.get("target_max_p95_ms", DEFAULT_HOT_RELOAD_TARGET_MS)
                ),
                cold_p50_ms=results.get("cold_p50_ms"),
                delta_swap_p50_ms=results.get("delta_swap_p50_ms"),
                delta_swap_p95_ms=results.get("delta_swap_p95_ms"),
                speedup_vs_cold=results.get("speedup_vs_cold"),
                error_codes=tuple(str(c) for c in results.get("error_codes", ())),
                detail=str(results.get("detail", proc.stderr.strip())),
                benchmark_digest_sha256=str(
                    results.get("benchmark_digest", {}).get("hex", "")
                ),
                mode_summaries=tuple(dict(m) for m in results.get("mode_summaries", ())),
                out_dir=str(target_out),
                binary_path=str(binary),
                planned_command=tuple(cmd),
                results=results,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        finally:
            if temp_parent is not None:
                temp_parent.cleanup()

    if fail_on_reject and not res.ok:
        raise InferenceLabGateError(
            f"delta hot-reload contract rejected run '{res.run_id}' "
            f"(verdict={res.verdict}, errors={list(res.error_codes)}): {res.detail}",
            res,
        )
    return res


def validate_mamba2_ssm_state(
    sender_snapshot: Mapping[str, Any],
    receiver_snapshot: Mapping[str, Any],
    *,
    arm: str = "active_transfer",
    alpha: float = 0.5,
    placebo_seed: int = 42,
    target_norm_override: float | None = None,
    norm_rel_tol_override: float | None = None,
    conv_state_policy: str = "zero_scout_leak",
    injection_point: str = "post_prefill_blend",
    max_wire_bytes: int | None = None,
    wire_bytes_override: int | None = None,
    strict_digest: bool = False,
    require_same_family_counterfactual: bool = False,
    injected_snapshot: Mapping[str, Any] | None = None,
    request_id: str = "nemotron-latent-v1-ssm-inject",
    out_dir: str | Path | None = None,
    inference_lab_bin: str | Path | None = None,
    inference_lab_repo: str | Path | None = None,
    dry_run: bool = False,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> SsmStateContractResult:
    """Validate/apply a Mamba-2 SSM-state snapshot/inject contract via `inference-lab`."""
    if arm not in VALID_SSM_ARMS:
        raise ValueError(
            f"invalid SSM injection arm {arm!r}; expected one of {sorted(VALID_SSM_ARMS)}"
        )
    if conv_state_policy not in VALID_CONV_STATE_POLICIES:
        raise ValueError(
            f"invalid conv_state_policy {conv_state_policy!r}; "
            f"expected one of {sorted(VALID_CONV_STATE_POLICIES)}"
        )
    if injection_point not in VALID_INJECTION_POINTS:
        raise ValueError(
            f"invalid injection_point {injection_point!r}; "
            f"expected one of {sorted(VALID_INJECTION_POINTS)}"
        )

    payload: dict[str, Any] = {
        "request_id": request_id,
        "arm": arm,
        "alpha": float(alpha),
        "placebo_seed": int(placebo_seed),
        "conv_state_policy": conv_state_policy,
        "injection_point": injection_point,
        "strict_digest": bool(strict_digest),
        "require_same_family_counterfactual": bool(require_same_family_counterfactual),
        "sender_snapshot": dict(sender_snapshot),
        "receiver_snapshot": dict(receiver_snapshot),
    }
    if target_norm_override is not None:
        payload["target_norm_override"] = float(target_norm_override)
    if norm_rel_tol_override is not None:
        payload["norm_rel_tol_override"] = float(norm_rel_tol_override)
    if max_wire_bytes is not None:
        payload["max_wire_bytes"] = int(max_wire_bytes)
    if wire_bytes_override is not None:
        payload["wire_bytes_override"] = int(wire_bytes_override)
    if injected_snapshot is not None:
        payload["injected_snapshot"] = dict(injected_snapshot)

    binary = _resolve_bin_or_dry(inference_lab_bin, inference_lab_repo, dry_run)
    if dry_run:
        target_str = str(out_dir) if out_dir is not None else "<fresh-temp-out>"
        cmd = (
            str(binary),
            "nemotron-ssm-rsi",
            "--validate-ssm-state",
            "--input",
            "<temp-payload.json>",
            "--out",
            target_str,
        )
        return SsmStateContractResult(
            ok=True,
            verdict="DRY_RUN",
            returncode=0,
            dry_run=True,
            complete_marker_exists=False,
            manifest_verified=False,
            request_id=request_id,
            arm=arm,
            alpha=float(alpha),
            filler_tokens=int(receiver_snapshot.get("filler_tokens", 0)),
            total_wire_bytes=0,
            max_norm_match_abs_err=0.0,
            mean_sender_vs_injected_cosine=0.0,
            error_codes=(),
            detail=f"dry_run prepared Mamba-2 SSM-state contract (arm={arm})",
            receipt_digest_sha256="",
            layer_metrics=(),
            out_dir=target_str,
            binary_path=str(binary),
            planned_command=cmd,
            results={"input_payload": payload},
            conv_state_policy=conv_state_policy,
            injection_point=injection_point,
            filler_corpus_sha256=receiver_snapshot.get("filler_corpus_sha256"),
            raw_tensor_sha256=sender_snapshot.get("raw_tensor_sha256"),
            max_wire_bytes=max_wire_bytes,
            max_norm_match_rel_err=0.0,
            max_head_norm_match_rel_err=0.0,
        )

    temp_parent: tempfile.TemporaryDirectory[str] | None = None
    with tempfile.TemporaryDirectory(prefix="inference-lab-ssm-in-") as in_tmp:
        input_path = Path(in_tmp) / "ssm_inject_input.json"
        input_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if out_dir is None:
            temp_parent = tempfile.TemporaryDirectory(prefix="inference-lab-ssm-out-")
            target_out = Path(temp_parent.name) / "ssm"
        else:
            target_out = Path(out_dir)

        cmd = [
            str(binary),
            "nemotron-ssm-rsi",
            "--validate-ssm-state",
            "--input",
            str(input_path),
            "--out",
            str(target_out),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            complete_exists = (target_out / "COMPLETE").is_file()
            manifest_ok = verify_manifest_sha256(target_out)
            results_path = target_out / "results.json"
            results = (
                json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.is_file()
                else {}
            )
            verdict = str(results.get("verdict", "ERROR"))
            valid_flag = bool(results.get("valid", False))
            ok = (
                proc.returncode == 0
                and valid_flag
                and verdict == "VALID"
                and complete_exists
                and manifest_ok
            )
            res = SsmStateContractResult(
                ok=ok,
                verdict=verdict,
                returncode=proc.returncode,
                dry_run=False,
                complete_marker_exists=complete_exists,
                manifest_verified=manifest_ok,
                request_id=str(results.get("request_id", request_id)),
                arm=str(results.get("arm", arm)),
                alpha=float(results.get("alpha", alpha)),
                filler_tokens=int(results.get("filler_tokens", 0)),
                total_wire_bytes=int(results.get("total_wire_bytes", 0)),
                max_norm_match_abs_err=float(results.get("max_norm_match_abs_err", 0.0)),
                mean_sender_vs_injected_cosine=float(
                    results.get("mean_sender_vs_injected_cosine", 0.0)
                ),
                error_codes=tuple(str(c) for c in results.get("error_codes", ())),
                detail=str(results.get("detail", proc.stderr.strip())),
                receipt_digest_sha256=str(
                    results.get("receipt_digest", {}).get("hex", "")
                ),
                layer_metrics=tuple(dict(m) for m in results.get("layer_metrics", ())),
                out_dir=str(target_out),
                binary_path=str(binary),
                planned_command=tuple(cmd),
                results=results,
                stdout=proc.stdout,
                stderr=proc.stderr,
                conv_state_policy=str(results.get("conv_state_policy", conv_state_policy)),
                injection_point=str(results.get("injection_point", injection_point)),
                filler_corpus_sha256=results.get("filler_corpus_sha256"),
                raw_tensor_sha256=results.get("raw_tensor_sha256"),
                max_wire_bytes=results.get("max_wire_bytes"),
                max_norm_match_rel_err=float(results.get("max_norm_match_rel_err", 0.0)),
                max_head_norm_match_rel_err=float(
                    results.get("max_head_norm_match_rel_err", 0.0)
                ),
            )
        finally:
            if temp_parent is not None:
                temp_parent.cleanup()

    if fail_on_reject and not res.ok:
        raise InferenceLabGateError(
            f"Mamba-2 SSM-state contract rejected '{res.request_id}' "
            f"(verdict={res.verdict}, errors={list(res.error_codes)}): {res.detail}",
            res,
        )
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bridge to `OnixResearch/inference-lab` (`nemotron-ssm-rsi`) contracts."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--run-harness",
        action="store_true",
        help="Run the full deterministic `nemotron-ssm-rsi` bounded contract harness.",
    )
    mode_group.add_argument(
        "--audit-batch-jitter",
        action="store_true",
        help="Run batch-jitter audit (1, 4, 8) on `--input` JSON payload.",
    )
    mode_group.add_argument(
        "--bench-hot-reload",
        action="store_true",
        help="Run <10s delta hot-reload latency contract on `--input` JSON payload.",
    )
    mode_group.add_argument(
        "--validate-ssm-state",
        action="store_true",
        help="Run Mamba-2 SSM-state snapshot/inject contract on `--input` JSON payload.",
    )
    parser.add_argument("--input", type=Path, default=None, help="Input JSON payload path.")
    parser.add_argument("--out", type=Path, default=None, help="Fresh output directory.")
    parser.add_argument(
        "--inference-lab-bin",
        type=Path,
        default=None,
        help="Optional explicit path to compiled inference-lab binary.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline dry-run: plan command and validate payload without spawning binary.",
    )
    args = parser.parse_args(argv)

    if args.run_harness:
        res = run_nemotron_ssm_harness(
            out_dir=args.out,
            inference_lab_bin=args.inference_lab_bin,
            dry_run=args.dry_run,
        )
        print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
        return 0 if res.ok else (res.returncode or 1)

    if args.input is None:
        parser.error("--input is required for live validation modes")

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    if args.audit_batch_jitter:
        res_j = audit_batch_jitter(
            raw.get("observations", []),
            run_id=str(raw.get("run_id", "cli-batch-jitter")),
            model_digest=str(raw.get("model_digest", "sha256:unspecified")),
            mamba_backend=str(raw.get("mamba_backend", "flashinfer")),
            mamba_ssm_cache_dtype=str(raw.get("mamba_ssm_cache_dtype", "float16")),
            policy=raw.get("policy"),
            out_dir=args.out,
            inference_lab_bin=args.inference_lab_bin,
            dry_run=args.dry_run,
        )
        print(json.dumps(res_j.to_dict(), indent=2, sort_keys=True))
        return 0 if res_j.ok else (res_j.returncode or 1)

    if args.bench_hot_reload:
        res_r = benchmark_delta_hot_reload(
            raw.get("trials", []),
            run_id=str(raw.get("run_id", "cli-hot-reload")),
            policy=raw.get("policy"),
            out_dir=args.out,
            inference_lab_bin=args.inference_lab_bin,
            dry_run=args.dry_run,
        )
        print(json.dumps(res_r.to_dict(), indent=2, sort_keys=True))
        return 0 if res_r.ok else (res_r.returncode or 1)

    res_s = validate_mamba2_ssm_state(
        raw["sender_snapshot"],
        raw["receiver_snapshot"],
        arm=str(raw.get("arm", "active_transfer")),
        alpha=float(raw.get("alpha", 0.5)),
        placebo_seed=int(raw.get("placebo_seed", 42)),
        target_norm_override=raw.get("target_norm_override"),
        norm_rel_tol_override=raw.get("norm_rel_tol_override"),
        conv_state_policy=str(raw.get("conv_state_policy", "zero_scout_leak")),
        injection_point=str(raw.get("injection_point", "post_prefill_blend")),
        max_wire_bytes=raw.get("max_wire_bytes"),
        wire_bytes_override=raw.get("wire_bytes_override"),
        strict_digest=bool(raw.get("strict_digest", False)),
        require_same_family_counterfactual=bool(
            raw.get("require_same_family_counterfactual", False)
        ),
        injected_snapshot=raw.get("injected_snapshot"),
        request_id=str(raw.get("request_id", "cli-ssm-state")),
        out_dir=args.out,
        inference_lab_bin=args.inference_lab_bin,
        dry_run=args.dry_run,
    )
    print(json.dumps(res_s.to_dict(), indent=2, sort_keys=True))
    return 0 if res_s.ok else (res_s.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
