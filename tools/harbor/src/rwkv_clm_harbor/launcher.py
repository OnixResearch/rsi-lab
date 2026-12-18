"""Run the six matched swarm controls, or a selected subset, as serial Harbor jobs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import signal
import stat
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .process import host_deadline_seconds
from .receipts import primary_reward


HARBOR_VERSION = "0.24.0"
AGENT_IMPORT_PATH = "rwkv_clm_harbor.agent:SwarmAgent"
ARM_NAMES = ("single-agent", "multi-no-comm", "multi-comm", "multi-comm-nodes", "rules", "rules-nodes")


@dataclass(frozen=True)
class Arm:
    name: str
    backend: str
    comm_policy: str
    single_agent: bool = False
    node_per_agent: bool = False


class HarnessInfrastructureError(RuntimeError):
    """Harbor, Docker, verifier, or host configuration failed independently of answer quality."""


def _arm_selection(value: str) -> tuple[str, ...]:
    """A comma-separated subset of the arms, returned in the launcher's canonical order."""
    names = [name.strip() for name in value.split(",")]
    unknown = sorted({name for name in names if name not in ARM_NAMES})
    if not value.strip() or "" in names or unknown or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(
            f"--arms takes unique names from {', '.join(ARM_NAMES)}; got {value!r}"
        )
    return tuple(name for name in ARM_NAMES if name in names)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run matched Harbor trials through the real Rust RWKV-CLM swarm."
    )
    parser.add_argument("--task", type=Path, required=True, help="Harbor task directory")
    parser.add_argument("--swarm-binary", type=Path, required=True, help="Built swarm CLI executable")
    parser.add_argument("--backend", choices=("hybrid", "reference", "deterministic-test"), default="hybrid")
    parser.add_argument("--adapter-socket", type=Path, help="Host adapter Unix socket used by all model arms")
    parser.add_argument("--adapter-info", type=Path, help="Optional pre-captured adapter info JSON; recorded only as provenance")
    parser.add_argument(
        "--actionable-margin",
        type=float,
        default=7.0,
        help="Defer-margin rule (docs/RESULTS.md, defer-margin-kinds-arm); shipped default 7, 0 = plain argmax",
    )
    parser.add_argument("--comm-policy", choices=("deterministic", "learned"), default="deterministic")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument("--request-timeout-ms", type=int, default=60_000)
    parser.add_argument(
        "--arms",
        type=_arm_selection,
        default=ARM_NAMES,
        help="Comma-separated arms to run, always in the order " + ", ".join(ARM_NAMES) + " (default: all)",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused")
    return parser


def _validate_cli_paths(args: argparse.Namespace) -> tuple[Path, Path, Path | None, dict[str, Any] | None]:
    if args.budget <= 0 or args.timeout_ms <= 0 or args.request_timeout_ms <= 0:
        raise HarnessInfrastructureError("budget and timeout values must all be positive")

    try:
        task = args.task.expanduser().resolve(strict=True)
        binary = args.swarm_binary.expanduser().resolve(strict=True)
    except OSError as exc:
        raise HarnessInfrastructureError(f"could not resolve task or binary path: {exc}") from exc

    if not task.is_dir() or not (task / "task.toml").is_file():
        raise HarnessInfrastructureError("--task must name a Harbor task directory containing task.toml")
    if not binary.is_file() or not os.access(binary, os.X_OK) or not os.access(binary, os.R_OK):
        raise HarnessInfrastructureError("--swarm-binary must be a readable executable file")
    socket: Path | None = None
    if args.adapter_socket is not None:
        try:
            socket = args.adapter_socket.expanduser().resolve(strict=True)
        except OSError as exc:
            raise HarnessInfrastructureError(f"could not resolve adapter socket: {exc}") from exc
        try:
            is_socket = stat.S_ISSOCK(socket.stat().st_mode)
        except OSError as exc:
            raise HarnessInfrastructureError(f"cannot inspect adapter socket: {exc}") from exc
        if not is_socket:
            raise HarnessInfrastructureError("--adapter-socket must name an existing Unix socket")
    uses_model = any(arm.backend != "deterministic-test" for arm in _arms(args.backend, args.comm_policy, args.arms))
    if socket is None and uses_model:
        raise HarnessInfrastructureError("--adapter-socket is required for the reference/hybrid model arms")
    adapter_info = None
    if args.adapter_info is not None:
        try:
            info_path = args.adapter_info.expanduser().resolve(strict=True)
            raw_info = info_path.read_bytes()
            info = json.loads(raw_info)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HarnessInfrastructureError(f"could not read adapter info JSON: {exc}") from exc
        if not isinstance(info, dict):
            raise HarnessInfrastructureError("--adapter-info must contain one JSON object")
        adapter_info = {
            "path": str(info_path),
            "sha256": hashlib.sha256(raw_info).hexdigest(),
            "info": info,
        }
    return task, binary, socket, adapter_info


def _arms(backend: str, comm_policy: str, selected: tuple[str, ...] = ARM_NAMES) -> list[Arm]:
    arms = [
        Arm("single-agent", backend, "disabled", single_agent=True),
        Arm("multi-no-comm", backend, "disabled"),
        Arm("multi-comm", backend, comm_policy),
        Arm("multi-comm-nodes", backend, comm_policy, node_per_agent=True),
        Arm("rules", "deterministic-test", "deterministic"),
        Arm("rules-nodes", "deterministic-test", "deterministic", node_per_agent=True),
    ]
    return [arm for arm in arms if arm.name in selected]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _initial_report(
    task: Path,
    binary: Path,
    binary_sha256: str | None,
    args: argparse.Namespace,
    arms: list[Arm],
) -> dict[str, Any]:
    return {
        "schema": "rwkv-clm-harbor-report-v2",
        "harbor_version": None,
        "task_path": str(task),
        "source_identity": {"swarm_binary_path": str(binary), "swarm_binary_sha256": binary_sha256},
        "input": {"scenario_sha256": None},
        "adapter_provenance": None,
        "settings": {
            "requested_backend": args.backend,
            "adapter_socket": str(args.adapter_socket) if args.adapter_socket is not None else None,
            "adapter_info_path": str(args.adapter_info) if args.adapter_info is not None else None,
            "multi_comm_policy": args.comm_policy,
            "arms": [arm.name for arm in arms],
            "budget": args.budget,
            "timeout_ms": args.timeout_ms,
            "request_timeout_ms": args.request_timeout_ms,
            "actionable_margin": args.actionable_margin,
            "retry_max_retries": 0,
            "harbor_attempts": 1,
            "harbor_concurrent_trials": 1,
        },
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "full_elapsed_seconds": 0.0,
        "infrastructure_errors": [],
        "arms": [
            {
                "name": arm.name,
                "backend": arm.backend,
                "uses_ml": arm.backend != "deterministic-test",
                "comm_policy": arm.comm_policy,
                "single_agent": arm.single_agent,
                "node_per_agent": arm.node_per_agent,
                "status": "pending",
            }
            for arm in arms
        ],
    }


def _error_record(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


async def _run_arm(
    *,
    task: Path,
    binary: Path,
    socket: Path | None,
    output: Path,
    args: argparse.Namespace,
    arm: Arm,
) -> dict[str, Any]:
    try:
        from harbor.job import Job
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.job.config import JobConfig, RetryConfig
        from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, VerifierConfig
    except ImportError as exc:
        raise HarnessInfrastructureError(f"Harbor {HARBOR_VERSION} is not importable in this isolated project: {exc}") from exc

    child_timeout = host_deadline_seconds(args.timeout_ms, args.request_timeout_ms, arm.node_per_agent)
    agent_config = AgentConfig(
        import_path=AGENT_IMPORT_PATH,
        override_timeout_sec=child_timeout + 15.0,
        kwargs={
            "arm": arm.name,
            "swarm_binary": str(binary),
            "backend": arm.backend,
            "comm_policy": arm.comm_policy,
            "adapter_socket": str(socket) if socket is not None and arm.backend != "deterministic-test" else None,
            "budget": args.budget,
            "timeout_ms": args.timeout_ms,
            "request_timeout_ms": args.request_timeout_ms,
            "single_agent": arm.single_agent,
            "node_per_agent": arm.node_per_agent,
            "actionable_margin": args.actionable_margin,
        },
    )
    config = JobConfig(
        job_name=f"{task.name}-{arm.name}",
        jobs_dir=output / "jobs",
        n_attempts=1,
        n_concurrent_trials=1,
        quiet=True,
        retry=RetryConfig(max_retries=0),
        environment=EnvironmentConfig(type=EnvironmentType.DOCKER),
        verifier=VerifierConfig(),
        agents=[agent_config],
        tasks=[TaskConfig(path=task)],
    )
    job = await Job.create(config)
    result = await job.run()
    if len(result.trial_results) != 1:
        raise HarnessInfrastructureError(
            f"Harbor arm {arm.name} returned {len(result.trial_results)} trials; expected one"
        )
    trial = result.trial_results[0]
    metadata = trial.agent_result.metadata if trial.agent_result is not None else None
    receipt = metadata.get("rwkv_clm_harbor") if isinstance(metadata, dict) else None
    rewards = trial.verifier_result.rewards if trial.verifier_result is not None else None
    reward = primary_reward(rewards)
    trial_error = trial.exception_info
    arm_result: dict[str, Any] = {
        "name": arm.name,
        "backend": arm.backend,
        "uses_ml": arm.backend != "deterministic-test",
        "comm_policy": arm.comm_policy,
        "single_agent": arm.single_agent,
        "node_per_agent": arm.node_per_agent,
        "job_id": str(result.id),
        "job_dir": str(output / "jobs" / config.job_name),
        "trial_name": trial.trial_name,
        "harbor_trial_elapsed_seconds": _trial_elapsed_seconds(trial),
        "verifier_rewards": rewards,
        "verifier_reward": reward,
        "run_receipt": receipt,
        "exception": (
            {
                "type": trial_error.exception_type,
                "message": trial_error.exception_message,
            }
            if trial_error is not None
            else None
        ),
    }
    if trial_error is not None or trial.verifier_result is None:
        arm_result["status"] = "infrastructure_error"
        arm_result["failure_kind"] = "harbor_trial_or_verifier_error"
    elif reward == 0.0:
        arm_result["status"] = "task_failure"
    elif reward is None:
        arm_result["status"] = "verifier_reward_unavailable"
        arm_result["failure_kind"] = "missing_primary_verifier_reward"
    else:
        arm_result["status"] = "rewarded"
    return arm_result


def _trial_elapsed_seconds(trial: Any) -> float | None:
    if trial.started_at is None or trial.finished_at is None:
        return None
    elapsed = (trial.finished_at - trial.started_at).total_seconds()
    return elapsed if elapsed >= 0 else None


async def _run_all(
    *,
    args: argparse.Namespace,
    task: Path,
    binary: Path,
    socket: Path | None,
    output: Path,
    report: dict[str, Any],
    report_path: Path,
    launch_started: float,
) -> int:
    launch_task = asyncio.current_task()
    assert launch_task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, launch_task.cancel)

    def save_report() -> None:
        report["full_elapsed_seconds"] = time.monotonic() - launch_started
        _write_report(report_path, report)

    try:
        harbor_version = importlib.metadata.version("harbor")
    except importlib.metadata.PackageNotFoundError as exc:
        harbor_version = None
        report["infrastructure_errors"].append(_error_record(exc))
        report["status"] = "infrastructure_error"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_report()
        return 1
    report["harbor_version"] = harbor_version
    if harbor_version != HARBOR_VERSION:
        report["infrastructure_errors"].append(
            {"type": "HarborVersionMismatch", "message": f"required {HARBOR_VERSION}, found {harbor_version}"}
        )
        report["status"] = "infrastructure_error"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_report()
        return 1

    for index, arm in enumerate(_arms(args.backend, args.comm_policy, args.arms)):
        arm_started = time.monotonic()
        report["arms"][index]["status"] = "running"
        save_report()
        try:
            arm_result = await _run_arm(
                task=task,
                binary=binary,
                socket=socket,
                output=output,
                args=args,
                arm=arm,
            )
        except Exception as exc:
            report["arms"][index].update(
                {
                    "status": "infrastructure_error",
                    "arm_full_elapsed_seconds": time.monotonic() - arm_started,
                    "exception": _error_record(exc),
                }
            )
            report["infrastructure_errors"].append(
                {"arm": arm.name, **_error_record(exc)}
            )
            report["status"] = "infrastructure_error"
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            save_report()
            return 1

        report["arms"][index].update(arm_result)
        report["arms"][index]["arm_full_elapsed_seconds"] = time.monotonic() - arm_started
        receipt = arm_result.get("run_receipt")
        input_sha256 = receipt.get("input_sha256") if isinstance(receipt, dict) else None
        if input_sha256 is not None:
            expected_sha = report["input"].get("scenario_sha256")
            if expected_sha is None:
                report["input"]["scenario_sha256"] = input_sha256
            elif expected_sha != input_sha256:
                report["arms"][index]["status"] = "infrastructure_error"
                report["arms"][index]["failure_kind"] = "scenario_changed_between_arms"
                report["infrastructure_errors"].append(
                    {"arm": arm.name, "type": "ScenarioHashMismatch", "message": "scenario input changed between Harbor trials"}
                )
        if report["arms"][index]["status"] in {"infrastructure_error", "verifier_reward_unavailable"}:
            report["infrastructure_errors"].append(
                {"arm": arm.name, "type": "TrialInfrastructureError", "message": "Harbor trial did not produce an independently usable verifier reward"}
            )
            report["status"] = "infrastructure_error"
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            save_report()
            return 1
        save_report()

    if any(arm["status"] == "task_failure" for arm in report["arms"]):
        report["status"] = "task_failure"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_report()
        return 2
    report["status"] = "completed"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_report()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = args.out.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Harbor infrastructure error: could not create output directory: {exc}", file=sys.stderr)
        return 1

    arms = _arms(args.backend, args.comm_policy, args.arms)
    launch_started = time.monotonic()
    try:
        task_display = args.task.expanduser().resolve()
        binary_display = args.swarm_binary.expanduser().resolve()
        binary_sha256 = _sha256_file(binary_display) if binary_display.is_file() else None
    except (OSError, RuntimeError):
        task_display = args.task.expanduser().absolute()
        binary_display = args.swarm_binary.expanduser().absolute()
        binary_sha256 = None
    report = _initial_report(task_display, binary_display, binary_sha256, args, arms)
    report_path = output / "report.json"
    _write_report(report_path, report)
    try:
        task, binary, socket, adapter_info = _validate_cli_paths(args)
    except HarnessInfrastructureError as exc:
        report["status"] = "infrastructure_error"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["full_elapsed_seconds"] = time.monotonic() - launch_started
        report["infrastructure_errors"].append(_error_record(exc))
        _write_report(report_path, report)
        print(f"Harbor infrastructure error: {exc}", file=sys.stderr)
        return 1
    report["task_path"] = str(task)
    report["source_identity"] = {
        "swarm_binary_path": str(binary),
        "swarm_binary_sha256": _sha256_file(binary),
    }
    report["settings"]["adapter_socket"] = str(socket) if socket is not None else None
    if adapter_info is not None:
        report["settings"]["adapter_info_path"] = adapter_info["path"]
    report["adapter_provenance"] = adapter_info
    _write_report(report_path, report)
    try:
        exit_code = asyncio.run(
            _run_all(
                args=args,
                task=task,
                binary=binary,
                socket=socket,
                output=output,
                report=report,
                report_path=report_path,
                launch_started=launch_started,
            )
        )
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        report["status"] = "interrupted"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["full_elapsed_seconds"] = time.monotonic() - launch_started
        report["infrastructure_errors"].append(
            {"type": type(exc).__name__, "message": "launcher interrupted; active Harbor trial was cancelled"}
        )
        _write_report(report_path, report)
        return 130 if isinstance(exc, KeyboardInterrupt) else 143
    except Exception as exc:
        report["status"] = "infrastructure_error"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["full_elapsed_seconds"] = time.monotonic() - launch_started
        report["infrastructure_errors"].append(_error_record(exc))
        _write_report(report_path, report)
        print(f"Harbor infrastructure error: {exc}", file=sys.stderr)
        return 1
    print(f"Harbor report: {report_path}")
    return exit_code
