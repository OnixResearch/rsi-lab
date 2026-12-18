"""Bounded host child-process execution with process-group cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


#: Extra host time for node-per-agent arms: start one `swarm node` per agent (each connects to
#: the adapter), let them exchange Hello, and stop them after the run.
NODE_ARM_ALLOWANCE_SECONDS = 120.0


def host_deadline_seconds(timeout_ms: int, request_timeout_ms: int, node_per_agent: bool) -> float:
    """Bound the host swarm child beyond the Rust runtime and one in-flight request."""
    base = max(30.0, (timeout_ms + request_timeout_ms) / 1000 + 15.0)
    return base + (NODE_ARM_ALLOWANCE_SECONDS if node_per_agent else 0.0)


@dataclass(frozen=True)
class ProcessReceipt:
    argv: list[str]
    pid: int | None
    started_at: str
    elapsed_seconds: float
    exit_code: int | None
    timed_out: bool
    interrupted: bool = False
    error_type: str | None = None
    error: str | None = None


async def _terminate_and_wait(process: asyncio.subprocess.Process) -> None:
    """Stop the child process group and reap the direct child before returning."""
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


async def run_child(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    stdout_path: Path,
    stderr_path: Path,
    receipt_path: Path | None = None,
) -> ProcessReceipt:
    if not argv or timeout_seconds <= 0:
        raise ValueError("argv and a positive child timeout are required")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    process: asyncio.subprocess.Process | None = None
    timed_out = False
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                timed_out = True
                await _terminate_and_wait(process)
            receipt = ProcessReceipt(
                argv=list(argv),
                pid=process.pid,
                started_at=started_at,
                elapsed_seconds=time.monotonic() - started,
                exit_code=process.returncode,
                timed_out=timed_out,
            )
            _write_receipt(receipt_path, receipt)
            return receipt
    except BaseException as exc:
        if process is not None:
            await _terminate_and_wait(process)
            receipt = ProcessReceipt(
                argv=list(argv),
                pid=process.pid,
                started_at=started_at,
                elapsed_seconds=time.monotonic() - started,
                exit_code=process.returncode,
                timed_out=False,
                interrupted=True,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            _write_receipt(receipt_path, receipt)
        raise


def receipt_dict(receipt: ProcessReceipt) -> dict[str, object]:
    return asdict(receipt)


def _write_receipt(path: Path | None, receipt: ProcessReceipt) -> None:
    if path is not None:
        with path.open("x", encoding="utf-8") as target:
            json.dump(receipt_dict(receipt), target, indent=2, sort_keys=True)
            target.write("\n")
