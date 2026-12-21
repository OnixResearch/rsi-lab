"""Thin Python batch/stream client for `noble-rust-to-nssa eval-batch`.

Replaces 32-256 serial OS subprocess spawns during DEV search and gating with a single
parallel Rust `eval-batch` invocation (or a persistent `--stream` worker pipe).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

DEFAULT_NOBLE_BIN = Path(os.environ.get("NOBLE_RUST_TO_NSSA_BIN", str(Path.home() / ".local/bin/noble-rust-to-nssa")))


def eval_noble_batch(
    requests: Sequence[dict[str, Any]],
    *,
    jobs: int = 8,
    noble_bin: Path = DEFAULT_NOBLE_BIN,
    timeout_secs: float = 60.0,
) -> list[dict[str, Any]]:
    """Evaluate a batch of `EvalJsonRequest` dicts in one parallel Rust process."""
    if not requests:
        return []
    ndjson = "\n".join(json.dumps(req, separators=(",", ":")) for req in requests) + "\n"
    proc = subprocess.run(
        [str(noble_bin), "eval-batch", "--jobs", str(max(1, int(jobs)))],
        input=ndjson,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"noble-rust-to-nssa eval-batch failed (rc={proc.returncode}): {proc.stderr.strip()}")
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(rows) != len(requests):
        raise RuntimeError(f"eval-batch row mismatch: expected {len(requests)}, got {len(rows)}")
    return rows


class NobleEvalStreamClient:
    """Persistent `--stream` worker process for sub-millisecond single-candidate checks."""

    def __init__(self, noble_bin: Path = DEFAULT_NOBLE_BIN) -> None:
        self._noble_bin = noble_bin
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "NobleEvalStreamClient":
        self._proc = subprocess.Popen(
            [str(self._noble_bin), "eval-batch", "--stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def eval_one(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("NobleEvalStreamClient must be used inside a `with` block")
        self._proc.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"noble-rust-to-nssa --stream closed unexpectedly: {stderr.strip()}")
        return json.loads(line)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            finally:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                if self._proc.stdout:
                    self._proc.stdout.close()
                if self._proc.stderr:
                    self._proc.stderr.close()
                self._proc = None
