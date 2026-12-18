"""Shared helpers for the Lattice RSI workflow step scripts.

These scripts are thin, deterministic glue between Lattice shell nodes and the
real `tools/nemotron-rsi/` tooling. They never call an LLM teacher, never take a
gradient step, never write inside `/workspace/git/noble`
(`noble_repo_writes = 0`), and never touch `gb10-node-1` / `gb10-node-2` unless an
endpoint is explicitly configured by the operator.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = WORKFLOWS_DIR.parent
NEMOTRON_RSI_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
LAB_BRIDGES_DIR = NEMOTRON_RSI_DIR / "lab_bridges"

SCOPE_QUALIFIER = (
    "Nemotron-3.5-Lightning + noble-ssa/0 RSI pipeline, orchestrated by Lattice "
    "(local CPU dry-run unless NEMOTRON_EVAL_ENDPOINT / fork endpoints are set)"
)


def ensure_import_paths() -> None:
    for p in (str(NEMOTRON_RSI_DIR), str(LAB_BRIDGES_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | os.PathLike[str], payload: Any) -> str:
    """Write canonical JSON and return its SHA-256."""
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def noble_repo_fingerprint(repo: str = "/workspace/git/noble") -> dict[str, Any]:
    """Read-only fingerprint of the noble repo (HEAD + root mtime) for 0-write proofs."""
    ensure_import_paths()
    import noble_compiler_bridge as ncb  # noqa: PLC0415

    root = Path(repo)
    return {
        "noble_git_commit": ncb.get_noble_git_commit(repo),
        "root_mtime_ns": root.stat().st_mtime_ns if root.exists() else None,
    }
