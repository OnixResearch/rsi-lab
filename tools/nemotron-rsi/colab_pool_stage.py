#!/usr/bin/env python3
"""Thin single-node Lattice leaf adapter for `colab-gpu-pool` (`gpu-pool exec`).

Governance guardrails (fail-closed):
- Strictly `DEV`-only external compute (`DataClassification::AnonymizedExternalOk`).
- Rejects any script/code-dir/label referencing `val`, `eval_confirm`, or `lockbox`.
- Mints a short-lived scoped ticket per invocation via the loopback admin API, executes
  on the pooled Colab GPU, records an aggregate JSON receipt, and unconditionally shreds
  the temporary ticket file on exit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

FORBIDDEN_EXTERNAL_TOKENS: tuple[str, ...] = (
    "eval_confirm",
    "blind_lockbox",
    "lockbox",
    "sealed_answers",
    "hidden_tests",
)
DEFAULT_TIERS = "blackwell_b200,a100_80g,a100_40g,l4_24g,t4_16g"
_RESULT_RE = re.compile(r"__GPU_POOL_RESULT__:(\{.*\})")
_DEV_RESULT_RE = re.compile(r"__RSI_DEV_RESULT__:(\{.*\})")


class ColabPoolStageError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def validate_dev_only_external_job(
    *,
    entrypoint: str,
    code_dir: Path,
    extra_args: Sequence[str] = (),
    label: str = "",
) -> None:
    """Fail closed if any external Colab job references held-out VAL/lockbox assets."""
    haystack = " ".join([entrypoint, str(code_dir), label, *extra_args]).lower()
    for tok in FORBIDDEN_EXTERNAL_TOKENS:
        if tok in haystack:
            raise ColabPoolStageError(
                "E_EXTERNAL_VAL_FORBIDDEN",
                f"External Colab pool jobs are strictly DEV-only; forbidden token {tok!r} found",
            )


def parse_gpu_pool_result_line(stdout_text: str) -> dict[str, Any]:
    """Extract the trailing `__GPU_POOL_RESULT__:{...}` summary dict if present."""
    matches = _RESULT_RE.findall(stdout_text)
    if not matches:
        return {}
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_dev_result_line(stdout_text: str) -> dict[str, Any]:
    """Extract the trailing `__RSI_DEV_RESULT__:{...}` aggregate DEV metrics dict if present."""
    matches = _DEV_RESULT_RE.findall(stdout_text)
    if not matches:
        return {}
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def run_colab_pool_job(
    *,
    entrypoint: str,
    code_dir: Path,
    extra_args: Sequence[str] = (),
    tiers: str = DEFAULT_TIERS,
    preferred_profile: str = "",
    ttl_secs: int = 1800,
    timeout_secs: int = 1500,
    requirements: Sequence[str] = (),
    caller_owner: str = "brittonr",
    gpu_pool_bin: str = "",
    pool_url: str = "",
    admin_url: str = "",
    admin_token_file: str = "",
    out_receipt: Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    validate_dev_only_external_job(
        entrypoint=entrypoint,
        code_dir=code_dir,
        extra_args=extra_args,
        label=label,
    )
    bin_path = gpu_pool_bin or os.environ.get("GPU_POOL_BIN", str(Path.home() / ".local/bin/gpu-pool"))
    c_url = pool_url or os.environ.get("GPU_POOL_URL", "http://127.0.0.1:18420")
    a_url = admin_url or os.environ.get("GPU_POOL_ADMIN_URL", "http://127.0.0.1:18421")
    a_tok = admin_token_file or os.environ.get(
        "GPU_POOL_ADMIN_TOKEN_FILE",
        str(Path.home() / ".local/share/gpu-pool/admin.token"),
    )

    fd, ticket_path = tempfile.mkstemp(prefix="gpu_pool_tkt_", suffix=".token")
    os.close(fd)
    os.chmod(ticket_path, 0o600)
    t0 = time.perf_counter()
    try:
        mint_cmd = [
            bin_path,
            "tickets",
            "--admin-url",
            a_url,
            "--admin-token-file",
            a_tok,
            "mint",
            "--caller-owner",
            caller_owner,
            "--data-classification",
            "anonymized_external_ok",
            "--allowed-tiers",
            tiers,
            "--max-lease-ttl-secs",
            str(max(300, int(ttl_secs))),
            "--out-file",
            ticket_path,
        ]
        mint_proc = subprocess.run(mint_cmd, text=True, capture_output=True, check=False)
        if mint_proc.returncode != 0:
            raise ColabPoolStageError(
                "E_TICKET_MINT_FAILED",
                f"rc={mint_proc.returncode}: {(mint_proc.stderr or mint_proc.stdout).strip()[:400]}",
            )

        exec_cmd = [
            bin_path,
            "exec",
            "--url",
            c_url,
            "--ticket-file",
            ticket_path,
            "--code-dir",
            str(code_dir),
            "--tiers",
            tiers,
            "--data-classification",
            "anonymized_external_ok",
            "--ttl-secs",
            str(int(ttl_secs)),
            "--timeout-secs",
            str(int(timeout_secs)),
        ]
        if preferred_profile:
            exec_cmd.extend(["--preferred-profile", preferred_profile])
        for req in requirements:
            exec_cmd.extend(["--requirement", req])
        exec_cmd.append(entrypoint)
        if extra_args:
            exec_cmd.append("--")
            exec_cmd.extend(extra_args)

        exec_proc = subprocess.run(exec_cmd, text=True, capture_output=True, check=False)
        wall_secs = round(time.perf_counter() - t0, 2)
        combined = (exec_proc.stdout or "") + "\n" + (exec_proc.stderr or "")
        parsed = parse_gpu_pool_result_line(combined)
        dev_metrics = parse_dev_result_line(combined)
        receipt: dict[str, Any] = {
            "schema": "rsi_lab.colab_pool_receipt.v1",
            "label": label or entrypoint,
            "entrypoint": entrypoint,
            "preferred_profile": preferred_profile or None,
            "tiers": tiers,
            "exit_code": exec_proc.returncode,
            "wall_secs": wall_secs,
            "gpu_name": parsed.get("gpu_name"),
            "remote_duration_secs": parsed.get("duration_secs"),
            "remote_exit_code": parsed.get("exit_code"),
            "outputs": parsed.get("outputs", []),
            "dev_metrics": dev_metrics,
        }
        if out_receipt is not None:
            out_receipt.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_receipt.with_suffix(out_receipt.suffix + ".tmp")
            tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, out_receipt)
        if exec_proc.returncode != 0:
            raise ColabPoolStageError(
                "E_COLAB_EXEC_FAILED",
                f"rc={exec_proc.returncode}: {combined.strip()[-800:]}",
            )
        return receipt
    finally:
        Path(ticket_path).unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Thin DEV-only Lattice leaf adapter for `gpu-pool exec`")
    p.add_argument("--code-dir", required=True)
    p.add_argument("--entrypoint", required=True)
    p.add_argument("--tiers", default=DEFAULT_TIERS)
    p.add_argument("--preferred-profile", default="")
    p.add_argument("--ttl-secs", type=int, default=1800)
    p.add_argument("--timeout-secs", type=int, default=1500)
    p.add_argument("--requirement", action="append", default=[])
    p.add_argument("--caller-owner", default="brittonr")
    p.add_argument("--label", default="")
    p.add_argument("--out-receipt", default="")
    p.add_argument("extra_args", nargs="*")
    args = p.parse_args(argv)
    rcpt = run_colab_pool_job(
        entrypoint=str(args.entrypoint),
        code_dir=Path(args.code_dir).resolve(),
        extra_args=list(args.extra_args),
        tiers=str(args.tiers),
        preferred_profile=str(args.preferred_profile),
        ttl_secs=int(args.ttl_secs),
        timeout_secs=int(args.timeout_secs),
        requirements=list(args.requirement),
        caller_owner=str(args.caller_owner),
        out_receipt=Path(args.out_receipt).resolve() if args.out_receipt else None,
        label=str(args.label),
    )
    print(json.dumps(rcpt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
