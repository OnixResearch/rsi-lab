#!/usr/bin/env python3
"""Lattice step: `trace-lab` causal-hop verification + read-only `noble` parity check.

1. Runs one deterministic offline 3-agent NWSP-1 swarm episode
   (`DeterministicMockBackend`, 0 GPU / 0 network / 0 teacher calls), writes its
   `SwarmRunReceipt` to `<workspace>/trace/swarm_receipt.json`, and validates it
   with the compiled Rust `trace-lab` (`validate-nwsp1-trace`) through
   `lab_bridges/trace_lab_bridge.py`.
2. Runs the dual Python BV64 + live `noble-lower check` parity probe through
   `lab_bridges/noble_compiler_bridge.py` on the fixed/buggy `affine_mix_3`
   regression pair, proving `noble_repo_writes = 0` by fingerprinting the noble
   repo before and after.

Prints one aggregate JSON object on stdout; exits non-zero (fail-closed) on any
trace rejection, parity mismatch, or noble repo mutation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402

_common.ensure_import_paths()

import noble_compiler_bridge as ncb  # noqa: E402
from swarm_comm.noble_ssa_verifier import bv64_add, bv64_mul, bv64_sub  # noqa: E402
from swarm_comm.runtime import (  # noqa: E402
    DeterministicMockBackend,
    NemotronSwarmOrchestrator,
    SwarmConfig,
    SwarmTask,
)
from trace_lab_bridge import (  # noqa: E402
    DEFAULT_MAX_WIRE_BYTES,
    discover_trace_lab_bin,
    validate_swarm_receipt,
)

AFFINE_MIX_3_BUGGY = (
    "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n"
    "  %t0 = i64.mul %a, 5\n"
    "  %t1 = i64.add %t0, %b\n"
    "  %out = i64.sub %c, %t1\n"
    "  ret %out\n"
    "}\n"
)
AFFINE_MIX_3_FIXED = AFFINE_MIX_3_BUGGY.replace("i64.sub %c, %t1", "i64.sub %t1, %c")


def _affine_mix_3_spec(a: int, b: int, c: int) -> int:
    return bv64_sub(bv64_add(bv64_mul(a, 5), b), c)


def _offline_task() -> SwarmTask:
    return SwarmTask(
        task_id="lattice_bounds_fix",
        spec="Fix off-by-one loop bound from i <= n to i < n",
        scope="src/bounds.nssa",
        initial_code="fn sum(n) { while i <= n { acc += i; } }",
        public_checks=(
            {
                "must_contain": "i < n",
                "must_not_contain": "i <= n",
                "input": "n=3",
                "expected": "3",
                "actual_on_fail": "6",
                "err_code": "E_SSA_PUBLIC_FAIL",
                "cause": "off_by_one",
                "summary": "loop bound includes n",
            },
        ),
        hidden_checks=({"must_contain": "i < n"},),
        mock_fix_old="i <= n",
        mock_fix_new="i < n",
        mock_target="sum:L1",
    )


def run_trace(out_dir: Path) -> dict:
    trace_bin = discover_trace_lab_bin()
    if trace_bin is None:
        return {"status": "FAIL", "reason": "trace-lab binary not found (set TRACE_LAB_BIN)"}
    cfg = SwarmConfig(
        max_wire_bytes=DEFAULT_MAX_WIRE_BYTES,
        strict_u1=False,
        max_repair_rounds=3,
        max_wire_retries=2,
        enable_weight_handoff=True,
    )
    orch = NemotronSwarmOrchestrator(backend=DeterministicMockBackend(strict_u1=False), config=cfg)
    receipt = orch.run_episode(_offline_task())
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_sha = _common.write_json(out_dir / "swarm_receipt.json", receipt.to_dict())
    # trace-lab requires a *fresh* output directory; never reuse/delete an old one.
    run_dir = out_dir / "trace_lab_run"
    attempt = 1
    while run_dir.exists():
        attempt += 1
        run_dir = out_dir / f"trace_lab_run_{attempt}"
    res = validate_swarm_receipt(receipt, trace_lab_bin=trace_bin, out_dir=run_dir)
    res_d = res.to_dict()
    return {
        "status": "PASS" if res_d.get("valid") else "FAIL",
        "trace_lab_bin": str(trace_bin),
        "swarm_receipt_sha256": receipt_sha,
        "verdict": res_d.get("verdict"),
        "valid": res_d.get("valid"),
        "primary_issue": res_d.get("primary_issue"),
        "exit_code": res_d.get("exit_code"),
    }


def run_noble_parity(noble_bin: str | None) -> dict:
    before = _common.noble_repo_fingerprint()
    fixed = ncb.verify_noble_ssa_dual(AFFINE_MIX_3_FIXED, _affine_mix_3_spec, noble_bin, expected_params=3)
    buggy = ncb.verify_noble_ssa_dual(AFFINE_MIX_3_BUGGY, _affine_mix_3_spec, noble_bin, expected_params=3)
    after = _common.noble_repo_fingerprint()
    untouched = before == after
    parity_values = [fixed.parity_ok, buggy.parity_ok]
    cli_ran = all(r.noble_cli_status != "skipped_no_binary" for r in (fixed, buggy))
    passed = (
        untouched
        and fixed.python_ok
        and not buggy.python_ok
        and buggy.python_static_ok
        and all(p is not False for p in parity_values)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "noble_cli_ran": cli_ran,
        "noble_cli_binary": fixed.noble_cli_binary,
        "fixed": {"python_ok": fixed.python_ok, "err": fixed.python_err_code, "cli": fixed.noble_cli_status, "parity_ok": fixed.parity_ok},
        "buggy": {"python_ok": buggy.python_ok, "err": buggy.python_err_code, "cli": buggy.noble_cli_status, "parity_ok": buggy.parity_ok},
        "noble_git_commit": after["noble_git_commit"],
        "noble_repo_untouched": untouched,
        "noble_repo_writes": ncb.NOBLE_REPO_WRITES,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--noble-bin", default=None, help="Explicit noble-lower path (default: bridge discovery)")
    args = parser.parse_args(argv)

    trace = run_trace(args.workspace / "trace")
    noble = run_noble_parity(args.noble_bin)
    payload = {
        "step": "trace-and-noble-check",
        "teacher_calls": 0,
        "trace_lab": trace,
        "noble_parity": noble,
        "status": "PASS" if trace["status"] == "PASS" and noble["status"] == "PASS" else "FAIL",
    }
    sha = _common.write_json(args.workspace / "trace_noble_check.json", payload)
    payload["receipt_sha256"] = sha
    print(__import__("json").dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
