"""Tests for Shift-Left #1: Fast-Fail `DEV_HOLD` Preflight Gate & Lattice DAG.

Covers:
  1. Deterministic stratified `DEV_*` split (`144` train / `16` hold, `4/domain`),
     `0%` overlap (`task_id`, `normalized_prompt_sha256`, `symbol_name`),
     SHA-256 sealed split manifest, and non-`DEV_` rejection (`E_DEV_HOLD_NON_DEV_FORBIDDEN`).
  2. Pure-core `evaluate_dev_hold_gate`: `PROCEED_TO_PLACEBO_AND_VAL` vs
     `FAST_FAIL_NO_LEARNING` (low net gain, `0` hard-domain passes, truncation breach,
     and fail-closed `E_DEV_HOLD_TASK_MISMATCH` / `E_DEV_HOLD_NON_DEV_FORBIDDEN`).
  3. CLI `split-dev-pool` & `evaluate-gate` multi-lane receipt merging & seal checks.
  4. Hygiene: stdlib-only core and zero hardcoded `/home/<user>` paths.
  5. Live `lattice lint --strict`, `lattice sim --all-branches`, and live
     `lattice run --allow-local-effects` in `cpu_smoke` mode on BOTH
     `proceed` and `fast_fail` branches.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
GATE_SCRIPT = TOOLS_DIR / "dev_hold_gate.py"
WORKFLOW_NCL = REPO_ROOT / "workflows" / "neon_bootstrap_dev_hold_preflight.ncl"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import dev_hold_gate as dhg  # noqa: E402
import parity_arena_gen as pag  # noqa: E402

DOMAINS: tuple[str, ...] = (
    "triton_blackwell_kernels",
    "multifile_python_bugfix",
    "systems_and_meta_policy",
    "latest_noble_nssa_kernels",
)


def _bin_path(name: str) -> str:
    local = Path.home() / ".local" / "bin" / name
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if found is None:
        raise AssertionError(f"Missing required binary: {name}")
    return found


def _make_synthetic_per_task(
    *,
    b0_pass_by_dom: dict[str, int],
    cand_pass_by_dom: dict[str, int],
    per_dom: int = 4,
    cand_trunc_by_dom: dict[str, int] | None = None,
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    b0: dict[str, dict[str, object]] = {}
    cand: dict[str, dict[str, object]] = {}
    trunc_map = cand_trunc_by_dom or {}
    for dom in DOMAINS:
        b0_k = b0_pass_by_dom.get(dom, 0)
        cand_k = cand_pass_by_dom.get(dom, 0)
        tr_k = trunc_map.get(dom, 0)
        for i in range(per_dom):
            tid = f"devw1-{dom[:4]}-{i:02d}"
            b0[tid] = {
                "task_id": tid,
                "domain": dom,
                "passed": i < b0_k,
                "truncated": False,
            }
            cand[tid] = {
                "task_id": tid,
                "domain": dom,
                "passed": i < cand_k,
                "truncated": i >= (per_dom - tr_k),
            }
    return b0, cand


class TestDevHoldSplit(unittest.TestCase):
    def test_stratified_split_dev_w1_144_train_16_hold_zero_overlap_and_sha_seal(self) -> None:
        dev_tasks = pag.generate_pool_tasks(pag.PoolId.DEV_W1, strip_internal=True)
        self.assertEqual(len(dev_tasks), 160)

        res1 = dhg.split_dev_pool_stratified(dev_tasks, hold_per_domain=4, seed=20270101)
        # Order invariance: reversed input must produce bit-identical split & manifest SHA
        res2 = dhg.split_dev_pool_stratified(list(reversed(dev_tasks)), hold_per_domain=4, seed=20270101)

        self.assertEqual(len(res1["dev_train"]), 144)
        self.assertEqual(len(res1["dev_hold"]), 16)
        self.assertEqual(res1["manifest"], res2["manifest"])
        self.assertEqual(res1["manifest_sha256"], res2["manifest_sha256"])

        manifest = res1["manifest"]
        self.assertEqual(manifest["schema"], dhg.SCHEMA_DEV_HOLD_SPLIT)
        self.assertEqual(manifest["source_pool_id"], "DEV_W1")
        self.assertEqual(manifest["dev_train_pool_id"], "DEV_W1_TRAIN")
        self.assertEqual(manifest["dev_hold_pool_id"], "DEV_W1_HOLD")
        self.assertEqual(manifest["n_total"], 160)
        self.assertEqual(manifest["n_dev_train"], 144)
        self.assertEqual(manifest["n_dev_hold"], 16)
        self.assertTrue(manifest["overlap_ok"])
        self.assertEqual(
            manifest["overlap_counts"],
            {"task_id": 0, "normalized_prompt_sha256": 0, "symbol_name": 0},
        )
        for dom in DOMAINS:
            self.assertEqual(manifest["domain_counts_train"][dom], 36)
            self.assertEqual(manifest["domain_counts_hold"][dom], 4)

        # Independent zero-overlap check across all 3 identity dimensions
        train_ids = {t["task_id"] for t in res1["dev_train"]}
        hold_ids = {t["task_id"] for t in res1["dev_hold"]}
        train_ph = {t["normalized_prompt_sha256"] for t in res1["dev_train"]}
        hold_ph = {t["normalized_prompt_sha256"] for t in res1["dev_hold"]}
        train_sym = {t["symbol_name"] for t in res1["dev_train"]}
        hold_sym = {t["symbol_name"] for t in res1["dev_hold"]}
        self.assertEqual(len(train_ids & hold_ids), 0)
        self.assertEqual(len(train_ph & hold_ph), 0)
        self.assertEqual(len(train_sym & hold_sym), 0)

        # SHA-256 seal integrity + tamper detection
        self.assertEqual(len(manifest["manifest_sha256"]), 64)
        self.assertEqual(len(manifest["dev_train_sha256"]), 64)
        self.assertEqual(len(manifest["dev_hold_sha256"]), 64)
        self.assertTrue(dhg.verify_split_manifest_seal(manifest))

        tampered = dict(manifest)
        tampered["seed"] = 999999
        self.assertFalse(dhg.verify_split_manifest_seal(tampered))

        # Distinct seed changes selection while preserving exact counts
        res_other = dhg.split_dev_pool_stratified(dev_tasks, hold_per_domain=4, seed=20270102)
        self.assertEqual(len(res_other["dev_hold"]), 16)
        self.assertNotEqual(res_other["manifest"]["dev_hold_task_ids"], manifest["dev_hold_task_ids"])

    def test_split_refuses_non_dev_pools_fail_closed(self) -> None:
        for bad_pool in (pag.PoolId.VAL_W0, pag.PoolId.VAL_W1, pag.PoolId.LOCKBOX_ARENA):
            tasks = pag.generate_pool_tasks(bad_pool, strip_internal=True)
            with self.assertRaises(dhg.DevHoldError) as ctx:
                dhg.split_dev_pool_stratified(tasks, hold_per_domain=4)
            self.assertIs(ctx.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_NON_DEV_FORBIDDEN)

        # Mixed DEV + non-DEV single corrupted task must also fail closed
        dev_tasks = pag.generate_pool_tasks(pag.PoolId.DEV_W1, strip_internal=True)
        bad_row = dict(dev_tasks[0])
        bad_row["pool_id"] = "VAL_W1"
        corrupted = [bad_row] + dev_tasks[1:]
        with self.assertRaises(dhg.DevHoldError) as ctx2:
            dhg.split_dev_pool_stratified(corrupted, hold_per_domain=4)
        self.assertIs(ctx2.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_NON_DEV_FORBIDDEN)

    def test_split_refuses_duplicate_identities_and_invalid_configs(self) -> None:
        dev_tasks = pag.generate_pool_tasks(pag.PoolId.DEV_W1, strip_internal=True)

        # Duplicate symbol_name collision inside source pool
        dup_sym = [dict(t) for t in dev_tasks]
        dup_sym[1]["symbol_name"] = dup_sym[0]["symbol_name"]
        with self.assertRaises(dhg.DevHoldError) as ctx_sym:
            dhg.split_dev_pool_stratified(dup_sym, hold_per_domain=4)
        self.assertIs(ctx_sym.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_OVERLAP_DETECTED)

        # Duplicate prompt hash collision inside source pool
        dup_ph = [dict(t) for t in dev_tasks]
        dup_ph[2]["normalized_prompt_sha256"] = dup_ph[0]["normalized_prompt_sha256"]
        with self.assertRaises(dhg.DevHoldError) as ctx_ph:
            dhg.split_dev_pool_stratified(dup_ph, hold_per_domain=4)
        self.assertIs(ctx_ph.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_OVERLAP_DETECTED)

        # Empty pool
        with self.assertRaises(dhg.DevHoldError) as ctx_empty:
            dhg.split_dev_pool_stratified([], hold_per_domain=4)
        self.assertIs(ctx_empty.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_EMPTY_POOL)

        # hold_per_domain >= domain size
        with self.assertRaises(dhg.DevHoldError) as ctx_cfg:
            dhg.split_dev_pool_stratified(dev_tasks, hold_per_domain=40)
        self.assertIs(ctx_cfg.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_INVALID_SPLIT_CONFIG)

    def test_archetype_stratified_split_backward_compat_and_dev_w2_coverage(self) -> None:
        # 1. Backward compat when `archetype` is absent: exact flat SHA-256 ranking
        no_arch = [{k: v for k, v in t.items() if k != "archetype"} for t in pag.generate_pool_tasks(pag.PoolId.DEV_W1, strip_internal=True)]
        flat_res = dhg.split_dev_pool_stratified(no_arch, hold_per_domain=4, seed=20270101)
        for dom in DOMAINS:
            dom_tasks = [t for t in no_arch if t["domain"] == dom]
            exp_ids = sorted(t["task_id"] for t in sorted(dom_tasks, key=lambda t: (dhg._sha256_bytes(f"20270101:DEV_W1:{dom}:{t['task_id']}".encode()), str(t["task_id"])))[:4])
            self.assertEqual(sorted(t["task_id"] for t in flat_res["dev_hold"] if t["domain"] == dom), exp_ids)
        # 2. DEV_W2 with `archetype` present (hold_per_domain=6): order-invariant, 0% overlap, exact archetype coverage
        dev_w2 = pag.generate_pool_tasks(pag.PoolId.DEV_W2, strip_internal=True)
        r1 = dhg.split_dev_pool_stratified(dev_w2, hold_per_domain=6, seed=20270101)
        r2 = dhg.split_dev_pool_stratified(list(reversed(dev_w2)), hold_per_domain=6, seed=20270101)
        self.assertEqual((r1["manifest"], r1["manifest_sha256"]), (r2["manifest"], r2["manifest_sha256"]))
        self.assertTrue(r1["manifest"]["overlap_ok"])
        self.assertEqual(r1["manifest"]["overlap_counts"], {"task_id": 0, "normalized_prompt_sha256": 0, "symbol_name": 0})
        self.assertEqual((len(r1["dev_hold"]), len(r1["dev_train"])), (24, 136))
        for dom, exp_n in (("triton_blackwell_kernels", 6), ("systems_and_meta_policy", 4), ("multifile_python_bugfix", 6), ("latest_noble_nssa_kernels", 6)):
            self.assertEqual(len({t["archetype"] for t in r1["dev_hold"] if t["domain"] == dom}), exp_n)


class TestDevHoldGate(unittest.TestCase):
    def test_gate_proceed_when_all_criteria_met(self) -> None:
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={
                "triton_blackwell_kernels": 0,
                "multifile_python_bugfix": 2,
                "systems_and_meta_policy": 2,
                "latest_noble_nssa_kernels": 0,
            },
            cand_pass_by_dom={
                "triton_blackwell_kernels": 1,
                "multifile_python_bugfix": 3,
                "systems_and_meta_policy": 3,
                "latest_noble_nssa_kernels": 0,
            },
        )
        res = dhg.evaluate_dev_hold_gate(b0, cand, pool_id="DEV_W1_HOLD")
        self.assertEqual(res["decision"], dhg.DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL.value)
        self.assertTrue(res["proceed"])
        self.assertEqual(res["failure_reasons"], [])
        self.assertEqual(res["b0_passed"], 4)
        self.assertEqual(res["cand_passed"], 7)
        self.assertEqual(res["net_gain"], 3)
        self.assertEqual(res["hard_domain_cand_passed"], 1)
        self.assertEqual(res["cand_trunc_rate"], 0.0)
        self.assertEqual(len(res["receipt_sha256"]), 64)

    def test_gate_fast_fail_on_low_net_gain(self) -> None:
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={
                "triton_blackwell_kernels": 1,
                "multifile_python_bugfix": 2,
                "systems_and_meta_policy": 2,
                "latest_noble_nssa_kernels": 1,
            },
            cand_pass_by_dom={
                "triton_blackwell_kernels": 2,
                "multifile_python_bugfix": 2,
                "systems_and_meta_policy": 3,
                "latest_noble_nssa_kernels": 1,
            },
        )
        res = dhg.evaluate_dev_hold_gate(b0, cand, pool_id="DEV_W1_HOLD", min_net_gain=3)
        self.assertEqual(res["decision"], dhg.DevHoldDecision.FAST_FAIL_NO_LEARNING.value)
        self.assertFalse(res["proceed"])
        self.assertEqual(res["net_gain"], 2)
        self.assertEqual(res["failure_reasons"], [dhg.DevHoldFailureReason.NET_GAIN_BELOW_MIN.value])

    def test_gate_fast_fail_on_zero_hard_domain_passes(self) -> None:
        # Huge gain (+4) strictly on easy domains, 0 passes on hard domains -> MUST fast-fail!
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={
                "triton_blackwell_kernels": 0,
                "multifile_python_bugfix": 1,
                "systems_and_meta_policy": 1,
                "latest_noble_nssa_kernels": 0,
            },
            cand_pass_by_dom={
                "triton_blackwell_kernels": 0,
                "multifile_python_bugfix": 3,
                "systems_and_meta_policy": 3,
                "latest_noble_nssa_kernels": 0,
            },
        )
        res = dhg.evaluate_dev_hold_gate(b0, cand, pool_id="DEV_W1_HOLD")
        self.assertEqual(res["decision"], dhg.DevHoldDecision.FAST_FAIL_NO_LEARNING.value)
        self.assertFalse(res["proceed"])
        self.assertEqual(res["net_gain"], 4)
        self.assertEqual(res["hard_domain_cand_passed"], 0)
        self.assertEqual(
            res["failure_reasons"],
            [dhg.DevHoldFailureReason.HARD_DOMAIN_PASSES_BELOW_MIN.value],
        )

    def test_gate_fast_fail_on_truncation_breach(self) -> None:
        # 1/16 = 0.0625 > 0.05 -> MUST fast-fail even with strong net gain & hard domain passes
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={
                "triton_blackwell_kernels": 0,
                "multifile_python_bugfix": 1,
                "systems_and_meta_policy": 1,
                "latest_noble_nssa_kernels": 0,
            },
            cand_pass_by_dom={
                "triton_blackwell_kernels": 2,
                "multifile_python_bugfix": 3,
                "systems_and_meta_policy": 3,
                "latest_noble_nssa_kernels": 2,
            },
            cand_trunc_by_dom={"systems_and_meta_policy": 1},
        )
        res = dhg.evaluate_dev_hold_gate(b0, cand, pool_id="DEV_W1_HOLD", max_trunc_rate=0.05)
        self.assertEqual(res["decision"], dhg.DevHoldDecision.FAST_FAIL_NO_LEARNING.value)
        self.assertFalse(res["proceed"])
        self.assertEqual(res["cand_truncated_count"], 1)
        self.assertAlmostEqual(res["cand_trunc_rate"], 1.0 / 16.0, places=5)
        self.assertEqual(
            res["failure_reasons"],
            [dhg.DevHoldFailureReason.CAND_TRUNCATION_ABOVE_MAX.value],
        )

    def test_gate_exact_truncation_boundary_passes(self) -> None:
        # 1/20 = 0.05 <= 0.05 -> allowed
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={
                "triton_blackwell_kernels": 0,
                "multifile_python_bugfix": 1,
                "systems_and_meta_policy": 1,
                "latest_noble_nssa_kernels": 0,
            },
            cand_pass_by_dom={
                "triton_blackwell_kernels": 2,
                "multifile_python_bugfix": 3,
                "systems_and_meta_policy": 3,
                "latest_noble_nssa_kernels": 1,
            },
            per_dom=5,
            cand_trunc_by_dom={"multifile_python_bugfix": 1},
        )
        res = dhg.evaluate_dev_hold_gate(b0, cand, pool_id="DEV_W1_HOLD", max_trunc_rate=0.05)
        self.assertEqual(res["decision"], dhg.DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL.value)
        self.assertTrue(res["proceed"])
        self.assertAlmostEqual(res["cand_trunc_rate"], 0.05, places=6)

    def test_gate_refuses_task_mismatch_and_non_dev_pool(self) -> None:
        b0, cand = _make_synthetic_per_task(
            b0_pass_by_dom={"triton_blackwell_kernels": 1},
            cand_pass_by_dom={"triton_blackwell_kernels": 4},
        )
        # Missing task in candidate
        cand_missing = dict(cand)
        dropped_tid = next(iter(cand_missing))
        cand_missing.pop(dropped_tid)
        with self.assertRaises(dhg.DevHoldError) as ctx_miss:
            dhg.evaluate_dev_hold_gate(b0, cand_missing, pool_id="DEV_W1_HOLD")
        self.assertIs(ctx_miss.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH)

        # Domain mismatch on same task_id
        cand_dom = {k: dict(v) for k, v in cand.items()}
        cand_dom[dropped_tid]["domain"] = "systems_and_meta_policy"
        if b0[dropped_tid]["domain"] == "systems_and_meta_policy":
            cand_dom[dropped_tid]["domain"] = "triton_blackwell_kernels"
        with self.assertRaises(dhg.DevHoldError) as ctx_dom:
            dhg.evaluate_dev_hold_gate(b0, cand_dom, pool_id="DEV_W1_HOLD")
        self.assertIs(ctx_dom.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_TASK_MISMATCH)

        # Non-DEV pool_id refused
        with self.assertRaises(dhg.DevHoldError) as ctx_val:
            dhg.evaluate_dev_hold_gate(b0, cand, pool_id="VAL_W1")
        self.assertIs(ctx_val.exception.code, dhg.DevHoldErrorCode.E_DEV_HOLD_NON_DEV_FORBIDDEN)

    def test_cli_split_and_evaluate_gate_roundtrip_and_non_dev_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc_gen = pag.main(["generate-pool", "--pool", "DEV_W1", "--out", str(root / "pools")])
            self.assertEqual(rc_gen, 0)

            p_split = subprocess.run(
                [
                    sys.executable,
                    str(GATE_SCRIPT),
                    "split-dev-pool",
                    "--pool-file",
                    str(root / "pools" / "DEV_W1.jsonl"),
                    "--out-dir",
                    str(root / "split"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_split.returncode, 0, p_split.stderr)
            manifest = json.loads(p_split.stdout)
            self.assertEqual(manifest["n_dev_train"], 144)
            self.assertEqual(manifest["n_dev_hold"], 16)

            # Non-DEV pool via CLI must fail closed with exit 2 and E_DEV_HOLD_NON_DEV_FORBIDDEN
            rc_val = pag.main(["generate-pool", "--pool", "VAL_W1", "--out", str(root / "pools")])
            self.assertEqual(rc_val, 0)
            p_bad = subprocess.run(
                [
                    sys.executable,
                    str(GATE_SCRIPT),
                    "split-dev-pool",
                    "--pool-file",
                    str(root / "pools" / "VAL_W1.jsonl"),
                    "--out-dir",
                    str(root / "split_bad"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_bad.returncode, 2)
            err = json.loads(p_bad.stderr)
            self.assertEqual(err["error_code"], "E_DEV_HOLD_NON_DEV_FORBIDDEN")

            # Direct CLI evaluate-gate roundtrip across vllm + cuda lane receipts + manifest seal check
            hold_rows = [
                json.loads(ln)
                for ln in (root / "split" / "dev_hold.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            b0_vllm = {}
            b0_cuda = {}
            cand_vllm = {}
            cand_cuda = {}
            for row in hold_rows:
                tid = row["task_id"]
                dom = row["domain"]
                if dom == "triton_blackwell_kernels":
                    b0_cuda[tid] = {"task_id": tid, "domain": dom, "passed": False, "truncated": False}
                    cand_cuda[tid] = {"task_id": tid, "domain": dom, "passed": True, "truncated": False}
                else:
                    b0_vllm[tid] = {"task_id": tid, "domain": dom, "passed": False, "truncated": False}
                    cand_vllm[tid] = {"task_id": tid, "domain": dom, "passed": True, "truncated": False}
            (root / "b0_vllm.json").write_text(json.dumps({"per_task": b0_vllm}), encoding="utf-8")
            (root / "b0_cuda.json").write_text(json.dumps({"per_task": b0_cuda}), encoding="utf-8")
            (root / "cand_vllm.json").write_text(json.dumps({"per_task": cand_vllm}), encoding="utf-8")
            (root / "cand_cuda.json").write_text(json.dumps({"per_task": cand_cuda}), encoding="utf-8")

            p_eval = subprocess.run(
                [
                    sys.executable,
                    str(GATE_SCRIPT),
                    "evaluate-gate",
                    "--pool-id",
                    "DEV_W1_HOLD",
                    "--split-manifest",
                    str(root / "split" / "dev_hold_split_manifest.json"),
                    "--b0-receipt",
                    str(root / "b0_vllm.json"),
                    "--b0-receipt",
                    str(root / "b0_cuda.json"),
                    "--cand-receipt",
                    str(root / "cand_vllm.json"),
                    "--cand-receipt",
                    str(root / "cand_cuda.json"),
                    "--out",
                    str(root / "gate_out.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_eval.returncode, 0, p_eval.stderr)
            gate_out = json.loads(p_eval.stdout)
            self.assertEqual(gate_out["decision"], dhg.DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL.value)
            self.assertTrue(gate_out["proceed"])
            self.assertEqual(gate_out["net_gain"], 16)

            # Tampered split manifest must fail closed
            tampered_m = dict(manifest)
            tampered_m["seed"] = 12345
            tampered_path = root / "tampered_manifest.json"
            tampered_path.write_text(json.dumps(tampered_m), encoding="utf-8")
            p_tamp = subprocess.run(
                [
                    sys.executable,
                    str(GATE_SCRIPT),
                    "evaluate-gate",
                    "--pool-id",
                    "DEV_W1_HOLD",
                    "--split-manifest",
                    str(tampered_path),
                    "--b0-receipt",
                    str(root / "b0_vllm.json"),
                    "--b0-receipt",
                    str(root / "b0_cuda.json"),
                    "--cand-receipt",
                    str(root / "cand_vllm.json"),
                    "--cand-receipt",
                    str(root / "cand_cuda.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_tamp.returncode, 2)
            self.assertEqual(json.loads(p_tamp.stderr)["error_code"], "E_DEV_HOLD_RECEIPT_INVALID")


class TestHygieneAndLatticePreflightDAG(unittest.TestCase):
    def test_no_hardcoded_home_paths_and_stdlib_only(self) -> None:
        py_src = GATE_SCRIPT.read_text(encoding="utf-8")
        ncl_src = WORKFLOW_NCL.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/home/[a-zA-Z0-9._-]+", py_src))
        self.assertIsNone(re.search(r"/home/[a-zA-Z0-9._-]+", ncl_src))

        tree = ast.parse(py_src)
        stdlib_names = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertIn(top, stdlib_names, f"Non-stdlib import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                self.assertIn(top, stdlib_names, f"Non-stdlib import: {top}")

    def test_lattice_lint_sim_and_live_cpu_smoke_both_branches(self) -> None:
        lattice_bin = _bin_path("lattice")

        p_lint = subprocess.run(
            [lattice_bin, "lint", "--strict", str(WORKFLOW_NCL)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_lint.returncode, 0, f"lattice lint failed:\n{p_lint.stdout}\n{p_lint.stderr}")
        self.assertIn("PASS (fatal=0, warnings=0)", p_lint.stdout)

        p_sim = subprocess.run(
            [lattice_bin, "sim", "--all-branches", str(WORKFLOW_NCL)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_sim.returncode, 0, f"lattice sim failed:\n{p_sim.stdout}\n{p_sim.stderr}")
        self.assertIn("deadlocked=0", p_sim.stdout)
        self.assertIn("branches=2/2 (100%)", p_sim.stdout)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Branch 1: PROCEED (B1 strongly beats B0_v58_blend on DEV_W1_HOLD)
            ld_ok = root / "ld_proceed"
            ws_ok = root / "ws_proceed"
            subprocess.run(
                [lattice_bin, "import", "--data-dir", str(ld_ok), str(WORKFLOW_NCL)],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            env_proceed = {
                **os.environ,
                "RSI_PYTHON": sys.executable,
                "RSI_BOOTSTRAP_MODE": "cpu_smoke",
                "RSI_DEV_HOLD_WS_DIR": str(ws_ok),
                "RSI_DEV_POOL_ID": "DEV_W1",
                "RSI_PARENT_ARM": "B0_v58_blend",
                "RSI_CAND_ARM": "B1",
            }
            p_ok = subprocess.run(
                [
                    lattice_bin,
                    "run",
                    "--allow-local-effects",
                    "--data-dir",
                    str(ld_ok),
                    "neon-bootstrap-dev-hold-preflight",
                ],
                cwd=str(REPO_ROOT),
                env=env_proceed,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, f"proceed branch failed:\n{p_ok.stdout}\n{p_ok.stderr}")
            self.assertIn("0 failures", p_ok.stdout)

            split_m = json.loads((ws_ok / "dev_hold_split" / "dev_hold_split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(split_m["n_dev_train"], 144)
            self.assertEqual(split_m["n_dev_hold"], 16)
            self.assertTrue(dhg.verify_split_manifest_seal(split_m))

            gate_ok = json.loads((ws_ok / "dev_hold_gate_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(gate_ok["decision"], dhg.DevHoldDecision.PROCEED_TO_PLACEBO_AND_VAL.value)
            self.assertTrue(gate_ok["proceed"])
            self.assertGreaterEqual(gate_ok["net_gain"], 3)
            self.assertGreaterEqual(gate_ok["hard_domain_cand_passed"], 1)
            self.assertLessEqual(gate_ok["cand_trunc_rate"], 0.05)

            verdict_ok = json.loads((ws_ok / "dev_hold_preflight_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict_ok["branch"], "proceed")
            self.assertTrue(verdict_ok["proceed"])
            self.assertTrue(verdict_ok["placebo_and_val_authorized"])
            self.assertFalse(verdict_ok["val_pool_burned"])

            # Verify strictly candidate-only (NO placebo receipts generated)
            eval_files_ok = [p.name for p in (ws_ok / "evals").glob("*.json")]
            self.assertFalse(any("placebo" in nm.lower() for nm in eval_files_ok))

            # Branch 2: FAST_FAIL (rule_kill fails to beat B0_v58_blend on DEV_W1_HOLD)
            ld_ff = root / "ld_fast_fail"
            ws_ff = root / "ws_fast_fail"
            subprocess.run(
                [lattice_bin, "import", "--data-dir", str(ld_ff), str(WORKFLOW_NCL)],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            env_ff = {
                **env_proceed,
                "RSI_DEV_HOLD_WS_DIR": str(ws_ff),
                "RSI_CAND_ARM": "rule_kill",
            }
            p_ff = subprocess.run(
                [
                    lattice_bin,
                    "run",
                    "--allow-local-effects",
                    "--data-dir",
                    str(ld_ff),
                    "neon-bootstrap-dev-hold-preflight",
                ],
                cwd=str(REPO_ROOT),
                env=env_ff,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ff.returncode, 0, f"fast_fail branch failed:\n{p_ff.stdout}\n{p_ff.stderr}")
            self.assertIn("0 failures", p_ff.stdout)

            gate_ff = json.loads((ws_ff / "dev_hold_gate_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(gate_ff["decision"], dhg.DevHoldDecision.FAST_FAIL_NO_LEARNING.value)
            self.assertFalse(gate_ff["proceed"])
            self.assertTrue(len(gate_ff["failure_reasons"]) >= 1)

            verdict_ff = json.loads((ws_ff / "dev_hold_preflight_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict_ff["branch"], "fast_fail")
            self.assertFalse(verdict_ff["proceed"])
            self.assertFalse(verdict_ff["placebo_and_val_authorized"])
            self.assertFalse(verdict_ff["val_pool_burned"])

            eval_files_ff = [p.name for p in (ws_ff / "evals").glob("*.json")]
            self.assertFalse(any("placebo" in nm.lower() for nm in eval_files_ff))


if __name__ == "__main__":
    unittest.main(verbosity=2)
