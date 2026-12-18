#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/compiler_lab_bridge.py` (`OnixResearch/compiler-lab`).

Verifies:
1. Live 4-way differential Cranelift verification (pure BV64 reference vs
   Cranelift IR interpreter vs Cranelift JIT `none` vs Cranelift JIT `speed`
   with `regalloc_checker=True`) across all 17 `noble-ssa/0` opcodes.
2. Exact cross-language alpha-normalized SHA-256 parity between Python
   (`swarm_comm.noble_ssa_verifier.parse_noble_ssa`) and Rust (`compiler-lab`).
3. Instruction-cost scoring & baseline speedup/cost-reduction ratios
   (SSA op count, critical-path depth, lowered Cranelift machine-code bytes &
   instruction count) plus fail-closed rejection on semantic mismatch with
   exact counterexample reporting.
4. Exact red-team static SSA error codes (`E_SSA_REDEF`, `E_SSA_UNDEF_VAR`,
   `E_SSA_BAD_OP`, `E_SSA_MISSING_RET`, `E_SSA_PARSE`) with absent `COMPLETE`.
5. Neural differential fuzzing fault-control detection (`NEURAL_FUZZ_DISCREPANCY`,
   `E_SSA_FUZZ_DISCREPANCY`, structured `NeuralFuzzDiscrepancy` finding, absent
   `COMPLETE` marker, and `CompilerLabError` on `fail_on_reject=True`).
6. Deterministic SHA-256 receipt sealing, tamper detection, zero host-path
   leakage, and live batch neural-differential fuzzing over DEV
   `dev_bootstrap.jsonl` `noble-ssa/0` functions.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_NEMOTRON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compiler_lab_bridge as clb  # noqa: E402
from swarm_comm.noble_ssa_verifier import parse_noble_ssa  # noqa: E402

ALL_17_OPS = (
    "fn all_17_ops(%a: i64, %b: i64, %c: i64) -> i64 {\n"
    "  %v0 = i64.add %a, %b\n"
    "  %v1 = i64.sub %v0, %c\n"
    "  %v2 = i64.mul %v1, 3\n"
    "  %v3 = i64.and %v2, 0x00ffffffffffffff\n"
    "  %v4 = i64.or %v3, %a\n"
    "  %v5 = i64.xor %v4, %b\n"
    "  %v6 = i64.shl %v5, %c\n"
    "  %v7 = i64.shr %v6, %a\n"
    "  %v8 = i64.lshr %v7, 5\n"
    "  %v9 = i64.ashr %v8, %b\n"
    "  %v10 = i64.eq %v9, %c\n"
    "  %v11 = i64.lt %a, %b\n"
    "  %v12 = i64.gt %b, %c\n"
    "  %v13 = i64.ult %a, %c\n"
    "  %v14 = i64.neg %v9\n"
    "  %v15 = i64.not %v14\n"
    "  %v16 = i64.xor %v10, %v11\n"
    "  %v17 = i64.or %v16, %v12\n"
    "  %v18 = i64.xor %v17, %v13\n"
    "  %out = i64.select %v18, %v15, %v9\n"
    "  ret %out\n"
    "}\n"
)

BASELINE_SLOW = (
    "fn affine_slow(%a: i64, %b: i64) -> i64 {\n"
    "  %t0 = i64.mul %a, 2\n"
    "  %t1 = i64.add %t0, 0\n"
    "  %t2 = i64.xor %t1, 0\n"
    "  %t3 = i64.add %t2, %b\n"
    "  %t4 = i64.sub %t3, 0\n"
    "  ret %t4\n"
    "}\n"
)

CANDIDATE_FAST = (
    "fn affine_fast(%a: i64, %b: i64) -> i64 {\n"
    "  %t0 = i64.shl %a, 1\n"
    "  %out = i64.add %t0, %b\n"
    "  ret %out\n"
    "}\n"
)

CANDIDATE_WRONG = (
    "fn affine_wrong(%a: i64, %b: i64) -> i64 {\n"
    "  %t0 = i64.shl %a, 1\n"
    "  %out = i64.sub %t0, %b\n"
    "  ret %out\n"
    "}\n"
)


class TestCompilerLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `compiler-lab` Rust binary."""

    def test_01_all_17_opcodes_differential_pass_and_alpha_sha_parity(self) -> None:
        py_alpha_sha = parse_noble_ssa(ALL_17_OPS).alpha_normalized_sha256()
        with tempfile.TemporaryDirectory(prefix="test-clb-all17-") as td:
            out_dir = Path(td) / "score-all17"
            res = clb.score_noble_ssa(
                ALL_17_OPS,
                candidate_id="all-17-ops",
                regalloc_checker=True,
                out_dir=out_dir,
                fail_on_reject=True,
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.verdict, "PASS")
            self.assertEqual(res.err_code, "E_NONE")
            self.assertEqual(res.returncode, 0)
            self.assertTrue(res.complete_marker_exists)
            self.assertTrue(res.receipt_seal_verified)
            self.assertEqual(res.alpha_ssa_sha256, py_alpha_sha)
            self.assertEqual(res.vectors_evaluated, 128)
            self.assertEqual(res.discrepancy_count, 0)
            self.assertTrue(res.jit_executed)
            self.assertEqual(res.ssa_op_count, 20)
            self.assertIsNotNone(res.machine_code_bytes_opt)
            self.assertGreater(res.machine_code_bytes_opt or 0, 0)
            self.assertGreater(res.machine_inst_count_opt or 0, 0)

            raw_receipt = (out_dir / "noble_ssa_receipt.json").read_text(encoding="utf-8")
            for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                self.assertNotIn(forbidden, raw_receipt)

    def test_02_baseline_cost_reduction_and_semantic_mismatch_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-clb-base-") as td:
            out_fast = Path(td) / "fast"
            res_fast = clb.score_noble_ssa(
                CANDIDATE_FAST,
                baseline_ssa=BASELINE_SLOW,
                candidate_id="affine-fast",
                out_dir=out_fast,
                fail_on_reject=True,
            )
            self.assertTrue(res_fast.ok)
            self.assertEqual(res_fast.verdict, "PASS")
            self.assertTrue(res_fast.semantic_equivalent)
            self.assertTrue(res_fast.strictly_better_cost)
            self.assertGreater(res_fast.composite_cost_reduction_ratio or 0.0, 1.0)
            self.assertGreater(res_fast.cost_reduction_pct or 0.0, 0.0)
            self.assertIsNotNone(res_fast.baseline_comparison)
            self.assertEqual(res_fast.baseline_comparison["ssa_op_delta"], 3)
            self.assertEqual(res_fast.baseline_comparison["critical_path_delta"], 3)

            out_wrong = Path(td) / "wrong"
            res_wrong = clb.score_noble_ssa(
                CANDIDATE_WRONG,
                baseline_ssa=BASELINE_SLOW,
                candidate_id="affine-wrong",
                out_dir=out_wrong,
                fail_on_reject=False,
            )
            self.assertFalse(res_wrong.ok)
            self.assertEqual(res_wrong.verdict, "BASELINE_MISMATCH")
            self.assertEqual(res_wrong.err_code, "E_SSA_BASELINE_MISMATCH")
            self.assertNotEqual(res_wrong.returncode, 0)
            self.assertFalse(res_wrong.complete_marker_exists)
            self.assertTrue(res_wrong.receipt_seal_verified)
            self.assertFalse(res_wrong.semantic_equivalent)
            self.assertFalse(res_wrong.strictly_better_cost)
            self.assertIsNotNone(res_wrong.baseline_comparison["first_counterexample"])

    def test_03_exact_red_team_ssa_error_codes(self) -> None:
        cases = [
            (
                "redef",
                "fn f(%a: i64) -> i64 {\n  %x = i64.add %a, 1\n  %x = i64.add %x, 2\n  ret %x\n}\n",
                "E_SSA_REDEF",
            ),
            (
                "undef",
                "fn f(%a: i64) -> i64 {\n  %x = i64.add %a, %ghost\n  ret %x\n}\n",
                "E_SSA_UNDEF_VAR",
            ),
            (
                "bad-op",
                "fn f(%a: i64) -> i64 {\n  %x = i64.sdiv %a, 2\n  ret %x\n}\n",
                "E_SSA_BAD_OP",
            ),
            (
                "missing-ret",
                "fn f(%a: i64) -> i64 {\n  %x = i64.add %a, 1\n}\n",
                "E_SSA_MISSING_RET",
            ),
        ]
        for label, src, expected_code in cases:
            with self.subTest(case=label):
                res = clb.score_noble_ssa(src, candidate_id=f"redteam-{label}")
                self.assertFalse(res.ok)
                self.assertEqual(res.verdict, "PARSE_ERROR")
                self.assertEqual(res.err_code, expected_code)
                self.assertFalse(res.complete_marker_exists)
                self.assertTrue(res.receipt_seal_verified)

    def test_04_fault_control_catches_neural_fuzz_discrepancy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-clb-fault-") as td:
            out_dir = Path(td) / "fault"
            with self.assertRaises(clb.CompilerLabError) as ctx:
                clb.score_noble_ssa(
                    CANDIDATE_FAST,
                    candidate_id="fault-control",
                    inject_fault_control=True,
                    out_dir=out_dir,
                    fail_on_reject=True,
                )
            res = ctx.exception.result
            self.assertFalse(res.ok)
            self.assertEqual(res.verdict, "NEURAL_FUZZ_DISCREPANCY")
            self.assertEqual(res.err_code, "E_SSA_FUZZ_DISCREPANCY")
            self.assertFalse(res.complete_marker_exists)
            self.assertTrue(res.receipt_seal_verified)
            self.assertGreaterEqual(res.discrepancy_count, 1)
            kinds = {d.kind for d in res.discrepancies}
            self.assertIn("reference_vs_jit_opt", kinds)

    def test_05_determinism_and_seal_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-clb-det-") as td:
            out1 = Path(td) / "r1"
            out2 = Path(td) / "r2"
            r1 = clb.score_noble_ssa(
                CANDIDATE_FAST, baseline_ssa=BASELINE_SLOW, candidate_id="det", out_dir=out1
            )
            r2 = clb.score_noble_ssa(
                CANDIDATE_FAST, baseline_ssa=BASELINE_SLOW, candidate_id="det", out_dir=out2
            )
            self.assertEqual(r1.receipt_sha256, r2.receipt_sha256)
            self.assertEqual(
                (out1 / "noble_ssa_receipt.json").read_bytes(),
                (out2 / "noble_ssa_receipt.json").read_bytes(),
            )

            tampered = Path(td) / "tampered.json"
            tampered.write_text(
                (out1 / "noble_ssa_receipt.json")
                .read_text(encoding="utf-8")
                .replace('"PASS"', '"TAMPERED"'),
                encoding="utf-8",
            )
            self.assertFalse(clb.verify_compiler_lab_receipt_seal(tampered))

    def test_06_live_batch_diff_and_dev_seed_neural_fuzzing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-clb-batch-") as td:
            # 1) Mixed synthesis batch (valid improvement + wrong baseline + syntax error)
            batch = [
                {
                    "id": "synth-fast",
                    "candidate_ssa": CANDIDATE_FAST,
                    "baseline_ssa": BASELINE_SLOW,
                },
                {
                    "id": "synth-wrong",
                    "candidate_ssa": CANDIDATE_WRONG,
                    "baseline_ssa": BASELINE_SLOW,
                },
                {
                    "id": "synth-bad-syntax",
                    "candidate_ssa": "fn bad(%a: i64) -> i64 {\n  %x = i64.bogus %a\n  ret %x\n}\n",
                },
            ]
            out_batch = Path(td) / "batch"
            diff = clb.diff_noble_ssa_corpus(
                batch,
                out_dir=out_batch,
                fail_on_discrepancy=True,
            )
            self.assertTrue(diff.ok)
            self.assertEqual(diff.verdict, "PASS")
            self.assertTrue(diff.complete_marker_exists)
            self.assertTrue(diff.receipt_seal_verified)
            self.assertEqual(diff.total_candidates, 3)
            self.assertEqual(diff.valid_ssa_count, 2)
            self.assertEqual(diff.parse_error_count, 1)
            self.assertEqual(diff.baseline_equivalent_count, 1)
            self.assertEqual(diff.baseline_mismatch_count, 1)
            self.assertEqual(diff.improved_cost_count, 1)
            self.assertEqual(diff.discrepancy_count, 0)
            self.assertEqual(diff.best_candidate_id, "synth-fast")

            # 2) Live DEV seed corpus (`dev_bootstrap.jsonl`) neural fuzz sweep
            #    + 100% exact Rust-vs-Python parser/error-code parity check.
            out_dev = Path(td) / "dev-fuzz"
            dev_records = clb.extract_dev_seed_ssa_records(max_records=16)
            dev_diff = clb.diff_noble_ssa_corpus(
                dev_records,
                regalloc_checker=True,
                out_dir=out_dev,
                fail_on_discrepancy=True,
            )
            self.assertTrue(dev_diff.ok)
            self.assertEqual(dev_diff.verdict, "PASS")
            self.assertEqual(dev_diff.total_candidates, 16)
            self.assertGreater(dev_diff.valid_ssa_count, 0)
            self.assertEqual(
                dev_diff.valid_ssa_count + dev_diff.parse_error_count,
                dev_diff.total_candidates,
            )
            self.assertEqual(dev_diff.discrepancy_count, 0)

            from swarm_comm.noble_ssa_verifier import SsaError  # noqa: PLC0415

            for rec, summary in zip(dev_records, dev_diff.per_candidate):
                try:
                    py_fn = parse_noble_ssa(rec["candidate_ssa"])
                    py_code = "E_NONE"
                    py_alpha = py_fn.alpha_normalized_sha256()
                except SsaError as exc:
                    py_code = exc.code
                    py_alpha = None
                self.assertEqual(summary["err_code"], py_code, msg=rec["id"])
                if py_alpha is not None:
                    self.assertEqual(summary["alpha_ssa_sha256"], py_alpha, msg=rec["id"])


if __name__ == "__main__":
    unittest.main()
