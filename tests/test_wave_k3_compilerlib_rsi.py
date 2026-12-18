"""Unit, red-team, fresh-process reload, and live Rust `compiler-lab` Cranelift JIT tests for `Wave K3-CompilerLib-RSI`."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
for _p in (str(_RSI_DIR), str(_RSI_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave_k3_compilerlib_rsi as k3  # noqa: E402


class TestWaveK3CompilerLibRsi(unittest.TestCase):
    def test_red_team_rule_verifier_exact_error_codes(self) -> None:
        # Unsound rule -> E_RULE_UNSOUND
        with self.assertRaises(k3.K3Error) as c1:
            k3.verify_and_build_rule("(add $x $y)", "(xor $x $y)", rule_id="bad1")
        self.assertEqual(c1.exception.code, "E_RULE_UNSOUND")

        # Non-shrinking rule -> E_RULE_NO_SHRINK
        with self.assertRaises(k3.K3Error) as c2:
            k3.verify_and_build_rule("(add $x $y)", "(add $y $x)", rule_id="bad2")
        self.assertEqual(c2.exception.code, "E_RULE_NO_SHRINK")

        # Free var in RHS -> E_RULE_FREE_VAR
        with self.assertRaises(k3.K3Error) as c3:
            k3.verify_and_build_rule("(add $x 0)", "$z", rule_id="bad3")
        self.assertEqual(c3.exception.code, "E_RULE_FREE_VAR")

        # Bad syntax -> E_RULE_PARSE
        with self.assertRaises(k3.K3Error) as c4:
            k3.verify_and_build_rule("(bogus $x $y)", "$x", rule_id="bad4")
        self.assertEqual(c4.exception.code, "E_RULE_PARSE")

    def test_fresh_process_sha256_reload_and_tamper_refusal(self) -> None:
        r0 = k3.verify_and_build_rule("(add (xor $x $y) (shl (and $x $y) 1))", "(add $x $y)", rule_id="r0")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lib.json"
            sha = k3.save_library_json(p, [r0], meta={"gen": 1})
            reloaded, pid = k3.reload_library_fresh_process(p, sha)
            self.assertEqual(len(reloaded), 1)
            self.assertGreater(pid, 0)
            # Tampered SHA -> E_LIB_SHA_MISMATCH
            with self.assertRaises(k3.K3Error) as ct:
                k3.reload_library_fresh_process(p, "0" * 64)
            self.assertEqual(ct.exception.code, "E_LIB_SHA_MISMATCH")

    def test_stage1a_cranelift_headroom_and_hop2_compounding(self) -> None:
        _, _, eval_f = k3.build_k3_splits()
        ora_h1 = [k3.verify_and_build_rule(l, r, rule_id=rid) for rid, l, r in k3.ORACLE_HOP1_RULES]
        ora_all = ora_h1 + [k3.verify_and_build_rule(l, r, rule_id=rid) for rid, l, r in k3.ORACLE_HOP2_RULES]
        l0 = k3.evaluate_library_with_compiler_lab(eval_f, [])
        h1 = k3.evaluate_library_with_compiler_lab(eval_f, ora_h1, base_insts=l0["base_insts"])
        full = k3.evaluate_library_with_compiler_lab(eval_f, ora_all, base_insts=l0["base_insts"])
        self.assertEqual(full["discrepancy_count"], 0)
        self.assertGreaterEqual(full["geomean_speedup"], 1.50)
        for fam in k3.K3_FAMILIES:
            self.assertGreaterEqual(full["by_family"][fam]["geomean_speedup"], 1.50, f"Family {fam} headroom < 1.5x")
            self.assertGreater(full["by_family"][fam]["geomean_speedup"], h1["by_family"][fam]["geomean_speedup"], f"Family {fam} Hop-2 did not compound over Hop-1")


if __name__ == "__main__":
    unittest.main()
