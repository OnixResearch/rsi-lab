"""Unit, red-team, counterexample-loop, equal-budget, fresh-process reload, and live Rust `compiler-lab` Cranelift JIT tests for `Wave K4-CompilerLib-RSI`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
for _p in (str(_RSI_DIR), str(_RSI_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave_k4_compilerlib_rsi as k4  # noqa: E402


class TestWaveK4CompilerLibRsi(unittest.TestCase):
    def test_red_team_rule_verifier_exact_error_codes_and_counterexample(self) -> None:
        # 1. Unsound rule -> E_RULE_UNSOUND with exact 64-bit counterexample (env, lhs_val, rhs_val)
        with self.assertRaises(k4.K4Error) as c1:
            k4.verify_and_build_rule("(add $x $y)", "(xor $x $y)", rule_id="bad1")
        self.assertEqual(c1.exception.code, "E_RULE_UNSOUND")
        cex = c1.exception.counterexample
        self.assertIsNotNone(cex)
        assert cex is not None
        self.assertIn("env", cex)
        self.assertIn("lhs_val", cex)
        self.assertIn("rhs_val", cex)
        self.assertNotEqual(cex["lhs_val"], cex["rhs_val"])
        self.assertEqual(k4.eval_expr(k4.parse_sexpr("(add $x $y)"), cex["env"]), cex["lhs_val"])
        self.assertEqual(k4.eval_expr(k4.parse_sexpr("(xor $x $y)"), cex["env"]), cex["rhs_val"])

        # 2. Non-shrinking rule -> E_RULE_NO_SHRINK
        with self.assertRaises(k4.K4Error) as c2:
            k4.verify_and_build_rule("(add $x $y)", "(add $y $x)", rule_id="bad2")
        self.assertEqual(c2.exception.code, "E_RULE_NO_SHRINK")

        # 3. Free var in RHS -> E_RULE_FREE_VAR
        with self.assertRaises(k4.K4Error) as c3:
            k4.verify_and_build_rule("(add $x 0)", "$z", rule_id="bad3")
        self.assertEqual(c3.exception.code, "E_RULE_FREE_VAR")

        # 4. Bad syntax -> E_RULE_PARSE
        with self.assertRaises(k4.K4Error) as c4:
            k4.verify_and_build_rule("(bogus $x $y)", "$x", rule_id="bad4")
        self.assertEqual(c4.exception.code, "E_RULE_PARSE")

        # 5. Oversized LHS -> E_RULE_TOO_LARGE
        big = "$x"
        for _ in range(14):
            big = f"(add {big} $y)"
        with self.assertRaises(k4.K4Error) as c5:
            k4.verify_and_build_rule(big, "$x", rule_id="bad5")
        self.assertEqual(c5.exception.code, "E_RULE_TOO_LARGE")

    def test_counterexample_feedback_formatting(self) -> None:
        with self.assertRaises(k4.K4Error) as exc:
            k4.verify_and_build_rule("(add $x $y)", "(xor $x $y)", rule_id="bad_cex")
        f = k4.RuleFailure("E_RULE_UNSOUND", "(add $x $y)", "(xor $x $y)", str(exc.exception), exc.exception.counterexample)
        fb = k4.format_counterexample_feedback([f], [])
        self.assertIn("UNSOUND", fb)
        self.assertIn("LHS=", fb)
        self.assertIn("RHS=", fb)
        self.assertIn("END_RULES", fb)

        # When Turn 1 had no failures and verified rules exist, feedback requests additional distinct rules
        r_ok = k4.verify_and_build_rule("(and (or $x $y) (not (and $x $y)))", "(xor $x $y)", rule_id="ok1")
        fb2 = k4.format_counterexample_feedback([], [r_ok])
        self.assertIn("Verified so far", fb2)
        self.assertIn("ADDITIONAL", fb2)

    def test_unified_max_tokens_and_request_hygiene(self) -> None:
        body = k4.build_chat_request_body(
            "nemotron-test",
            [{"role": "system", "content": k4.K4_PROPOSER_SYS}, {"role": "user", "content": "hi"}],
            temperature=0.7,
            seed=42,
        )
        self.assertEqual(body["max_tokens"], k4.K4_UNIFIED_MAX_TOKENS)
        self.assertEqual(body["max_tokens"], 2048)
        self.assertEqual(body["stop"], ["END_RULES"])
        self.assertTrue(body["return_token_ids"])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_fresh_process_sha256_reload_and_tamper_refusal(self) -> None:
        r0 = k4.verify_and_build_rule("(sub (mul (or $x $y) 2) (xor $x $y))", "(add $x $y)", rule_id="r0")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lib.json"
            sha = k4.save_library_json(p, [r0], meta={"gen": 1})
            reloaded, pid = k4.reload_library_fresh_process(p, sha)
            self.assertEqual(len(reloaded), 1)
            self.assertGreater(pid, 0)
            # Tampered SHA -> E_LIB_SHA_MISMATCH
            with self.assertRaises(k4.K4Error) as ct:
                k4.reload_library_fresh_process(p, "0" * 64)
            self.assertEqual(ct.exception.code, "E_LIB_SHA_MISMATCH")

    def test_counterexample_repair_recovery_and_equal_budget_accounting(self) -> None:
        dev_a, dev_b, _ = k4.build_k4_splits(dev_per_family=2)
        call_counter = {"n": 0}

        def fake_chat(endpoint: str, model_id: str, messages: list[dict[str, str]], temp: float, seed: int) -> dict[str, object]:
            call_counter["n"] += 1
            if len(messages) == 2:
                # Turn 1: deliberately emit an unsound rule to trigger counterexample feedback
                return {
                    "raw": f"// CHECK seed={seed}\nRULE: (sub (mul (or $x $y) 2) (xor $x $y)) -> (xor $x $y)\n",
                    "finish_reason": "stop",
                    "has_think": False,
                    "n_tok": 32,
                }
            # Turn 2: assert exact counterexample was delivered, then emit repaired sound rule
            last_user = messages[-1]["content"]
            assert "UNSOUND" in last_user and "LHS=" in last_user and "RHS=" in last_user
            return {
                "raw": f"// CHECK repaired seed={seed}\nRULE: (sub (mul (or $x $y) 2) (xor $x $y)) -> (add $x $y)\n",
                "finish_reason": "stop",
                "has_think": False,
                "n_tok": 36,
            }

        base_a = {t.task_id: 20 for t in dev_a}
        base_b = {t.task_id: 40 for t in dev_b}
        r_l1, st_l1 = k4._propose_rules_for_tasks(
            "http://mock", "m", dev_a, residual_rules=[], base_insts=base_a,
            seed=1, samples_per_task=1, max_repair_turns=1, origin="l1", max_workers=4, chat_fn=fake_chat,
        )
        _, st_l2 = k4._propose_rules_for_tasks(
            "http://mock", "m", dev_b, residual_rules=r_l1, base_insts=base_b,
            seed=2, samples_per_task=1, max_repair_turns=1, origin="l2", max_workers=4, chat_fn=fake_chat,
        )
        _, st_fb = k4._propose_rules_for_tasks(
            "http://mock", "m", dev_b, residual_rules=[], base_insts=base_b,
            seed=3, samples_per_task=1, max_repair_turns=1, origin="fb", max_workers=4, chat_fn=fake_chat,
        )
        _, st_pl = k4._propose_rules_for_tasks(
            "http://mock", "m", dev_b, residual_rules=[], base_insts=base_b,
            seed=4, samples_per_task=1, max_repair_turns=1, origin="pl", max_workers=4, chat_fn=fake_chat,
        )
        _, st_fl = k4._propose_rules_for_tasks(
            "http://mock", "m", dev_a + dev_b, residual_rules=[], base_insts={**base_a, **base_b},
            seed=5, samples_per_task=1, max_repair_turns=1, origin="flat", max_workers=4, chat_fn=fake_chat,
        )

        # Counterexample repair recovered the sound rule on Turn 2
        self.assertGreaterEqual(st_l1["repair_recovered_rules"], 1)
        self.assertEqual(len(r_l1), 1)
        self.assertEqual(st_l1["total_calls"], 24)
        self.assertEqual(st_fl["total_calls"], 48)
        self.assertEqual(st_l1["trunc_rate"], 0.0)
        self.assertEqual(st_l1["raw_think_token_hits"], 0)
        self.assertEqual(st_l1["distinct_ratio"], 1.0)

        budgets = k4.assert_equal_arm_budgets(st_l1, st_l2, st_fb, st_pl, st_fl)
        self.assertEqual(budgets, {"l2_recursive": 48, "l_flat": 48, "l1_union_fresh_b": 48, "l2_placebo_parent": 48})

        # Tampered budget must raise E_BUDGET_MISMATCH
        bad_flat = dict(st_fl)
        bad_flat["total_calls"] = 47
        with self.assertRaises(k4.K4Error) as cb:
            k4.assert_equal_arm_budgets(st_l1, st_l2, st_fb, st_pl, bad_flat)
        self.assertEqual(cb.exception.code, "E_BUDGET_MISMATCH")

    def test_cross_seed_turn1_distinctness_and_lockbox_fail_closed_schema(self) -> None:
        # Cross-seed Turn-1 distinctness detects duplicate greedy outputs across seeds
        dup = k4.compute_cross_seed_turn1_distinct_ratio({("l1", "t0"): ["aaa", "aaa", "aaa", "bbb"]})
        self.assertEqual(dup, 0.5)
        uniq = k4.compute_cross_seed_turn1_distinct_ratio({("l1", "t0"): ["a", "b", "c", "d"]})
        self.assertEqual(uniq, 1.0)

        # Missing `sexpr`/`expr_sexpr` in blind lockbox task MUST fail closed (no silent baseline_ssa fallback!)
        with self.assertRaises(k4.K4Error) as cs:
            k4._rewrite_lockbox_tasks([{"task_id": "lb-001", "baseline_ssa": "fn f(%a: i64) -> i64 { ret %a }"}], [])
        self.assertEqual(cs.exception.code, "E_LOCKBOX_SCHEMA_MISMATCH")

        # Forbidden leaked key in public_tasks MUST fail closed with E_LOCKBOX_ZERO_LEAK
        with self.assertRaises(k4.K4Error) as cl:
            k4._assert_blind_lockbox_zero_leak(
                {"tasks": [{"task_id": "lb-001", "expected": {}, "hidden_vectors": [], "reference_ssa": "fn x()"}]}
            )
        self.assertEqual(cl.exception.code, "E_LOCKBOX_ZERO_LEAK")

    def test_stage1a_cranelift_headroom_and_hop2_compounding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = k4.main(["stage1a", "--ws-dir", td])
            self.assertEqual(rc, 0)
            res = json.loads((Path(td) / "stage1a_cpu_probe.json").read_text(encoding="utf-8"))
            self.assertTrue(res["stage1a_pass"])
            self.assertGreaterEqual(res["oracle_full_geomean"], 2.50)
            self.assertEqual(res["oracle_full_solve_rate"], 1.0)
            self.assertEqual(res["oracle_hop1_solve_rate"], 0.0)
            self.assertEqual(res["k_enum_solve_rate"], 0.0)
            self.assertEqual(res["placebo_geomean"], 1.0)
            for fam in k4.K4_FAMILIES:
                self.assertGreater(res["oracle_hop1_by_family"][fam]["geomean_speedup"], 1.00)
                self.assertGreaterEqual(res["oracle_full_by_family"][fam]["geomean_speedup"], 1.50)
                self.assertGreater(
                    res["oracle_full_by_family"][fam]["geomean_speedup"],
                    res["oracle_hop1_by_family"][fam]["geomean_speedup"],
                )


if __name__ == "__main__":
    unittest.main()
