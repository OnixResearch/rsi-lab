"""Unit & live CLI tests for standalone Shift-Left RSI modules (pytest + unittest compatible)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"))

from logit_margin_probe import LogitProbePair, ProbeVerdict, evaluate_logit_margin_probe
from noble_eval_batch import DEFAULT_NOBLE_BIN, NobleEvalStreamClient, eval_noble_batch
from repair_diff_distill import (
    compute_contrastive_odds_loss_scalar,
    compute_token_diff_weights,
    extract_repair_pairs_from_search_rows,
)


class ShiftLeftRsiModulesTests(unittest.TestCase):
    def test_repair_diff_weights_focus_gradient_on_bug_fix_tokens(self) -> None:
        rejected = [10, 11, 12, 99, 14, 15, 16, 17, 18, 19]
        chosen = [10, 11, 12, 42, 43, 14, 15, 16, 17, 18, 19]
        res = compute_token_diff_weights(
            rejected,
            chosen,
            diff_weight=4.0,
            context_weight=1.5,
            boilerplate_weight=0.25,
            context_radius=1,
            normalize_mean=True,
        )
        self.assertEqual(res.diff_token_count, 2)
        self.assertEqual(res.total_token_count, len(chosen))
        self.assertAlmostEqual(sum(res.weights) / len(res.weights), 1.0, places=4)
        self.assertGreater(res.weights[3], res.weights[2])
        self.assertGreater(res.weights[2], res.weights[0])
        self.assertGreater(res.weights[4], res.weights[5])
        self.assertGreater(res.weights[5], res.weights[9])

    def test_contrastive_odds_loss_monotone_and_numerically_stable(self) -> None:
        loss_good, m_good = compute_contrastive_odds_loss_scalar(-0.5, -2.5, beta=0.5)
        loss_bad, m_bad = compute_contrastive_odds_loss_scalar(-2.5, -0.5, beta=0.5)
        self.assertAlmostEqual(m_good, 2.0)
        self.assertAlmostEqual(m_bad, -2.0)
        self.assertLess(loss_good, loss_bad)
        loss_ext, _ = compute_contrastive_odds_loss_scalar(-1000.0, 0.0, beta=1.0)
        self.assertTrue(math.isfinite(loss_ext) and loss_ext > 999.0)

    def test_extract_repair_pairs_rejects_teacher_calls_and_zero_diff(self) -> None:
        rows = [
            {
                "task_id": "t1",
                "family": "ct_mask",
                "cluster": 2,
                "prompt": "fix",
                "turn0_rejected": "pub fn f(x: u64) -> i64 { while x > 0u64 {} return 0i64; }",
                "completion": "pub fn f(x: u64) -> i64 { return x as i64; }",
                "turn0_err_code": "E_R2N_UNBOUNDED_LOOP_FORBIDDEN",
                "teacher_calls": 0,
            },
            {
                "task_id": "t2_same",
                "family": "ct_mask",
                "cluster": 2,
                "prompt": "fix",
                "turn0_rejected": "pub fn g(x: u64) -> i64 { return x as i64; }",
                "completion": "pub fn g(x: u64) -> i64 { return x as i64; }",
                "teacher_calls": 0,
            },
        ]
        pairs = extract_repair_pairs_from_search_rows(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].task_id, "t1")
        self.assertGreaterEqual(pairs[0].diff_line_count, 1)
        self.assertEqual(pairs[0].teacher_calls, 0)

        with self.assertRaisesRegex(ValueError, "E_TEACHER_CALLS_FORBIDDEN"):
            extract_repair_pairs_from_search_rows(
                [{"task_id": "bad", "teacher_calls": 1, "completion": "a", "rejected": "b"}]
            )

    def test_logit_margin_probe_pass_weak_and_poisoned(self) -> None:
        pairs = [
            LogitProbePair("p1", "prompt1", "for i in 0..n", "while i < n", is_antipattern=True),
            LogitProbePair("p2", "prompt2", "a & m", "a.wrapping_and(m)", is_antipattern=True),
        ]

        def good_scorer(model: str, _p: str, comp: str) -> float:
            if model == "parent":
                return -1.0
            return -0.6 if comp in ("for i in 0..n", "a & m") else -1.3

        summary_ok = evaluate_logit_margin_probe(
            pairs, parent_model="parent", child_model="child", score_completion_mean_logp=good_scorer
        )
        self.assertEqual(summary_ok.verdict, ProbeVerdict.PASS)
        self.assertEqual(summary_ok.improved_pairs, 2)
        self.assertEqual(summary_ok.antipattern_inflations, 0)

        def poisoned_scorer(model: str, _p: str, comp: str) -> float:
            if model == "parent":
                return -1.0
            return -0.5 if comp in ("for i in 0..n", "a & m") else -0.4

        summary_bad = evaluate_logit_margin_probe(
            pairs, parent_model="parent", child_model="child", score_completion_mean_logp=poisoned_scorer
        )
        self.assertEqual(summary_bad.verdict, ProbeVerdict.REJECT_POISONED)
        self.assertEqual(summary_bad.antipattern_inflations, 2)

    def test_live_noble_eval_batch_and_stream(self) -> None:
        if not DEFAULT_NOBLE_BIN.is_file():
            self.skipTest("noble-rust-to-nssa not installed")
        reqs = [
            {
                "id": "ok1",
                "source": "/// @post ret >= 0\npub fn f(a: u64) -> i64 { return a as i64; }",
                "expected_fn": "f",
                "cases": [{"args": [{"u64": 19}], "expected_ret": 19}],
            },
            {
                "id": "bad1",
                "source": "pub fn f(a: u64) -> i64 { while a > 0u64 {} return 0i64; }",
                "expected_fn": "f",
                "cases": [],
            },
        ]
        batch_res = eval_noble_batch(reqs, jobs=2)
        self.assertEqual(len(batch_res), 2)
        self.assertTrue(batch_res[0]["ok"])
        self.assertFalse(batch_res[1]["ok"])
        self.assertEqual(batch_res[1]["error_code"], "E_R2N_UNBOUNDED_LOOP_FORBIDDEN")

        with NobleEvalStreamClient() as client:
            r0 = client.eval_one(reqs[0])
            r1 = client.eval_one(reqs[1])
            self.assertTrue(r0["ok"])
            self.assertFalse(r1["ok"])


if __name__ == "__main__":
    unittest.main()
