"""Unit tests for issue #103: teacher usage/TTFT/wall_ms, trial end_reason, and per-pass report."""
from __future__ import annotations

import unittest

from rwkv_clm_harbor.receipts import TRIAL_END_REASONS, derive_end_reason
from rwkv_clm_harbor.stats import per_pass_report


class TestIssue103Receipts(unittest.TestCase):
    def test_derive_end_reason_covers_fixed_set(self) -> None:
        self.assertEqual(
            derive_end_reason({"teacher": {"done_tasks": ["t0"], "steps": {"t0": 3}, "max_steps": 30}}),
            "self_ended",
        )
        self.assertEqual(
            derive_end_reason({"teacher": {"done_tasks": [], "steps": {"t0": 30}, "max_steps": 30}}),
            "step_cap",
        )
        self.assertEqual(
            derive_end_reason({"runtime_timed_out": True, "teacher": {"done_tasks": ["t0"]}}),
            "timeout",
        )
        self.assertEqual(
            derive_end_reason({"command_timed_out": True}),
            "timeout",
        )
        self.assertEqual(
            derive_end_reason({"teacher_failure_kinds": ["usage_limit"]}),
            "usage_limit_or_refusal",
        )
        self.assertEqual(
            derive_end_reason({"teacher": {"calls_detail": [{"ok": False, "error": "subscription refused"}]}}),
            "usage_limit_or_refusal",
        )
        # Legacy receipt without new fields falls back cleanly to "error"
        self.assertEqual(derive_end_reason({}), "error")
        for r in TRIAL_END_REASONS:
            self.assertIn(r, ("self_ended", "step_cap", "timeout", "usage_limit_or_refusal", "error"))

    def test_per_pass_report_known_and_unknown_usage(self) -> None:
        trials_complete = [
            {
                "reward": 1.0,
                "runtime_elapsed_ms": 1000,
                "teacher": {
                    "done_tasks": ["t0"],
                    "calls": 2,
                    "calls_detail": [
                        {"ok": True, "usage": {"input": 100, "output": 50}, "ttft_ms": 40, "wall_ms": 500},
                        {"ok": True, "usage": {"input": 120, "output": 30}, "ttft_ms": 35, "wall_ms": 500},
                    ],
                },
            },
            {
                "reward": 0.0,
                "runtime_elapsed_ms": 2000,
                "teacher": {
                    "done_tasks": ["t0"],
                    "calls": 3,
                    "calls_detail": [
                        {"ok": True, "usage": {"input": 200, "output": 50}, "ttft_ms": 50, "wall_ms": 600},
                        {"ok": True, "usage": {"input": 200, "output": 50}, "ttft_ms": 50, "wall_ms": 700},
                        {"ok": True, "usage": {"input": 200, "output": 50}, "ttft_ms": 50, "wall_ms": 700},
                    ],
                },
            },
        ]
        rep = per_pass_report(trials_complete)
        self.assertEqual(rep["passes"], 1)
        self.assertEqual(rep["calls_per_pass"], 5.0)
        self.assertEqual(rep["wall_ms_per_pass"], 3000.0)
        self.assertTrue(rep["tokens_complete"])
        self.assertEqual(rep["tokens_per_pass"], 1050.0)
        self.assertAlmostEqual(rep["failed_calls_share"], 0.6)
        self.assertEqual(rep["end_reason_x_outcome"]["self_ended"], {"pass": 1, "fail": 1})
        self.assertEqual(rep["self_ended_but_failed_rate"], 1.0)

        # Unknown usage (None) marks tokens_complete = False, never 0
        trials_unknown = [
            {
                "reward": 1.0,
                "runtime_elapsed_ms": 500,
                "teacher": {
                    "done_tasks": ["t0"],
                    "calls": 1,
                    "calls_detail": [{"ok": True, "usage": None, "ttft_ms": None, "wall_ms": 500}],
                },
            }
        ]
        rep_u = per_pass_report(trials_unknown)
        self.assertFalse(rep_u["tokens_complete"])
        self.assertIsNone(rep_u["tokens_per_pass"])


if __name__ == "__main__":
    unittest.main()
