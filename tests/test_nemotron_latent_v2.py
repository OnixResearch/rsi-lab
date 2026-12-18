#!/usr/bin/env python3
"""Pure-CPU unit tests for Wave 3 (`Nemotron-Latent-v2`: Per-head norm matching, DEV gate, manifest contract)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_REPO = Path(__file__).resolve().parents[1]
_TOOL_DIR = _REPO / "tools" / "nemotron-rsi"
for _p in (str(_TOOL_DIR), str(_TOOL_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_codec as lc  # noqa: E402
import latent_v2_stage as lv2s  # noqa: E402


class TestNemotronLatentV2(unittest.TestCase):
    def test_per_head_l2_norm_matching_exact(self) -> None:
        ref = [[3.0, 4.0], [0.0, 10.0], [1.0, 1.0, 1.0, 1.0]]
        inj = [[0.3, -0.4], [2.0, 2.0], [5.0, -5.0, 5.0, -5.0]]
        matched = lc.match_per_head_l2_norm_py(inj, ref)
        for m, r in zip(matched, ref):
            nm = math.sqrt(sum(x * x for x in m))
            nr = math.sqrt(sum(x * x for x in r))
            self.assertLess(abs(nm - nr) / max(nr, 1e-12), 1e-9)

    def test_dev_gate_blocks_when_any_control_within_3(self) -> None:
        base_diag = {
            "active_transfer": {"passed": 26},
            "blend_with_zeros": {"passed": 23},  # margin = +3 < +4 -> MUST STOP_DEV!
            "counterfactual_swap": {"passed": 20},
            "p_theta_zero": {"passed": 21},
            "scout_prefill_only": {"passed": 20},
            "aa_noise_floor": {"discordant_pairs": 0},
        }
        g = lv2s.evaluate_dev_gate_v2(base_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(g["dev_decision"], "STOP_DEV")
        self.assertEqual(g["max_control_arm"], "blend_with_zeros")
        self.assertEqual(g["active_minus_max_control"], 3)

    def test_dev_gate_blocks_on_oof_regression_or_ssm_fail(self) -> None:
        good_diag = {
            "active_transfer": {"passed": 28},
            "blend_with_zeros": {"passed": 23},
            "counterfactual_swap": {"passed": 21},
            "p_theta_zero": {"passed": 21},
            "scout_prefill_only": {"passed": 22},
            "aa_noise_floor": {"discordant_pairs": 0},
        }
        g_oof = lv2s.evaluate_dev_gate_v2(good_diag, oof_res={"gross_losses": 1}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(g_oof["dev_decision"], "STOP_DEV")
        g_ssm = lv2s.evaluate_dev_gate_v2(good_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=False)
        self.assertEqual(g_ssm["dev_decision"], "STOP_DEV")
        g_pass = lv2s.evaluate_dev_gate_v2(good_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(g_pass["dev_decision"], "CONTINUE")
        self.assertEqual(g_pass["active_minus_max_control"], 5)


if __name__ == "__main__":
    unittest.main()
