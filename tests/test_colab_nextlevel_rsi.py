"""Unit tests for Sprint 77 Colab Next-Level RSI Suite (G3 Continual + Self-Play + Meta-RSI)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT = Path(__file__).resolve().parent.parent
_BUNDLE = _ROOT / "tools" / "nemotron-rsi" / "colab_nextlevel_bundle"
_RSI = _ROOT / "tools" / "nemotron-rsi"
for p in (_BUNDLE, _RSI):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import colab_g3_continual_rsi as p1  # noqa: E402
import colab_meta_rsi_optimizer as p3  # noqa: E402
import colab_pool_stage as cps  # noqa: E402
import colab_rsi_core as core  # noqa: E402
import colab_selfplay_curriculum as p2  # noqa: E402


class TestColabNextLevelRsi(unittest.TestCase):
    def test_dynamic_router_auto_expansion_and_vram_sizing(self) -> None:
        res = core.self_test_core()
        self.assertEqual(res["core_self_test"], "PASS")
        self.assertEqual(res["router_slots"], 3)

    def test_pillar1_g3_tasks_and_stub_kill(self) -> None:
        self.assertEqual(p1.run_self_test(), 0)

    def test_pillar2_selfplay_validation_rejects_trivial_and_unsafe(self) -> None:
        self.assertEqual(p2.run_self_test(), 0)
        # Constant-output proposal must be rejected
        bad_const = {
            "fn_name": "const_fn",
            "spec": "Return zero for any input list of numbers in a completely trivial manner.",
            "ref_code": "def const_fn(xs):\n    total = len(xs) * 2\n    return total - total\n",
            "test_inputs": [[[1]], [[2]], [[3]], [[4]], [[5]], [[6]]],
        }
        t, reason = p2.validate_proposed_task(bad_const, "bad_0", "bitpack_crypto")
        self.assertIsNone(t)
        self.assertEqual(reason, "trivial_constant_output")

        # Forbidden import must be rejected
        bad_imp = {
            "fn_name": "evil_fn",
            "spec": "A long enough specification string that tries to import os to escape sandbox.",
            "ref_code": "import os\ndef evil_fn(x):\n    return len(os.listdir('.')) + x\n",
            "test_inputs": [[1], [2], [3], [4], [5], [6]],
        }
        t2, reason2 = p2.validate_proposed_task(bad_imp, "bad_1", "bitpack_crypto")
        self.assertIsNone(t2)
        self.assertTrue(reason2.startswith("ast_reject:"))

    def test_pillar3_meta_rsi_speedup_and_parity_gates(self) -> None:
        self.assertEqual(p3.run_self_test(), 0)

    def test_dev_only_external_guard_blocks_lockbox(self) -> None:
        with self.assertRaises(cps.ColabPoolStageError):
            cps.validate_dev_only_external_job(
                entrypoint="colab_g3_continual_rsi.py",
                code_dir=_BUNDLE,
                extra_args=["--blind_lockbox"],
            )


if __name__ == "__main__":
    unittest.main()
