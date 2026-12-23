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

    def test_stage0_isolation_deepcopy_recursion_and_timeout_guards(self) -> None:
        train_t, _ = p3.build_meta_rsi_tasks()
        rank_task = [t for t in train_t if t.task_id == "meta_train_rank_count"][0]
        snap_before = list(rank_task.bench_args[0])

        # 1. In-place .sort() candidate must NOT mutate rank_task.bench_args
        mutating_cand = (
            "```python\nimport bisect\n"
            "def count_pairs_below_gap(scores, targets):\n"
            "    scores.sort()\n"
            "    return [bisect.bisect_right(scores, t) for t in targets]\n```"
        )
        ok_m, sp_m, msg_m = p3.verify_and_bench_opt(rank_task, mutating_cand, bench_iters=2)
        self.assertTrue(ok_m, msg_m)
        self.assertGreater(sp_m, 2.0)
        self.assertEqual(rank_task.bench_args[0], snap_before)

        # 2. Candidate raising on large bench_args (passing tiny test_cases) must return bench_err cleanly
        rec_cand = (
            "```python\nimport bisect\n"
            "def count_pairs_below_gap(scores, targets):\n"
            "    if len(scores) > 100:\n"
            "        raise RecursionError('synthetic stack overflow')\n"
            "    ss = sorted(scores)\n"
            "    return [bisect.bisect_right(ss, t) for t in targets]\n```"
        )
        ok_r, sp_r, msg_r = p3.verify_and_bench_opt(rank_task, rec_cand, bench_iters=1)
        self.assertFalse(ok_r)
        self.assertEqual(sp_r, 0.0)
        self.assertTrue(msg_r.startswith("bench_err:RecursionError"), msg_r)

        # 3. Infinite-loop candidate must trip SIGALRM timeout cleanly in ~1s
        loop_cand = "```python\ndef count_pairs_below_gap(scores, targets):\n    while True:\n        pass\n```"
        ok_t, _, msg_t = p3.verify_and_bench_opt(rank_task, loop_cand, bench_iters=1, case_timeout_secs=1)
        self.assertFalse(ok_t)
        self.assertIn("TimeoutError", msg_t)

        # 4. Mutating ref_code in Pillar 2 must store unmutated input args in cases
        mut_prop = {
            "fn_name": "mut_sort_sum",
            "spec": "Sort the list in place and return weighted sum of index times value across all elements.",
            "ref_code": "def mut_sort_sum(xs):\n    xs.sort()\n    return sum((i + 1) * v for i, v in enumerate(xs))\n",
            "test_inputs": [[[3, 1, 2]], [[9, 2, 5]], [[7, 1]], [[4, 3, 2, 1]], [[10, 5, 8]], [[6, 0, 2]]],
        }
        task_m, st_m = p2.validate_proposed_task(mut_prop, "sp_mut", "interval_dp")
        self.assertIsNotNone(task_m, st_m)
        assert task_m is not None
        self.assertEqual(task_m.cases[0][0][0], [3, 1, 2])

        # 5. Single-arg flat list test_inputs (`[[1, 2, 3], [4, 5], ...]`) must normalize consistently via inspect.signature
        flat_1arg = {
            "fn_name": "flat_xor_sum",
            "spec": "Compute the XOR-weighted sum of bytes in xs modulo 65536 across all indices.",
            "ref_code": "def flat_xor_sum(xs):\n    return sum(((x ^ (i * 3 + 11)) & 0xFF) for i, x in enumerate(xs)) & 0xFFFF\n",
            "test_inputs": [[1, 2, 3], [10, 20, 30, 40], [255, 0, 128], [7, 7, 7], [42], [100, 200]],
        }
        task_f, st_f = p2.validate_proposed_task(flat_1arg, "sp_flat", "wire_tlv_parse")
        self.assertIsNotNone(task_f, st_f)
        assert task_f is not None
        self.assertEqual(task_f.cases[0][0], ([1, 2, 3],))
        self.assertEqual(task_f.cases[4][0], ([42],))

    def test_dev_only_external_guard_blocks_lockbox(self) -> None:
        with self.assertRaises(cps.ColabPoolStageError):
            cps.validate_dev_only_external_job(
                entrypoint="colab_g3_continual_rsi.py",
                code_dir=_BUNDLE,
                extra_args=["--blind_lockbox"],
            )


if __name__ == "__main__":
    unittest.main()
