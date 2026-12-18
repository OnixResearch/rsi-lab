"""Unit tests for `multi_spark_eval.py` (3-Spark parallel `B = 1` sharding, arm fan-out, and fail-closed cross-host parity)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import multi_spark_eval as mse  # noqa: E402


@dataclass(frozen=True)
class _FakeResp:
    token_ids: tuple[int, ...]
    finish_reason: str = "stop"


class TestMultiSparkEvalCore(unittest.TestCase):
    def test_shard_indices_balances_interleaved(self) -> None:
        shards = mse.shard_indices(10, 3)
        self.assertEqual(shards, [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]])
        self.assertEqual(sorted(i for s in shards for i in s), list(range(10)))

    def test_merge_sharded_eval_results_preserves_exact_order(self) -> None:
        shards = mse.shard_indices(6, 2)
        s0 = {
            "ok": [True, False, True],
            "routed_clusters": [0, 2, 0],
            "trunc_flags": [False, True, False],
            "think_counts": [0, 0, 1],
            "parity_probe_unrouted_n": 2,
            "cached_reused_n": 1,
        }
        s1 = {
            "ok": [False, True, False],
            "routed_clusters": [1, None, 3],
            "trunc_flags": [False, False, False],
            "think_counts": [0, 0, 0],
            "parity_probe_unrouted_n": 2,
            "cached_reused_n": 0,
        }
        merged = mse.merge_sharded_eval_results(6, [(shards[0], s0), (shards[1], s1)])
        self.assertEqual(merged["ok"], [True, False, False, True, True, False])
        self.assertEqual(merged["routed_clusters"], [0, 1, 2, None, 0, 3])
        self.assertEqual(merged["passed"], 3)
        self.assertEqual(merged["routed_count"], 5)
        self.assertEqual(merged["raw_think_hits"], 1)
        self.assertEqual(merged["trunc_flags"], [False, False, True, False, False, False])
        self.assertEqual(merged["parity_probe_unrouted_n"], 4)
        self.assertEqual(merged["cached_reused_n"], 1)

    def test_verify_token_id_parity_passes_exact_and_fails_closed_on_drift(self) -> None:
        ok = mse.verify_token_id_parity(
            ref_endpoint="http://s1:8101/v1",
            peer_endpoint="http://s2:8101/v1",
            ref_token_ids=[(10, 20, 30), (40, 50)],
            peer_token_ids=[(10, 20, 30), (40, 50)],
            ref_finish_reasons=["stop", "stop"],
            peer_finish_reasons=["stop", "stop"],
        )
        self.assertTrue(ok["exact_token_id_match"])
        self.assertEqual(ok["probes_verified"], 2)

        with self.assertRaises(mse.MultiSparkError) as ctx:
            mse.verify_token_id_parity(
                ref_endpoint="http://s1:8101/v1",
                peer_endpoint="http://s2:8101/v1",
                ref_token_ids=[(10, 20, 30)],
                peer_token_ids=[(10, 20, 31)],
            )
        self.assertEqual(ctx.exception.code, "E_CROSS_HOST_PARITY_DRIFT")

    def test_verify_fleet_b1_parity_and_parallel_arm_batches(self) -> None:
        eps = ["http://s1:8101/v1", "http://s2:8101/v1"]
        rcpts = mse.verify_fleet_b1_parity(
            eps,
            base_model_id="qwen4-35b-a3b-fp8",
            probe_prompts=["p0", "p1"],
            generate_fn=lambda ep, mid, p, sd: _FakeResp(token_ids=(sd, len(p))),
        )
        self.assertEqual(len(rcpts), 1)
        self.assertTrue(rcpts[0]["exact_token_id_match"])

        arms = ["G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled"]
        ordered, _wall, cum = mse.run_parallel_arm_batches(
            arms,
            eps,
            lambda ep, arm: (f"{ep}:{arm}", 10.0),
        )
        self.assertEqual([a for a, _ in ordered], arms)
        self.assertEqual(cum, 50.0)
        # Confirm both endpoints were used
        used_eps = {v.split(":", 2)[0] + ":" + v.split(":", 2)[1] for _, v in ordered}
        self.assertEqual(len(used_eps), 2)


if __name__ == "__main__":
    unittest.main()
