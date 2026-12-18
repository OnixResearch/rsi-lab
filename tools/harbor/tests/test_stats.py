"""Paired Harbor comparisons: an interval that is honest at six tasks, pass^k, and plan sizes (issue #25)."""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor import stats


class ExactIntervalTests(unittest.TestCase):
    def test_endpoints_are_the_kth_subset_means_of_an_independent_enumeration(self) -> None:
        d = [-0.31, 0.05, 0.12, 0.2, 0.33, 0.41, 0.58, 0.9]
        means = sorted(
            sum(c) / len(c) for r in range(1, len(d) + 1) for c in itertools.combinations(d, r)
        )
        k = math.floor(0.05 * 2 ** (len(d) - 1))
        low, high, coverage = stats.exact_interval(d, 0.05)
        self.assertAlmostEqual(low, means[k - 1])
        self.assertAlmostEqual(high, means[-k])
        self.assertAlmostEqual(coverage, 1 - 2 * k / 2 ** len(d))

    def test_coverage_holds_on_symmetric_differences(self) -> None:
        rng = random.Random(25)
        theta, hits, reps = 0.2, 0, 2000
        for _ in range(reps):
            d = [theta + rng.uniform(-0.5, 0.5) for _ in range(8)]
            low, high, _ = stats.exact_interval(d, 0.05)
            hits += low <= theta <= high
        # nominal 1 - 12/256 = 0.953; 2000 reps give a standard error near 0.005
        self.assertGreater(hits / reps, 0.93)
        self.assertLess(hits / reps, 0.975)

    def test_six_tasks_give_min_to_max_and_five_cannot_exclude_anything(self) -> None:
        self.assertEqual(stats.exact_interval([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])[:2], (0.1, 0.6))
        self.assertEqual(stats.exact_interval([0.1, 0.2, 0.3, 0.4, 0.5])[:2], (-1.0, 1.0))
        self.assertEqual((stats.min_tasks(0.05), stats.min_tasks(0.01)), (6, 8))

    def test_alpha_must_lie_strictly_between_zero_and_one(self) -> None:
        for alpha in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                stats.min_tasks(alpha)


class PairedDifferenceTests(unittest.TestCase):
    @staticmethod
    def _tables(d: list[float]) -> tuple[dict, dict]:
        return {f"t{i:02d}": [0.0] for i in range(len(d))}, {f"t{i:02d}": [x] for i, x in enumerate(d)}

    def test_twenty_tasks_are_exact_and_twenty_one_use_the_clustered_normal_interval(self) -> None:
        self.assertEqual(stats.paired_difference(*self._tables([0.1] * 20))["method"], "exact sign-flip (subset means)")
        d = [0.1 * (i % 7) - 0.2 for i in range(21)]
        got = stats.paired_difference(*self._tables(d))
        mean, se = sum(d) / 21, statistics.stdev(d) / math.sqrt(21)
        self.assertEqual(got["method"], "normal, clustered SE")
        self.assertAlmostEqual(got["se_clustered"], se)
        self.assertAlmostEqual(got["interval"][0], mean - 1.959964 * se, places=5)
        self.assertAlmostEqual(got["interval"][1], mean + 1.959964 * se, places=5)
        self.assertEqual(got["coverage"], 0.95)

    def test_the_normal_interval_is_clipped_to_the_reward_range(self) -> None:
        got = stats.paired_difference(*self._tables([1.0] * 18 + [-1.0] * 3))
        self.assertEqual(got["interval"][1], 1.0)
        self.assertLess(got["interval"][0], 1.0)

    def test_a_task_without_trials_in_one_arm_is_not_paired(self) -> None:
        got = stats.paired_difference({"t1": [], "t2": [1.0]}, {"t1": [1.0], "t2": [0.0]})
        self.assertEqual((got["tasks"], got["per_task"], got["pairs"]), (["t2"], {"t2": -1.0}, 1))


class PassHatKTests(unittest.TestCase):
    TABLE = {"t1": [1, 1, 0], "t2": [1, 1, 1]}

    def test_pass_hat_k_is_the_chance_that_k_trials_all_succeed(self) -> None:
        got = [stats.pass_hat_k(self.TABLE, k)["value"] for k in (1, 2, 3)]
        for value, want in zip(got, [(2 / 3 + 1) / 2, (1 / 3 + 1) / 2, (0 + 1) / 2]):
            self.assertAlmostEqual(value, want)

    def test_tasks_with_fewer_than_k_trials_are_skipped_and_counted(self) -> None:
        got = stats.pass_hat_k({"t1": [1, 1], "t2": [1, 1, 1]}, 3)
        self.assertEqual((got["value"], got["tasks"], got["skipped_tasks"]), (1.0, 1, 1))

    def test_k_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            stats.pass_hat_k(self.TABLE, 0)


class PlanTests(unittest.TestCase):
    def test_pairs_needed_matches_the_hand_computation(self) -> None:
        # (1.959964 + 0.841621)^2 = 7.84888; variance 0.1875 + 0.1875 = 0.375; 7.84888 * 0.375 / 0.25 = 11.8
        self.assertEqual(stats.trials_needed(0.25, 0.5)["pairs"], 12)
        # rho 0.5 removes 2 * 0.5 * 0.1875 of the variance: 7.84888 * 0.1875 / 0.25 = 5.9
        self.assertEqual(stats.trials_needed(0.25, 0.5, rho=0.5)["pairs"], 6)

    def test_smaller_differences_need_more_trials(self) -> None:
        sizes = [stats.trials_needed(0.5, d)["pairs"] for d in (0.4, 0.2, 0.1)]
        self.assertLess(sizes[0], sizes[1])
        self.assertLess(sizes[1], sizes[2])

    def test_a_plan_needs_rates_in_range_a_nonzero_difference_and_a_correlation_below_one(self) -> None:
        for baseline, delta, rho in ((1.2, -0.1, 0.0), (0.9, 0.2, 0.0), (0.5, 0.0, 0.0), (0.5, 0.2, 1.0),
                                     (0.5, 0.2, -1.5)):
            with self.assertRaises(ValueError, msg=(baseline, delta, rho)):
                stats.trials_needed(baseline, delta, rho=rho)
        self.assertEqual(stats.trials_needed(0.75, -0.5)["pairs"], stats.trials_needed(0.25, 0.5)["pairs"])


class VerdictTests(unittest.TestCase):
    def _diff(self, d: list[float], trials: int = 30) -> dict:
        a = {f"t{i}": [0.0] * trials for i in range(len(d))}
        b = {f"t{i}": [x] * trials for i, x in enumerate(d)}
        return stats.paired_difference(a, b)

    def test_an_unplanned_or_underpowered_comparison_is_unresolved_whatever_its_sign(self) -> None:
        diff = self._diff([0.3] * 8, trials=2)
        self.assertEqual(stats.verdict(diff, None)["label"], "unresolved")
        self.assertEqual(stats.verdict(diff, 17)["label"], "unresolved")
        self.assertEqual(stats.verdict(diff, 16)["label"], "gain")

    def test_too_few_tasks_is_unresolved_even_with_enough_trials(self) -> None:
        self.assertEqual(stats.verdict(self._diff([0.3] * 5), 10)["label"], "unresolved")

    def test_the_interval_decides_gain_loss_and_null(self) -> None:
        self.assertEqual(stats.verdict(self._diff([0.1, 0.2, 0.2, 0.3, 0.1, 0.4]), 10)["label"], "gain")
        self.assertEqual(stats.verdict(self._diff([-0.1, -0.2, -0.2, -0.3, -0.1, -0.4]), 10)["label"], "loss")
        self.assertEqual(stats.verdict(self._diff([-0.1, 0.2, 0.2, 0.3, 0.1, 0.4]), 10)["label"], "null")
        # an interval that reaches zero contains it: [0, 0.3] is not a gain
        self.assertEqual(stats.verdict(self._diff([0.0, 0.1, 0.2, 0.3, 0.2, 0.1]), 10)["label"], "null")
        # nor is [-0.3, 0] a loss
        self.assertEqual(stats.verdict(self._diff([0.0, -0.1, -0.2, -0.3, -0.2, -0.1]), 10)["label"], "null")


class ResultsRescoreTests(unittest.TestCase):
    """The two comparisons issue #25 names, re-scored from the tables in docs/RESULTS.md."""

    def test_swarm_vs_solo_is_unresolved_on_both_benchmarks(self) -> None:
        # "Benchmark trials: the whole swarm performing the task" (2026-10-28), per-task detail table.
        tb_solo = {"fix-code-vulnerability": [0], "chess-best-move": [0], "configure-git-webserver": [1],
                   "log-summary-date-ranges": [1], "regex-log": [1], "sqlite-with-gcov": [1]}
        tb_swarm = {"fix-code-vulnerability": [1, 0], "chess-best-move": [0, 0], "configure-git-webserver": [1, 1],
                    "log-summary-date-ranges": [1, 1], "regex-log": [1, 1], "sqlite-with-gcov": [1, 1]}
        swe_solo = {"sympy-11618": [1], "sympy-16792": [1], "xarray-7393": [1], "sympy-23413": [1],
                    "django-16100": [0], "sympy-18211": [0]}
        swe_swarm = {"sympy-11618": [1, 1], "sympy-16792": [1, 1], "xarray-7393": [1, 1], "sympy-23413": [1, 0],
                     "django-16100": [0, 0], "sympy-18211": [0, 0]}
        plan = stats.trials_needed(4 / 6, 1 / 6)["pairs"]  # one task in six, from the solo arm's 4/6
        tb = stats.compare(tb_solo, tb_swarm, plan)
        swe = stats.compare(swe_solo, swe_swarm, plan)
        self.assertAlmostEqual(tb["difference_b_minus_a"]["mean"], 1 / 12)
        self.assertAlmostEqual(swe["difference_b_minus_a"]["mean"], -1 / 12)
        self.assertEqual(tb["difference_b_minus_a"]["interval"], [0.0, 0.5])
        self.assertEqual((tb["verdict"]["label"], swe["verdict"]["label"]), ("unresolved", "unresolved"))
        self.assertEqual(tb["difference_b_minus_a"]["pairs"], 6)

    def test_seeded_agents_cannot_be_resolved_and_pass_hat_3_separates_the_arms(self) -> None:
        # "Seeded agents: a saved agent's memory, and what it is worth" (2026-10-28), real-head replication.
        cold = {"regex-log": [1, 1, 1]}
        seeded_same = {"regex-log": [1, 1, 1]}
        seeded_other = {"log-summary-date-ranges": [0, 1, 1]}
        same = stats.compare(cold, seeded_same, planned_pairs=3, ks=(1, 3))
        self.assertEqual(same["difference_b_minus_a"]["interval"], [-1.0, 1.0])
        self.assertEqual(same["verdict"]["label"], "unresolved")
        other = stats.compare(cold, seeded_other, planned_pairs=3, ks=(1, 3))
        self.assertEqual(other["difference_b_minus_a"]["n_tasks"], 0, "different tasks never pair")
        self.assertEqual(other["verdict"]["label"], "unresolved")
        self.assertEqual([x["value"] for x in other["pass_hat_k"]["b"]], [2 / 3, 0.0])
        self.assertEqual([x["value"] for x in other["pass_hat_k"]["a"]], [1.0, 1.0])


class JobTableTests(unittest.TestCase):
    def test_rewards_are_read_per_trial_and_grouped_by_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for trial, reward in (("regex-log__a1", "1.0"), ("regex-log__b2", "0"), ("chess__c3", "1")):
                v = Path(tmp, "job1", trial, "verifier")
                v.mkdir(parents=True)
                (v / "reward.txt").write_text(reward + "\n")
            table = stats.table_from_jobs([Path(tmp, "job1")])
        self.assertEqual({k: sorted(v) for k, v in table.items()}, {"regex-log": [0.0, 1.0], "chess": [1.0]})

    def test_a_trial_passes_at_reward_one_half_or_more(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for trial, reward in (("t__a", "0.5"), ("t__b", "0.49"), ("t__c", "")):
                v = Path(tmp, "job1", trial, "verifier")
                v.mkdir(parents=True)
                (v / "reward.txt").write_text(reward)
            self.assertEqual(sorted(stats.table_from_jobs([Path(tmp, "job1")])["t"]), [0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
