"""Unit & Red-Team Tests for `Nemotron-RoutedSkill-RSI-v4` (Path A Difficulty-Ladder `K = 4` Multi-Gen RSI)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "nemotron-rsi"))

import routed_skill_router as rsr  # noqa: E402
import routed_skill_stage as rss1  # noqa: E402
import routed_skill_v2_stage as v2  # noqa: E402
import routed_skill_v4_stage as v4  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402


class TestRoutedSkillV4Tasks(unittest.TestCase):
    def test_sliding_weighted_matches_bruteforce(self) -> None:
        rng = random.Random(777)
        for i in range(12):
            task = t4._gen_t2_sliding_weighted(rng, f"sw_{i}", "dev", 2)
            ns: dict = {}
            exec(task.reference_code, ns, ns)
            ref_fn = ns[task.fn_name]
            # Parse constants directly from spec/code to brute-force small arrays
            import re
            m_min = int(re.search(r"(\d+) <= len\(S\) <= (\d+)", task.problem_statement).group(1))
            m_max = int(re.search(r"(\d+) <= len\(S\) <= (\d+)", task.problem_statement).group(2))
            m_eb, m_mod, m_tgt = (
                int(x) for x in re.search(r"sum\(x \+ (-?\d+) for x in S\) % (\d+) == (\d+)", task.problem_statement).groups()
            )
            m_par = int(re.search(r"count % 2 == (\d+)", task.problem_statement).group(1))
            m_lw = int(re.search(r"len\(S\) \* (\d+) \+ sum\(S\)", task.problem_statement).group(1))

            for (nums,), expected in task.test_cases[:5]:
                best = None
                n = len(nums)
                for l in range(n):
                    for r in range(l + m_min, min(n, l + m_max) + 1):
                        sub = nums[l:r]
                        if sum(x + m_eb for x in sub) % m_mod == m_tgt and (sum(x & 1 for x in sub) % 2) == m_par:
                            val = len(sub) * m_lw + sum(sub)
                            if best is None or val > best:
                                best = val
                bf = -1 if best is None else best
                self.assertEqual(expected, bf)
                self.assertEqual(ref_fn(nums), bf)

    def test_dp_decay_matches_bruteforce(self) -> None:
        rng = random.Random(888)
        import re
        for i in range(8):
            task = t4._gen_t2_dp_decay(rng, f"dp_{i}", "dev", 2)
            ns: dict = {}
            exec(task.reference_code, ns, ns)
            ref_fn = ns[task.fn_name]
            max_run = int(re.search(r"more than `(\d+)` consecutive", task.problem_statement).group(1))
            pb, eb, ob, rb = (
                int(x)
                for x in re.search(
                    r"nums\[i\] \+ (-?\d+) \+ \((-?\d+) if i % 2 == 0 else (-?\d+)\) \+ \(r - 1\) \* (\d+)",
                    task.problem_statement,
                ).groups()
            )
            sp = int(re.search(r"penalty of `-(\d+)`", task.problem_statement).group(1))
            end_b = int(re.search(r"terminal bonus `r \* (\d+)`", task.problem_statement).group(1))

            nums = [rng.randint(-10, 15) for _ in range(10)]
            best = -10**18
            for mask in range(1 << len(nums)):
                run = 0
                score = 0
                valid = True
                for idx, x in enumerate(nums):
                    if (mask >> idx) & 1:
                        run += 1
                        if run > max_run:
                            valid = False
                            break
                        pos_b = eb if idx % 2 == 0 else ob
                        score += x + pb + pos_b + (run - 1) * rb
                    else:
                        run = 0
                        score -= sp
                if valid:
                    score += run * end_b
                    if score > best:
                        best = score
            self.assertEqual(ref_fn(nums), best)

    def test_corpus_disjoint_positive_control_and_k4_router_alignment(self) -> None:
        corpus = t4.build_routed_skill_v4_corpus(base_seed=2026121200)
        self.assertEqual(len(corpus.dev_search_g1_64), 64)
        self.assertEqual(len(corpus.dev_search_g2_40), 40)
        self.assertEqual(len(corpus.dev_cluster_gate_g1_16), 16)
        self.assertEqual(len(corpus.dev_cluster_gate_g2_16), 16)
        self.assertEqual(len(corpus.dev_guard_32), 32)
        self.assertEqual(len(corpus.eval_tier2_48), 48)
        self.assertEqual(len(corpus.eval_tier1_16), 16)
        self.assertEqual(len(corpus.eval_ood_16), 16)

        all_tasks = (
            corpus.dev_ood_proxy_24
            + corpus.dev_search_g1_64
            + corpus.dev_search_g2_40
            + corpus.dev_cluster_gate_g1_16
            + corpus.dev_cluster_gate_g2_16
            + corpus.dev_guard_32
            + corpus.eval_confirm_80
            + corpus.ret_coding_48
        )
        fps = [t.semantic_fingerprint for t in all_tasks]
        self.assertEqual(len(fps), len(set(fps)), "Duplicate semantic fingerprints across splits!")

        # Positive control 100% on all Tier-2 DEV tasks
        verdicts = sst.verify_python_batch_fast(
            [(f"```python\n{t.reference_code}\n```", t.fn_name, t.test_cases) for t in corpus.dev_search_g2_40],
            max_workers=4,
        )
        self.assertTrue(all(v.ok for v in verdicts))

        # Rule-kill <= 25%
        rk = sst.run_rule_kill_control(corpus.dev_search_g2_40[:16])
        self.assertLessEqual(rk["pass_rate"], 0.25)

        # Router_1 & warm-started Router_2 alignment
        g1_p = [t.format_prompt() for t in corpus.dev_search_g1_64]
        g2_p = [t.format_prompt() for t in corpus.dev_search_g2_40]
        r1 = rsr.UnsupervisedSkillRouter.fit(dev_prompts=g1_p, ood_cal_prompts=corpus.dev_ood_cal_prompts, k=4)
        r2 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=g1_p + g2_p,
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
            warm_start_from=r1,
            min_alignment_cos=0.85,
        )
        self.assertGreaterEqual(r2.alignment_mean_cos, 0.85)
        r1_g2 = rsr.compute_cluster_purity(r1, g2_p, [t.family for t in corpus.dev_search_g2_40])
        self.assertGreaterEqual(r1_g2["routed_rate"], 0.95)
        self.assertGreaterEqual(r1_g2["purity"], 0.95)

        agree_t2 = sum(
            1 for p in g2_p
            if r1.route(p, ignore_admitted_filter=True).cluster_id == r2.route(p, ignore_admitted_filter=True).cluster_id
        ) / len(g2_p)
        self.assertGreaterEqual(agree_t2, 0.95)

        # 0% chat misroute on OOF_CHAT_64
        chat_routed = sum(1 for t in corpus.oof_chat_64 if r2.route(t.prompt).cluster_id is not None)
        self.assertEqual(chat_routed, 0)

        # Cross-cluster deranged placebo CPU exec_pass_rate == 0.0
        rows_g2 = [{"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"```python\n{t.reference_code}\n```"} for t in corpus.dev_search_g2_40]
        pos_by_c = rss1._partition_rows_by_router(r2, rows_g2)
        t2_lookup = {t.task_id: t for t in corpus.dev_search_g2_40}
        _, _, pl_diag = v2.build_cross_cluster_deranged_placebo_rows(
            pos_by_c=pos_by_c,
            rep_by_c={c: [] for c in range(4)},
            target_cids=(0, 1, 2, 3),
            task_lookup=t2_lookup,
        )
        self.assertEqual(pl_diag["deranged_frac"], 1.0)
        self.assertEqual(pl_diag["exec_pass_rate"], 0.0)

    def test_confirm_gate_berger_iut_and_strictly_upgraded_guard(self) -> None:
        g2_ok = [True] * 40 + [False] * 8
        other_ok = [True] * 24 + [False] * 24
        dec, det = v4.evaluate_v4_confirm_gate(
            arm_tier2_ok={
                "G0_raw": other_ok,
                "G1": other_ok,
                "G2": g2_ok,
                "frozen_G0": other_ok,
                "placebo_wrong_route": other_ok,
                "placebo_shuffled": other_ok,
            },
            arm_tier1_ok={
                "G0_raw": [True] * 6 + [False] * 10,
                "G1": [True] * 14 + [False] * 2,
                "G2": [True] * 14 + [False] * 2,
                "placebo_wrong_route": [True] * 4 + [False] * 12,
            },
            arm_ood_ok={"G0_raw": [True] * 6 + [False] * 10, "G2": [True] * 8 + [False] * 8},
            g0_chat_ok=[True] * 45 + [False] * 19,
            g2_chat_ok=[True] * 45 + [False] * 19,
            g0_ret_ok=[True] * 46 + [False] * 2,
            g2_ret_ok=[True] * 46 + [False] * 2,
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            in_family_routed_rate=1.0,
            g2_admitted_clusters=[0, 1, 2, 3],
            g2_strictly_upgraded_clusters=[0, 1, 2],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec, "PROMOTE")
        self.assertTrue(det["all_5_contrasts_pass"])

        # Fail if < 2 strictly upgraded clusters
        dec2, _ = v4.evaluate_v4_confirm_gate(
            arm_tier2_ok={
                "G0_raw": other_ok,
                "G1": other_ok,
                "G2": g2_ok,
                "frozen_G0": other_ok,
                "placebo_wrong_route": other_ok,
                "placebo_shuffled": other_ok,
            },
            arm_tier1_ok={
                "G0_raw": [True] * 6 + [False] * 10,
                "G1": [True] * 14 + [False] * 2,
                "G2": [True] * 14 + [False] * 2,
                "placebo_wrong_route": [True] * 4 + [False] * 12,
            },
            arm_ood_ok={"G0_raw": [True] * 6 + [False] * 10, "G2": [True] * 8 + [False] * 8},
            g0_chat_ok=[True] * 45 + [False] * 19,
            g2_chat_ok=[True] * 45 + [False] * 19,
            g0_ret_ok=[True] * 46 + [False] * 2,
            g2_ret_ok=[True] * 46 + [False] * 2,
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            in_family_routed_rate=1.0,
            g2_admitted_clusters=[0, 1, 2, 3],
            g2_strictly_upgraded_clusters=[0],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec2, "HOLD")

    def test_v20_tier1_16_continual_retention_gate_edges(self) -> None:
        g2_ok = [True] * 36 + [False] * 8
        other_ok = [True] * 20 + [False] * 24
        base_kwargs = dict(
            arm_tier2_ok={
                "G0_raw": other_ok,
                "G1": other_ok,
                "G2": g2_ok,
                "frozen_G0": other_ok,
                "placebo_wrong_route": other_ok,
                "placebo_shuffled": other_ok,
            },
            arm_ood_ok={"G0_raw": [True] * 6 + [False] * 10, "G2": [True] * 6 + [False] * 10},
            g0_chat_ok=[True] * 45 + [False] * 19,
            g2_chat_ok=[True] * 45 + [False] * 19,
            g0_ret_ok=[True] * 46 + [False] * 2,
            g2_ret_ok=[True] * 46 + [False] * 2,
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            in_family_routed_rate=1.0,
            g2_admitted_clusters=[0, 1, 3],
            g2_strictly_upgraded_clusters=[0, 1, 3],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        # 1. v19-like zero-forgetting (+3 net vs G0, 4W:1L; 0 net vs G1, 1W:1L) -> PROMOTE
        g0_t1 = [True] * 5 + [False] * 11
        g1_t1 = [True] * 4 + [False] + [True] * 4 + [False] * 7  # 8/16
        g2_t1 = [True] * 4 + [False] + [True] * 3 + [False, True] + [False] * 6  # 8/16: 4W:1L vs G0, 1W:1L vs G1
        dec_ok, det_ok = v4.evaluate_v4_confirm_gate(
            arm_tier1_ok={"G0_raw": g0_t1, "G1": g1_t1, "G2": g2_t1},
            **base_kwargs,
        )
        self.assertEqual(dec_ok, "PROMOTE")
        self.assertTrue(det_ok["tier1_16_retention_check"]["pass"])
        self.assertEqual(det_ok["statistical_method"], "Berger_IUT_5_contrast_exact_mcnemar_alpha_0.05_EVAL_TIER2_44_B1")

        # 2. v17c-like Tier-1 forgetting (G2 9/16 < G0 10/16 & G1 13/16) -> HOLD
        dec_f, det_f = v4.evaluate_v4_confirm_gate(
            arm_tier1_ok={
                "G0_raw": [True] * 10 + [False] * 6,
                "G1": [True] * 13 + [False] * 3,
                "G2": [True] * 9 + [False] * 7,
            },
            **base_kwargs,
        )
        self.assertEqual(dec_f, "HOLD")
        self.assertFalse(det_f["tier1_16_retention_check"]["pass"])

        # 3. v18-like flat Tier-1 (G2 == G0 -> net 0 < 2) -> HOLD
        dec_flat, det_flat = v4.evaluate_v4_confirm_gate(
            arm_tier1_ok={
                "G0_raw": [True] * 8 + [False] * 8,
                "G1": [True] * 9 + [False] * 7,
                "G2": [True] * 8 + [False] * 8,
            },
            **base_kwargs,
        )
        self.assertEqual(dec_flat, "HOLD")
        self.assertFalse(det_flat["tier1_16_retention_check"]["pass"])

        # 4. High churn forgetting vs G1 (3W:3L -> losses=3 > 2 even with net0=+3) -> HOLD
        g1_ch = [True] * 8 + [False] * 8
        g2_ch = [False] * 3 + [True] * 5 + [True] * 3 + [False] * 5  # 3W:3L vs G1
        dec_ch, det_ch = v4.evaluate_v4_confirm_gate(
            arm_tier1_ok={"G0_raw": [True] * 5 + [False] * 11, "G1": g1_ch, "G2": g2_ch},
            **base_kwargs,
        )
        self.assertEqual(dec_ch, "HOLD")
        self.assertFalse(det_ch["tier1_16_retention_check"]["pass"])

        # 5. Legacy N=32 Tier-1 keeps p1 < 0.05 check when len(tier1) >= 24
        g0_32 = [True] * 12 + [False] * 20
        g2_32_weak = [True] * 14 + [False] * 18  # +2 net, 2W:0L, p1=0.25 >= 0.05 -> HOLD on N=32
        dec_32, det_32 = v4.evaluate_v4_confirm_gate(
            arm_tier1_ok={"G0_raw": g0_32, "G1": g2_32_weak, "G2": g2_32_weak},
            **base_kwargs,
        )
        self.assertEqual(dec_32, "HOLD")
        self.assertFalse(det_32["tier1_16_retention_check"]["pass"])

    def test_envlab_6arm_all_paired_comparisons_verdict_live(self) -> None:
        import tempfile
        import sleep_scale_stage as sss

        envlab = Path.home() / ".local" / "bin" / "environment-lab"
        if not envlab.is_file():
            envlab = Path("/workspace/.cargo-target/release/environment-lab")
        if not envlab.is_file():
            self.skipTest("environment-lab release binary not built")
        with tempfile.TemporaryDirectory(prefix="rs4-envlab-allpairs-") as td:
            lb_dir = Path(td)
            lb_id = "test-rs4-allpairs"
            _, pub_tasks = sss.seal_and_export_envlab_lockbox(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                subcommand_prefix="python-algo",
            )
            stub_codes = {str(t["task_id"]): "def solve(*args, **kwargs):\n    return -999999\n" for t in pub_tasks}
            arms = {a: stub_codes for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")}
            sub_path = lb_dir / "submission.json"
            sub_path.write_text(
                json.dumps(sss.build_envlab_python_algo_submission(lockbox_id=lb_id, public_tasks=pub_tasks, arm_codes=arms)),
                encoding="utf-8",
            )
            rcpt = sss.grade_envlab_lockbox_with_replay_check(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                submission_path=sub_path,
                subcommand_prefix="python-algo",
            )
            self.assertEqual(len(rcpt["aggregate_verdict"]["all_paired_comparisons"]), 30)
            verdict, summary = v4.evaluate_lockbox_from_envlab_receipt(
                rcpt,
                arm_trunc_rates={a: 0.0 for a in arms},
                arm_think_hits={a: 0 for a in arms},
            )
            self.assertEqual(verdict, "HOLD_LOCKBOX")
            self.assertTrue(summary["replay_refused"])
            self.assertIn("G2_vs_placebo_shuffled", summary["contrasts"])

    def test_envlab_python_algo_t2_lockbox_100pct_routing_and_6arm_grading(self) -> None:
        import tempfile
        import sleep_scale_stage as sss

        envlab = Path.home() / ".local" / "bin" / "environment-lab"
        if not envlab.is_file():
            envlab = Path("/workspace/.cargo-target/release/environment-lab")
        if not envlab.is_file():
            self.skipTest("environment-lab release binary not built")
        corpus = t4.build_routed_skill_v4_corpus(base_seed=2026122400, tier2_families=t4.RS7_TIER2_FAMILIES)
        g1_p = [t.format_prompt() for t in corpus.dev_search_g1_64]
        g2_p = [t.format_prompt() for t in corpus.dev_search_g2_40]
        r1 = rsr.UnsupervisedSkillRouter.fit(dev_prompts=g1_p, ood_cal_prompts=corpus.dev_ood_cal_prompts, k=4)
        r2 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=g1_p + g2_p,
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
            warm_start_from=r1,
            min_alignment_cos=0.85,
        )
        with tempfile.TemporaryDirectory(prefix="rs4-envlab-t2-") as td:
            lb_dir = Path(td)
            lb_id = "test-rs4-t2-allpairs"
            _, pub_tasks = sss.seal_and_export_envlab_lockbox(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                subcommand_prefix="python-algo-t2",
            )
            self.assertEqual(len(pub_tasks), 32)
            prompts = [v4.format_envlab_lockbox_prompt(t) for t in pub_tasks]
            for t, pr in zip(pub_tasks, prompts):
                self.assertEqual(t.get("expected"), {})
                self.assertEqual(t.get("hidden_tests"), [])
                self.assertEqual(len(t.get("public_checks") or ()), 2)
                self.assertIn("Public examples:", pr)
            purity = rsr.compute_cluster_purity(r2, prompts, [str(t["fn_name"]) for t in pub_tasks])
            self.assertEqual(purity["routed_rate"], 1.0)
            self.assertEqual(purity["purity"], 1.0)

            stub_codes = {str(t["task_id"]): f"def {t['fn_name']}(*args, **kwargs):\n    return -999999\n" for t in pub_tasks}
            arms = {a: stub_codes for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")}
            sub_path = lb_dir / "submission.json"
            sub_path.write_text(
                json.dumps(sss.build_envlab_python_algo_submission(lockbox_id=lb_id, public_tasks=pub_tasks, arm_codes=arms)),
                encoding="utf-8",
            )
            rcpt = sss.grade_envlab_lockbox_with_replay_check(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                submission_path=sub_path,
                subcommand_prefix="python-algo-t2",
            )
            self.assertEqual(len(rcpt["aggregate_verdict"]["all_paired_comparisons"]), 30)
            verdict, summary = v4.evaluate_lockbox_from_envlab_receipt(
                rcpt,
                arm_trunc_rates={a: 0.0 for a in arms},
                arm_think_hits={a: 0 for a in arms},
            )
            self.assertEqual(verdict, "HOLD_LOCKBOX")
            self.assertTrue(summary["replay_refused"])
            self.assertIn("G2_vs_frozen_G0", summary["contrasts"])

    def test_v7_sliding_triphase_bruteforce_and_corpus_alignment(self) -> None:
        import re
        rng = random.Random(20261224)
        for i in range(10):
            task = t4._gen_t2_sliding_triphase(rng, f"tri_{i}", "dev", 2)
            ns: dict = {}
            exec(task.reference_code, ns, ns)
            ref_fn = ns[task.fn_name]
            m_min, m_max = (int(x) for x in re.search(r"(\d+) <= len\(S\) <= (\d+)", task.problem_statement).groups())
            m_bm, m_br = (int(x) for x in re.search(r"x % (\d+) == (\d+)", task.problem_statement).groups())
            m_eb, m_mod, m_tgt = (int(x) for x in re.search(r"sum\(x \+ (-?\d+) for x in S\) % (\d+) == (\d+)", task.problem_statement).groups())
            m_par = int(re.search(r"count % 2 == (\d+)", task.problem_statement).group(1))
            w0, w1, w2 = (int(x) for x in re.search(r"W = \((-?\d+), (-?\d+), (-?\d+)\)", task.problem_statement).groups())
            m_lw = int(re.search(r"len\(S\) \* (\d+) \+ cyc_sum\(S\)", task.problem_statement).group(1))
            W = (w0, w1, w2)
            for (nums,), expected in task.test_cases[:5]:
                best = None
                n = len(nums)
                for l in range(n):
                    for r in range(l + m_min, min(n, l + m_max) + 1):
                        sub = nums[l:r]
                        if any(x % m_bm == m_br for x in sub):
                            continue
                        if sum(x + m_eb for x in sub) % m_mod == m_tgt and (sum(x & 1 for x in sub) % 2) == m_par:
                            val = len(sub) * m_lw + sum(sub[j] * W[j % 3] for j in range(len(sub)))
                            if best is None or val > best:
                                best = val
                bf = -1 if best is None else best
                self.assertEqual(expected, bf)
                self.assertEqual(ref_fn(nums), bf)

        corpus = t4.build_routed_skill_v4_corpus(
            base_seed=2026122400,
            tier2_families=t4.RS7_TIER2_FAMILIES,
            g2_per_family=14,
            cg2_per_family=6,
        )
        self.assertEqual(len(corpus.dev_search_g2_40), 56)
        self.assertEqual(len(corpus.dev_cluster_gate_g2_16), 24)
        r1 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_64],
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
        )
        r1_g2 = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_search_g2_40], [t.family for t in corpus.dev_search_g2_40])
        self.assertEqual(r1_g2["routed_rate"], 1.0)
        self.assertEqual(r1_g2["purity"], 1.0)

    def test_validate_pooled_baseline_instruments_matches_5pct_and_zero_think(self) -> None:
        # 1 single length-stop on a 16-task CG2 micro-split (1/16=6.25%) is 1/104=0.96% <= 5% pooled
        tr, th = v4.validate_pooled_baseline_instruments(
            (
                {"total": 24, "trunc_rate": 0.0, "raw_think_hits": 0},
                {"total": 16, "trunc_rate": 1 / 16, "raw_think_hits": 0},
                {"total": 64, "trunc_rate": 0.0, "raw_think_hits": 0},
            ),
            label="same-server G0_raw DEV baseline",
        )
        self.assertAlmostEqual(tr, 1 / 104, places=6)
        self.assertEqual(th, 0)

        # >5% pooled (6/104 = 5.77%) must fail closed with VOID_HARNESS_DEFECT
        with self.assertRaises(rsr.RoutedSkillError) as ctx:
            v4.validate_pooled_baseline_instruments(
                (
                    {"total": 24, "trunc_rate": 1 / 24, "raw_think_hits": 0},
                    {"total": 16, "trunc_rate": 1 / 16, "raw_think_hits": 0},
                    {"total": 64, "trunc_rate": 4 / 64, "raw_think_hits": 0},
                ),
            )
        self.assertEqual(ctx.exception.code, "VOID_HARNESS_DEFECT")

        # Any nonzero raw think hit on any split must fail closed immediately
        with self.assertRaises(rsr.RoutedSkillError) as ctx2:
            v4.validate_pooled_baseline_instruments(
                (
                    {"total": 24, "trunc_rate": 0.0, "raw_think_hits": 0},
                    {"total": 16, "trunc_rate": 0.0, "raw_think_hits": 1},
                    {"total": 64, "trunc_rate": 0.0, "raw_think_hits": 0},
                ),
            )
        self.assertEqual(ctx2.exception.code, "VOID_HARNESS_DEFECT")

    def test_stage_b_cluster_has_sufficient_fixes_high_mastery_rule(self) -> None:
        # Normal cluster requires >= 3 fixes
        self.assertTrue(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=3, n_turn0=4, n_total=12, g1_admitted=True))
        self.assertFalse(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=6, n_total=12, g1_admitted=True))
        # High-mastery admitted G1 (>=75% Turn-0 solved, e.g. 9/12 or 10/12) allows >=2 fixes (supports 4 steps <= 2.0 epochs)
        self.assertTrue(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=9, n_total=12, g1_admitted=True))
        self.assertTrue(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=10, n_total=12, g1_admitted=True))
        # Non-admitted cluster (e.g. c2) or only 1 fix must stay blocked when pos_all_solved=False
        self.assertFalse(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=10, n_total=12, g1_admitted=False))
        self.assertFalse(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=1, n_turn0=11, n_total=12, g1_admitted=True))
        # Under --stage-b-pos-all-solved, 6/6 solved (4 Turn-0 + 2 fixes) qualifies symmetrically even if g1_admitted=False, while 1 fix stays blocked
        self.assertTrue(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=4, n_total=6, g1_admitted=False, pos_all_solved=True))
        self.assertFalse(v4.stage_b_cluster_has_sufficient_fixes(n_fixes=1, n_turn0=5, n_total=6, g1_admitted=False, pos_all_solved=True))

        # Verify cross-cluster derangement works cleanly with active_cids including a 2-fix high-mastery cluster
        import routed_skill_v2_stage as v2

        corpus = t4.build_routed_skill_v4_corpus(base_seed=2027012100, tier2_families=t4.RS7_TIER2_FAMILIES, g2_per_family=12)
        by_fam: dict[str, list[Any]] = {}
        for task in corpus.dev_search_g2_40:
            by_fam.setdefault(task.family, []).append(task)
        fams = sorted(by_fam)
        t_lookup = {t.task_id: t for t in corpus.dev_search_g2_40}
        c0_tasks = by_fam[fams[0]]
        c3_tasks = by_fam[fams[3]]
        pos_by_c = {
            0: [{"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"def {t.fn_name}(*a, **k): return 0"} for t in c0_tasks[:2]],
            1: [],
            2: [],
            3: [{"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"def {t.fn_name}(*a, **k): return 0"} for t in c3_tasks[:3]],
        }
        rep_by_c = {
            0: [{"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"def {t.fn_name}(*a, **k): return 0"} for t in c0_tasks[2:5]],
            1: [],
            2: [],
            3: [{"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"def {t.fn_name}(*a, **k): return 0"} for t in c3_tasks[3:5]],
        }
        pl_pos, pl_rep, diag = v2.build_cross_cluster_deranged_placebo_rows(
            pos_by_c=pos_by_c,
            rep_by_c=rep_by_c,
            target_cids=(0, 1, 2, 3),
            task_lookup=t_lookup,
            active_cids=(0, 3),
        )
        self.assertEqual(len(pl_pos[0]), 2)
        self.assertEqual(len(pl_pos[3]), 3)
        self.assertEqual(len(pl_rep[0]), 3)
        self.assertEqual(diag["deranged_frac"], 1.0)
        self.assertEqual(diag["exec_pass_rate"], 0.0)

    def test_stage_b_frozen_cluster_admitted_symmetric_with_g2(self) -> None:
        # Strict net_vs_g0 > 0 matches G2's strict upgrade bar (rejects 0W:0L, 1W:1L, and regressions).
        self.assertFalse(v4.stage_b_frozen_cluster_admitted(net_vs_g0=-2))
        self.assertFalse(v4.stage_b_frozen_cluster_admitted(net_vs_g0=0))
        self.assertTrue(v4.stage_b_frozen_cluster_admitted(net_vs_g0=1))
        self.assertTrue(v4.stage_b_frozen_cluster_admitted(net_vs_g0=3))

    def test_vllm_generate_retries_remote_disconnected(self) -> None:
        import http.client
        from unittest import mock
        import sleep_scale_stage as sss

        calls = {"n": 0}
        body = json.dumps({"choices": [{"message": {"content": "ok"}, "token_ids": [1], "finish_reason": "stop"}]}).encode("utf-8")

        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self
            def __exit__(self, *a: object) -> bool:
                return False
            def read(self) -> bytes:
                return body

        def _fake_urlopen(req: object, timeout: float = 0.0) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                raise http.client.RemoteDisconnected("transient reset")
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch("time.sleep"):
            r = sss._vllm_generate("http://127.0.0.1:9999/v1", "m", "hi", temperature=0.0, seed=42)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(r.text, "ok")

    def test_strict_lockbox_gate_enforces_all_5_contrasts_and_ood_zero_regression(self) -> None:
        arms = ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
        z_trunc = {a: 0.0 for a in arms}
        z_think = {a: 0 for a in arms}

        def _mk_rcpt(frozen_net: int = 6, frozen_p: float = 0.015625, ood_net: int = 0) -> dict[str, Any]:
            in_fam = [
                {"comparison": "G2_vs_G0_raw", "candidate_only_win": 10, "baseline_only_win": 0, "net_gains": 10, "p_one_sided": 0.000977, "stratified_exact_p_one_sided": 0.000977},
                {"comparison": "G2_vs_G1", "candidate_only_win": 10, "baseline_only_win": 0, "net_gains": 10, "p_one_sided": 0.000977, "stratified_exact_p_one_sided": 0.000977},
                {"comparison": "G2_vs_frozen_G0", "candidate_only_win": max(0, frozen_net), "baseline_only_win": max(0, -frozen_net), "net_gains": frozen_net, "p_one_sided": frozen_p, "stratified_exact_p_one_sided": frozen_p},
                {"comparison": "G2_vs_placebo_wrong_route", "candidate_only_win": 10, "baseline_only_win": 0, "net_gains": 10, "p_one_sided": 0.000977, "stratified_exact_p_one_sided": 0.000977},
                {"comparison": "G2_vs_placebo_shuffled", "candidate_only_win": 8, "baseline_only_win": 0, "net_gains": 8, "p_one_sided": 0.003906, "stratified_exact_p_one_sided": 0.003906},
            ]
            ood = [
                {"comparison": "G2_vs_G0_raw", "candidate_only_win": max(0, ood_net), "baseline_only_win": max(0, -ood_net), "net_gains": ood_net, "p_one_sided": 0.5, "stratified_exact_p_one_sided": 0.5},
            ]
            return {
                "second_replay_refused": True,
                "aggregate_verdict": {
                    "all_paired_comparisons": in_fam,
                    "in_family_paired_comparisons": in_fam,
                    "ood_paired_comparisons": ood,
                },
            }

        # 1. All 5 contrasts < 0.05 + OOD net == 0 -> WEIGHT_RSI_CONFIRMED
        v_ok, d_ok = v4.evaluate_lockbox_from_envlab_receipt(_mk_rcpt(), arm_trunc_rates=z_trunc, arm_think_hits=z_think, strict_all_contrasts=True)
        self.assertEqual(v_ok, "WEIGHT_RSI_CONFIRMED")
        self.assertTrue(d_ok["frozen_ok"])
        self.assertTrue(d_ok["ood_ok"])

        # 2. Failing ONLY G2_vs_frozen_G0 must HOLD under strict_all_contrasts=True
        v_fr, d_fr = v4.evaluate_lockbox_from_envlab_receipt(_mk_rcpt(frozen_net=2, frozen_p=0.25), arm_trunc_rates=z_trunc, arm_think_hits=z_think, strict_all_contrasts=True)
        self.assertEqual(v_fr, "HOLD_LOCKBOX")
        self.assertFalse(d_fr["frozen_ok"])

        # 3. Failing ONLY blind external OOD retention (net = -1) must HOLD
        v_ood, d_ood = v4.evaluate_lockbox_from_envlab_receipt(_mk_rcpt(ood_net=-1), arm_trunc_rates=z_trunc, arm_think_hits=z_think, strict_all_contrasts=True, require_ood=True)
        self.assertEqual(v_ood, "HOLD_LOCKBOX")
        self.assertFalse(d_ood["ood_ok"])

        # 4. require_ood=True must fail closed with E_LOCKBOX_MISSING_CONTRAST if ood_paired_comparisons is empty
        empty_ood_rcpt = _mk_rcpt()
        empty_ood_rcpt["aggregate_verdict"]["ood_paired_comparisons"] = []
        with self.assertRaises(rsr.RoutedSkillError) as ctx_ood:
            v4.evaluate_lockbox_from_envlab_receipt(empty_ood_rcpt, arm_trunc_rates=z_trunc, arm_think_hits=z_think, strict_all_contrasts=True, require_ood=True)
        self.assertEqual(ctx_ood.exception.code, "E_LOCKBOX_MISSING_CONTRAST")

    def test_envlab_noble_nssa_t2_ood_lockbox_live(self) -> None:
        import tempfile
        import noble_v3_tasks as nvt
        import sleep_scale_stage as sss

        envlab = Path.home() / ".local" / "bin" / "environment-lab"
        if not envlab.is_file():
            self.skipTest("environment-lab release binary not built")
        # Fit unsupervised r1 & r2_exp strictly on Noble DEV prompts and verify 24/24 in-family routed & 0/6 OOD misrouted!
        ncorp = t4.build_routed_skill_v4_corpus(
            base_seed=2028114101,
            tier1_families=nvt.NOBLE_T1_FAMILIES,
            tier2_families=nvt.NOBLE_T2_FAMILIES,
            g1_per_family=10,
            g2_per_family=6,
            eval_t2_per_family=7,
        )
        g1_p = [t.format_prompt() for t in ncorp.dev_search_g1_64]
        g2_p = [t.format_prompt() for t in ncorp.dev_search_g2_40]
        r1 = rsr.UnsupervisedSkillRouter.fit(dev_prompts=g1_p, ood_cal_prompts=ncorp.dev_ood_cal_prompts, k=4)
        r2_exp, _ = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=r1,
            dev_prompts_g1=g1_p,
            dev_prompts_g2=g2_p,
            ood_cal_prompts=ncorp.dev_ood_cal_prompts,
            k_g2=4,
        )
        with tempfile.TemporaryDirectory(prefix="rs4-envlab-noble-ood-") as td:
            lb_dir = Path(td)
            lb_id = "test-noble-ood-6arm"
            _, pub_tasks = sss.seal_and_export_envlab_lockbox(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                subcommand_prefix="noble-nssa-t2-ood",
                cohorts=6,
            )
            self.assertEqual(len(pub_tasks), 30)
            self.assertEqual(sum(1 for t in pub_tasks if t["fn_name"] == "noble_ring_crc_fold"), 6)
            in_fam_routed_r1, in_fam_routed_r2, ood_misrouted_r1, ood_misrouted_r2 = 0, 0, 0, 0
            for t in pub_tasks:
                self.assertEqual(t.get("expected"), {})
                self.assertEqual(t.get("hidden_tests"), [])
                pr = v4.format_envlab_lockbox_prompt(t)
                d1 = r1.route(pr)
                d2 = r2_exp.route(pr)
                if t["fn_name"] == "noble_ring_crc_fold":
                    if d1.cluster_id is not None:
                        ood_misrouted_r1 += 1
                    if d2.cluster_id is not None:
                        ood_misrouted_r2 += 1
                else:
                    if d1.cluster_id is not None:
                        in_fam_routed_r1 += 1
                    if d2.cluster_id is not None:
                        in_fam_routed_r2 += 1
            self.assertEqual(in_fam_routed_r1, 24)
            self.assertEqual(in_fam_routed_r2, 24)
            self.assertEqual(ood_misrouted_r1, 0)
            self.assertEqual(ood_misrouted_r2, 0)

            stub_codes = {str(t["task_id"]): f"```rust\npub fn {t['fn_name']}(a: &[u8], b: u64) -> i64 {{ return 0i64; }}\n```" for t in pub_tasks}
            arms = {a: stub_codes for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")}
            sub_path = lb_dir / "submission.json"
            sub_path.write_text(
                json.dumps(sss.build_envlab_python_algo_submission(lockbox_id=lb_id, public_tasks=pub_tasks, arm_codes=arms)),
                encoding="utf-8",
            )
            rcpt = sss.grade_envlab_lockbox_with_replay_check(
                envlab_bin=envlab,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                submission_path=sub_path,
                subcommand_prefix="noble-nssa-t2-ood",
            )
            agg = rcpt["aggregate_verdict"]
            self.assertEqual(agg["in_family_episode_count"], 24)
            self.assertEqual(agg["ood_episode_count"], 6)
            self.assertEqual(len(agg["in_family_paired_comparisons"]), 30)
            self.assertEqual(len(agg["ood_paired_comparisons"]), 30)
            verdict, summary = v4.evaluate_lockbox_from_envlab_receipt(
                rcpt,
                arm_trunc_rates={a: 0.0 for a in arms},
                arm_think_hits={a: 0 for a in arms},
                strict_all_contrasts=True,
                require_ood=True,
            )
            self.assertEqual(verdict, "HOLD_LOCKBOX")
            self.assertTrue(summary["replay_refused"])
            self.assertTrue(summary["ood_ok"])
            self.assertFalse(summary["frozen_ok"])

    def test_stage_b_control_eligibility_prunes_unused_placebo_and_zero_t2_frozen(self) -> None:
        # Cluster 1: frozen has 4 real T2 fixes (eligible!), but G2 preflight upgraded only {0, 2} -> placebo_c1 pruned!
        fr1, pl1 = v4.stage_b_control_eligibility(
            cid=1, fr_has_sufficient_t2_fixes=True, fr_sft_count=4, pos_all_solved=True,
            g2_eligible=True, pl_sft_count=3, preflight_upgraded_cids={0, 2},
        )
        self.assertTrue(fr1)
        self.assertFalse(pl1)
        # Cluster 3: frozen has 0 T2 solves -> pruned symmetrically with G2!
        fr3, pl3 = v4.stage_b_control_eligibility(
            cid=3, fr_has_sufficient_t2_fixes=False, fr_sft_count=0, pos_all_solved=True,
            g2_eligible=False, pl_sft_count=0, preflight_upgraded_cids={0, 2},
        )
        self.assertFalse(fr3)
        self.assertFalse(pl3)
        # Cluster 2: both frozen and placebo eligible when cid in preflight_upgraded_cids
        fr2, pl2 = v4.stage_b_control_eligibility(
            cid=2, fr_has_sufficient_t2_fixes=True, fr_sft_count=6, pos_all_solved=True,
            g2_eligible=True, pl_sft_count=5, preflight_upgraded_cids={0, 2},
        )
        self.assertTrue(fr2)
        self.assertTrue(pl2)

    def test_select_stage_b_g1_init_cross_skill_fallback(self) -> None:
        gate = {
            "0": {"admitted": False, "net": -1, "g1_pass_rate": 0.33},
            "2": {"admitted": True, "net": 0, "g1_pass_rate": 1.0},
            "3": {"admitted": True, "net": 3, "g1_pass_rate": 1.0},
        }
        # Same-cluster admitted uses own G1 adapter
        p2, k2 = v4.select_stage_b_g1_init(
            cid=2, admitted_clusters=[2, 3], cluster_gate_g1=gate, rem_adapters="/rem", cross_skill_fallback=True
        )
        self.assertEqual((p2, k2), ("/rem/g1/g1_c2", "same_cluster"))
        # Non-admitted cluster falls back to highest-DEV-gain admitted G1 adapter (c3) when enabled
        p0, k0 = v4.select_stage_b_g1_init(
            cid=0, admitted_clusters=[2, 3], cluster_gate_g1=gate, rem_adapters="/rem", cross_skill_fallback=True
        )
        self.assertEqual((p0, k0), ("/rem/g1/g1_c3", "cross_skill_best_g1"))
        # Disabled fallback preserves cold None
        p0_cold, k0_cold = v4.select_stage_b_g1_init(
            cid=0, admitted_clusters=[2, 3], cluster_gate_g1=gate, rem_adapters="/rem", cross_skill_fallback=False
        )
        self.assertEqual((p0_cold, k0_cold), (None, "cold_none"))

    def test_wave2b_warmup_warmstart_surgery_and_zero_step_carry_forward(self) -> None:
        import tempfile, numpy as np
        import neon_bootstrap_corpus as nbc, routed_skill_trainer as rst

        # (a) LR warmup starts <= 0.5x on step 0 for total_steps >= 4 (10 & 18)
        self.assertLessEqual(rst.cosine_lr_multiplier(0, 10), 0.5)
        self.assertLessEqual(rst.cosine_lr_multiplier(0, 18), 0.5)
        self.assertAlmostEqual(rst.cosine_lr_multiplier(1, 10), 1.0, places=6)

        # (b) Warm-start scale_0.75 & scale_1.25 scale delta (W_trained - W_init), not total W_trained
        rng, r, d_in, d_out = np.random.default_rng(20270102), 4, 16, 12
        mod = "base_model.model.backbone.layers.26.mixer.q_proj"
        ka, kb = f"{mod}.lora_A.weight", f"{mod}.lora_B.weight"
        a1, b1 = np.zeros((r, d_in)), np.zeros((d_out, r))
        a1[:2], b1[:, :2] = rng.normal(size=(2, d_in)), rng.normal(size=(d_out, 2))
        a2, b2 = a1.copy(), b1.copy()
        a2[2:], b2[:, 2:] = rng.normal(size=(2, d_in)), rng.normal(size=(d_out, 2))
        dw_init, dw_tr = b1 @ a1, b2 @ a2
        cmap = dict(rst.build_weight_surgery_candidates({ka: a1, kb: b1}, {ka: a2, kb: b2}, include_extrapolation=True))
        dw_75, dw_125 = cmap["scale_0.75"][kb] @ cmap["scale_0.75"][ka], cmap["scale_1.25"][kb] @ cmap["scale_1.25"][ka]
        np.testing.assert_allclose(dw_75, 0.25 * dw_init + 0.75 * dw_tr, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(dw_125, -0.25 * dw_init + 1.25 * dw_tr, rtol=1e-10, atol=1e-10)
        self.assertGreater(float(np.linalg.norm(dw_75 - 0.75 * dw_tr)), 0.1)
        cold = dict(rst.build_weight_surgery_candidates(None, {ka: a2, kb: b2}))
        np.testing.assert_allclose(cold["scale_0.75"][kb] @ cold["scale_0.75"][ka], 0.75 * dw_tr, rtol=1e-10, atol=1e-10)

        # (c) Zero-step carry-forward allowed with init_adapter_dir, fail-closed without it
        with tempfile.TemporaryDirectory(prefix="wave2b-cf-") as td:
            root = Path(td)
            sf = {s: {k: root / f"{s}_{k}.jsonl" for k in ("sft_bk", "replay_bk", "sft_placebo", "replay_placebo")} for s in nbc.ROUTED_SPECIALIST_SLOTS}
            rm = {"regime": "sleep_consolidation", "is_rsi_claim_eligible": True, "bootstrap_teacher": None, "teacher_calls": 0}
            c_ads, p_ads = {s: f"B2b_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS}, {s: f"placebo_B2b_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS}
            inits = {s: str(root / f"B1d_{s}") for s in nbc.ROUTED_SPECIALIST_SLOTS}
            man = nbc.build_routed_specialist_trainer_manifest(
                wave=2, regime_meta=rm, base_model_dir="/m", out_dir=root, slot_files=sf,
                candidate_adapters=c_ads, placebo_adapters=p_ads, parent_slot_init_adapters=inits,
                slot_steps={"nssa": 0, "triton": 12, "pyfix_sys": 14},
            )
            nssa_j = [j for j in man["jobs"] if j["specialist_slot"] == "nssa"]
            self.assertEqual([j["max_steps"] for j in nssa_j], [0, 0])
            self.assertTrue(all(j["init_adapter_dir"] == inits["nssa"] for j in nssa_j))
            with self.assertRaises(nbc.CorpusError) as ctx_z:
                nbc.build_routed_specialist_trainer_manifest(
                    wave=2, regime_meta=rm, base_model_dir="/m", out_dir=root, slot_files=sf,
                    candidate_adapters=c_ads, placebo_adapters=p_ads, parent_slot_init_adapters=None, slot_steps={"nssa": 0},
                )
            self.assertEqual(ctx_z.exception.code, "E_ZERO_STEPS_REQUIRES_INIT_ADAPTER")
            src_ad, dst_ad = root / "B1d_nssa", root / "adapters" / "B2b_nssa"
            src_ad.mkdir(parents=True, exist_ok=True)
            hdr = json.dumps({"base_model.model.x.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            (src_ad / "adapter_model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00\x00\x00")
            (src_ad / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
            cf = rst.carry_forward_peft_adapter_dir(src_ad, dst_ad)
            self.assertEqual((cf["tensor_count"], len(cf["weights_sha256"])), (1, 64))
            self.assertEqual((dst_ad / "adapter_model.safetensors").read_bytes(), (src_ad / "adapter_model.safetensors").read_bytes())
            self.assertEqual(rst.compute_pre_eval_gate_verdict(
                [{"adapter_name": "g2_c0", "skipped": False, "carried_forward": True, "placebo_shuffled": False, "logit_margin_probe": None}],
                enable_logit_margin_probe=True, strict_weak_kill=True,
            ), "PROCEED_EVAL")

    def test_wave2c_four_specialist_split_warmstart_and_pooled_triton(self) -> None:
        import tempfile, domain_specialist_router as dsr, neon_bootstrap_corpus as nbc, parity_arena_gen as pag
        rows = list(pag.generate_pool_tasks(pag.PoolId.DEV_W2)) + list(nbc.build_v58_dev_noble_replay_rows()) + list(nbc.build_oof36_chat_replay_rows())
        c4, p4 = {s: f"B2c_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS_4}, {s: f"placebo_B2c_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS_4}
        st4 = dsr.fit_domain_specialist_router(rows, candidate_adapters=c4, placebo_adapters=p4, split_pyfix_sys=True, include_engram_ngrams=True)
        dsr.verify_router_state(st4)
        self.assertEqual((st4["route_slots"], set(dsr.required_adapters_for_role(st4))), (list(dsr.ROUTE_SLOTS_4), set(c4.values()) | {"B0_v58_blend"}))
        self.assertEqual(dsr.route_prompt(st4, next(r["prompt"] for r in rows if r["domain"] == "multifile_python_bugfix"))["adapter_name"], "B2c_pyfix")
        self.assertEqual(dsr.route_prompt(st4, next(r["prompt"] for r in rows if r["domain"] == "systems_and_meta_policy"))["adapter_name"], "B2c_sysmeta")
        with tempfile.TemporaryDirectory(prefix="wave2c-4slot-") as td:
            root = Path(td)
            sf4 = {s: {k: root / f"{s}_{k}.jsonl" for k in ("sft_bk", "replay_bk", "sft_placebo", "replay_placebo")} for s in nbc.ROUTED_SPECIALIST_SLOTS_4}
            rm = {"regime": "teacher_bootstrap_distillation", "is_rsi_claim_eligible": False, "bootstrap_teacher": "gemini_neon", "teacher_calls": 160}
            man = nbc.build_routed_specialist_trainer_manifest(
                wave=2, regime_meta=rm, base_model_dir="/m", out_dir=root, slot_files=sf4, candidate_adapters=c4, placebo_adapters=p4,
                parent_slot_init_adapters={"nssa": "/p/B1d_nssa", "triton": "/p/B1d_triton", "pyfix_sys": "/p/B1d_pyfix_sys"},
                slot_steps={"nssa": 0, "triton": 14, "pyfix": 12, "sysmeta": 14}, slots=nbc.ROUTED_SPECIALIST_SLOTS_4,
            )
            self.assertTrue(man["kl_anchor_init_adapter"] and len(man["jobs"]) == 8)
            self.assertEqual({j["specialist_slot"]: (j["init_adapter_dir"], j["max_steps"]) for j in man["jobs"] if not j["placebo_shuffled"]},
                             {"nssa": ("/p/B1d_nssa", 0), "triton": ("/p/B1d_triton", 14), "pyfix": ("/p/B1d_pyfix_sys", 12), "sysmeta": ("/p/B1d_pyfix_sys", 14)})


if __name__ == "__main__":
    unittest.main()
