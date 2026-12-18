"""Comprehensive pre-GPU unit & red-team test suite for `Nemotron-RoutedSkill-RSI-v2`."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "tools" / "nemotron-rsi"))

import routed_skill_router as rsr  # noqa: E402
import routed_skill_trainer as rst  # noqa: E402
import routed_skill_v2_stage as rs2  # noqa: E402
import routed_skill_v2_tasks as t2  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402


class TestRoutedSkillRsiV2(unittest.TestCase):
    def test_tier2_corpus_disjoint_and_positive_control(self) -> None:
        c = t2.build_routed_skill_v2_corpus()
        self.assertTrue(rs2.check_wrapper_boilerplate_parity(c.dev_search_g1_48, c.dev_search_g2_56))
        # All internal splits + v1 EVAL must have strictly 0 semantic fingerprint overlap
        all_tasks = (
            c.dev_ood_proxy_24
            + c.dev_search_g1_48
            + c.dev_search_g2_56
            + c.dev_cluster_gate_g1_24
            + c.dev_cluster_gate_g2_24
            + c.dev_guard_48
            + c.eval_tier2_96
            + c.eval_tier1_32
            + c.eval_ood_32
            + c.ret_coding_48
        )
        fps = [t.semantic_fingerprint for t in all_tasks]
        self.assertEqual(len(fps), len(set(fps)), "Duplicate semantic fingerprint inside v2 corpus!")
        v1_fps = t2.load_v1_eval_fingerprints()
        self.assertEqual(len(set(fps) & v1_fps), 0, "v2 corpus overlapped v1 EVAL_CONFIRM!")

        # Positive control 100% across all 4 Tier-2 families + brute-force sliding subarray cross-check
        sample = list(c.dev_search_g2_56[:16]) + list(c.dev_cluster_gate_g2_24[:8])
        verdicts = sst.verify_python_batch_fast(
            [(f"```python\n{t.reference_code}\n```", t.fn_name, t.test_cases) for t in sample],
            max_workers=8,
        )
        self.assertEqual(sum(v.ok for v in verdicts), len(sample))

    def test_router_k4_to_k8_purity_crosstier_and_parent_warmstart(self) -> None:
        c = t2.build_routed_skill_v2_corpus()
        r1 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in c.dev_search_g1_48],
            ood_cal_prompts=c.dev_ood_cal_prompts,
            k=4,
        )
        r2, diag = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=r1,
            dev_prompts_g1=[t.format_prompt() for t in c.dev_search_g1_48],
            dev_prompts_g2=[t.format_prompt() for t in c.dev_search_g2_56],
            ood_cal_prompts=c.dev_ood_cal_prompts,
            k_g2=4,
            min_alignment_cos=0.85,
            min_assignment_agreement=0.95,
        )
        self.assertGreaterEqual(diag["exact_assignment_agreement"], 0.95)
        self.assertGreaterEqual(diag["alignment_mean_cos"], 0.85)
        joint = c.dev_guard_48 + c.dev_cluster_gate_g2_24
        pj = rsr.compute_cluster_purity(r2, [t.format_prompt() for t in joint], [t.family for t in joint])
        self.assertGreaterEqual(pj["purity"], 0.95)
        self.assertEqual(pj["routed_rate"], 1.0)

        # Tier-local cyclic shift must NEVER shift a Tier-2 cluster onto Tier-1!
        r2_adm = r2.with_admitted(admitted_clusters=list(range(8)), adapter_names={i: f"a_{i}" for i in range(8)})
        for t in c.dev_cluster_gate_g2_24:
            d_clean = r2_adm.route(t.format_prompt())
            d_shift = r2_adm.route(t.format_prompt(), cyclic_shift_admitted=True, tier_local_groups=(rs2.TIER1_CIDS, rs2.TIER2_CIDS))
            self.assertIsNotNone(d_clean.cluster_id)
            self.assertIsNotNone(d_shift.cluster_id)
            assert d_clean.cluster_id is not None and d_shift.cluster_id is not None
            self.assertGreaterEqual(d_clean.cluster_id, 4)
            self.assertGreaterEqual(d_shift.cluster_id, 4)
            self.assertNotEqual(d_clean.cluster_id, d_shift.cluster_id)

        # Bounded parent cosine floor returns None when floor is unreachable
        p_none, _ = r2.find_nearest_parent_cluster(4, [0, 1, 2, 3], tau_parent=0.99)
        self.assertIsNone(p_none)
        p_ok, cos_ok = r2.find_nearest_parent_cluster(4, [0, 1, 2, 3], tau_parent=max(0.15, r1.threshold_tau))
        self.assertIsNotNone(p_ok)
        self.assertGreaterEqual(cos_ok, max(0.15, r1.threshold_tau))

    def test_trainer_grad_accum1_replay_and_epoch_cap_and_placebo_guard(self) -> None:
        pos = [{"task_id": f"p{i}", "prompt": f"P{i}", "completion": f"C{i}"} for i in range(4)]
        rep = [{"task_id": f"r{i}", "prompt": f"RP{i}", "completion": f"RC{i}"} for i in range(4)]

        # Fix #575 Blocker 1b: grad_accum=1 must alternate positive/replay (50/50!)
        batches, vc = rst.build_cluster_schedule(
            recovered_misses=pos, in_cluster_replay=rep, exact_steps=8, grad_accum=1, seed=42, placebo_shuffled=False
        )
        self.assertEqual(vc, 1.0)
        self.assertEqual(len(batches), 8)
        n_rep_drawn = sum(1 for mb in batches if mb[0]["task_id"].startswith("r"))
        self.assertEqual(n_rep_drawn, 4, "grad_accum=1 must draw 50% replay steps!")

        # Positive-epoch cap: 4 pos samples with no replay at max_epochs=2.0 -> <= 8 steps (NOT 16!)
        cap_no_rep = rst.compute_dynamic_step_cap(
            requested_steps=16, n_unique_samples=4, grad_accum=1, max_epochs=2.0, n_pos_samples=4, has_replay=False
        )
        self.assertEqual(cap_no_rep, 8)
        # With replay alternating, 12 total steps uses 6 pos draws = 1.5 pos epochs <= 2.0
        cap_with_rep = rst.compute_dynamic_step_cap(
            requested_steps=12, n_unique_samples=8, grad_accum=1, max_epochs=2.0, n_pos_samples=4, has_replay=True
        )
        self.assertEqual(cap_with_rep, 12)

        # Red-team: placebo_shuffled with <2 rows must raise exact VOID_PLACEBO_DEGENERATE
        with self.assertRaises(rst.RoutedSkillTrainError) as ctx:
            rst.build_cluster_schedule(
                recovered_misses=[pos[0]], in_cluster_replay=[], exact_steps=4, grad_accum=1, placebo_shuffled=True
            )
        self.assertEqual(ctx.exception.code, "VOID_PLACEBO_DEGENERATE")

    def test_cross_cluster_deranged_placebo_exec_pass_rate(self) -> None:
        c = t2.build_routed_skill_v2_corpus()
        r1 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in c.dev_search_g1_48],
            ood_cal_prompts=c.dev_ood_cal_prompts,
            k=4,
        )
        r2, _ = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=r1,
            dev_prompts_g1=[t.format_prompt() for t in c.dev_search_g1_48],
            dev_prompts_g2=[t.format_prompt() for t in c.dev_search_g2_56],
            ood_cal_prompts=c.dev_ood_cal_prompts,
            k_g2=4,
        )
        rows = [
            {"task_id": t.task_id, "prompt": t.format_prompt(), "completion": f"```python\n{t.reference_code}\n```"}
            for t in c.dev_search_g2_56
        ]
        by_c = {}
        for cid in rs2.TIER2_CIDS:
            by_c[cid] = [r for r in rows if r2.route(r["prompt"], ignore_admitted_filter=True).cluster_id == cid]
        pl_pos, _, diag = rs2.build_cross_cluster_deranged_placebo_rows(
            pos_by_c={cid: by_c[cid][:6] for cid in rs2.TIER2_CIDS},
            rep_by_c={cid: by_c[cid][6:10] for cid in rs2.TIER2_CIDS},
            target_cids=rs2.TIER2_CIDS,
            task_lookup={t.task_id: t for t in c.dev_search_g2_56},
        )
        self.assertEqual(diag["deranged_frac"], 1.0)
        self.assertEqual(diag["exec_pass_rate"], 0.0)
        for cid in rs2.TIER2_CIDS:
            self.assertEqual(len(pl_pos[cid]), 6)

    def test_confirm_gate_4arm_tier1_and_5contrast_tier2_and_chat_zero_loss(self) -> None:
        n2, n1, nood = 96, 32, 32
        g0 = [False] * n2
        g2 = [i < 48 for i in range(n2)]
        other = [i < 24 for i in range(n2)]
        dec, det = rs2.evaluate_v2_confirm_gate(
            arm_tier2_ok={
                "G0_raw": g0,
                "G1": other,
                "G2": g2,
                "frozen_G0": other,
                "placebo_wrong_route": other,
                "placebo_shuffled": other,
            },
            # Exactly 4 arms on EVAL_TIER1_32 (verifying builder note #1: no E_MISSING_ARM!)
            arm_tier1_ok={
                "G0_raw": [False] * n1,
                "G1": [i < 24 for i in range(n1)],
                "G2": [i < 24 for i in range(n1)],
                "placebo_wrong_route": [False] * n1,
            },
            arm_ood_ok={a: [i < 12 for i in range(nood)] for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            g0_chat_ok=[True] * 64,
            g2_chat_ok=[True] * 64,
            g0_ret_ok=[True] * 48,
            g2_ret_ok=[True] * 48,
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            in_family_routed_rate=1.0,
            g2_admitted_clusters=[0, 1, 2, 4, 5, 6],
            g2_new_admitted_clusters=[4, 5, 6],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec, "PROMOTE", det)

        # Red-team: 1 chat gross loss must FAIL retention_ok (reconciled #575 5b)
        g2_chat_1loss = [False] + [True] * 63
        dec2, det2 = rs2.evaluate_v2_confirm_gate(
            arm_tier2_ok={"G0_raw": g0, "G1": other, "G2": g2, "frozen_G0": other, "placebo_wrong_route": other, "placebo_shuffled": other},
            arm_tier1_ok={"G0_raw": [False] * n1, "G1": [i < 24 for i in range(n1)], "G2": [i < 24 for i in range(n1)]},
            arm_ood_ok={a: [i < 12 for i in range(nood)] for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            g0_chat_ok=[True] * 64,
            g2_chat_ok=g2_chat_1loss,
            g0_ret_ok=[True] * 48,
            g2_ret_ok=[True] * 48,
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")},
            in_family_routed_rate=1.0,
            g2_admitted_clusters=[0, 1, 2, 4, 5, 6],
            g2_new_admitted_clusters=[4, 5, 6],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec2, "HOLD")
        self.assertFalse(det2["retention_ok"])

    def test_envlab_6arm_python_algo_lockbox_smoke_tempdir(self) -> None:
        envlab_bin = Path("/workspace/.cargo-target/release/environment-lab")
        if not envlab_bin.is_file():
            self.skipTest("environment-lab release binary not present")
        with tempfile.TemporaryDirectory(prefix="envlab_6arm_smoke_") as td:
            lb_dir = Path(td)
            lb_id = "smoke-6arm-v2-test"
            pub_file, public_tasks = sss.seal_and_export_envlab_lockbox(
                envlab_bin=envlab_bin,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                subcommand_prefix="python-algo",
            )
            self.assertTrue(pub_file.is_file())
            self.assertGreaterEqual(len(public_tasks), 16)
            arms = ("G0_raw", "G1", "G2", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
            arm_codes = {a: {str(t["task_id"]): "```python\ndef solve(*a):\n    return 0\n```" for t in public_tasks} for a in arms}
            sub_payload = sss.build_envlab_python_algo_submission(
                lockbox_id=lb_id, public_tasks=public_tasks, arm_codes=arm_codes
            )
            sub_path = lb_dir / "submission.json"
            sub_path.write_text(json.dumps(sub_payload, indent=2), encoding="utf-8")
            rcpt = sss.grade_envlab_lockbox_with_replay_check(
                envlab_bin=envlab_bin,
                lockbox_dir=lb_dir,
                lockbox_id=lb_id,
                submission_path=sub_path,
                subcommand_prefix="python-algo",
            )
            self.assertTrue(rcpt.get("second_replay_refused", False), f"Expected 2nd replay refusal: {rcpt}")


if __name__ == "__main__":
    unittest.main()
