"""Unit tests for Sprint 66 `Nemotron-RoutedSkill-RSI-v33-G3` (`G0 -> G1 -> G2 -> G3` Tier-3 stacking)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import routed_skill_g3_stage as g3s  # noqa: E402
import routed_skill_g3_tasks as t3  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402


def _all_prior_manifests() -> list[Path]:
    return sorted((REPO_ROOT / "data" / "evidence").glob("routed_skill_rsi_v*/eval_confirm_manifest.jsonl"))


class TestRoutedSkillG3(unittest.TestCase):
    def test_g3_corpus_disjoint_pos_control_stub_kill_and_router_alignment(self) -> None:
        manifests = _all_prior_manifests()
        corpus = t3.build_routed_skill_g3_corpus(
            base_seed=2027020100,
            prior_manifests=manifests,
            g3_per_family=4,
            cg3_per_family=2,
            eval_t3_per_family=4,
            eval_t2_per_family=2,
            eval_t1_per_family=2,
        )
        self.assertGreaterEqual(corpus.prior_eval_excluded_count, 2000)
        self.assertEqual(len(corpus.dev_search_g3), 16)
        self.assertEqual(len(corpus.dev_cluster_gate_g3), 8)
        self.assertEqual(len(corpus.eval_tier3), 16)
        self.assertEqual(len(corpus.eval_tier2), 8)
        self.assertEqual(len(corpus.eval_tier1), 8)
        self.assertEqual(len(corpus.eval_ood_16), 16)

        all_coding = corpus.dev_search_g3 + corpus.dev_cluster_gate_g3 + corpus.eval_confirm_all + corpus.ret_coding_48
        fps = [t.semantic_fingerprint for t in all_coding]
        self.assertEqual(len(fps), len(set(fps)))

        for t in corpus.dev_search_g3 + corpus.eval_tier3:
            self.assertTrue(sst.verify_python_solution(t.reference_code, fn_name=t.fn_name, test_cases=t.test_cases).ok)
            self.assertFalse(sst.verify_python_solution(t.stub_code, fn_name=t.fn_name, test_cases=t.test_cases).ok)

        c2_tasks = [t for t in corpus.dev_search_g3 if t.family == "rs33_t3_sliding_triphase_pos"]
        self.assertEqual(len(c2_tasks), 4)
        for t in c2_tasks:
            self.assertTrue(any(len(inp[0]) == 5000 for inp, _ in t.test_cases))

        v32_router_path = REPO_ROOT / "data" / "evidence" / "routed_skill_rsi_v32" / "skillbank_g2" / "router.json"
        if v32_router_path.is_file():
            r2 = rsr.UnsupervisedSkillRouter.load(v32_router_path)
            expected_cid = {
                "rs33_t3_bitpack_keysched": 0,
                "rs33_t3_parity_heat_dijkstra": 1,
                "rs33_t3_sliding_triphase_pos": 2,
                "rs33_t3_dp_quad_triphase": 3,
            }
            for t in corpus.dev_search_g3 + corpus.eval_tier3:
                dec = r2.route(t.format_prompt(), ignore_admitted_filter=True)
                self.assertEqual(dec.cluster_id, expected_cid[t.family])

    def test_interleave_stage_c_replay_order(self) -> None:
        t2_rows = [{"id": f"t2_{i}"} for i in range(4)]
        t1_rows = [{"id": f"t1_{i}"} for i in range(2)]
        t3_rows = [{"id": f"t3_{i}"} for i in range(2)]
        out = g3s.interleave_stage_c_replay(t2_rows, t1_rows, t3_rows, t2_per_cycle=2, t1_per_cycle=1, t3_per_cycle=1)
        self.assertEqual([r["id"] for r in out], ["t2_0", "t2_1", "t1_0", "t3_0", "t2_2", "t2_3", "t1_1", "t3_1"])

    def test_evaluate_g3_confirm_gate_6_contrast_iut_and_fail_closed(self) -> None:
        n = 40
        base_fail = [False] * n
        g3_win = [True] * 24 + [False] * 16
        g2_mid = [True] * 10 + [False] * 30
        g1_low = [True] * 8 + [False] * 32
        t2_g0 = [True] * 4 + [False] * 12
        t2_g2 = [True] * 10 + [False] * 6
        t2_g3 = [True] * 10 + [False] * 6
        t1_g0 = [True] * 8 + [False] * 8
        t1_g1 = [True] * 13 + [False] * 3
        t1_g3 = [True] * 12 + [False] * 4
        ood = [True] * 6 + [False] * 10
        chat = [True] * 45 + [False] * 19
        ret = [True] * 45 + [False] * 3

        arms = ("G0_raw", "G1", "G2", "G3", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
        dec, det = g3s.evaluate_g3_confirm_gate(
            arm_tier3_ok={
                "G0_raw": base_fail,
                "G1": g1_low,
                "G2": g2_mid,
                "G3": g3_win,
                "frozen_G0": g1_low,
                "placebo_wrong_route": base_fail,
                "placebo_shuffled": g2_mid,
            },
            arm_tier2_ok={"G0_raw": t2_g0, "G2": t2_g2, "G3": t2_g3},
            arm_tier1_ok={"G0_raw": t1_g0, "G1": t1_g1, "G3": t1_g3},
            arm_ood_ok={"G0_raw": ood, "G3": ood},
            g0_chat_ok=chat,
            g3_chat_ok=chat,
            g0_ret_ok=ret,
            g3_ret_ok=ret,
            arm_trunc_rates={a: 0.0 for a in arms},
            arm_think_hits={a: 0 for a in arms},
            in_family_routed_rate=1.0,
            g3_admitted_clusters=[0, 1, 3],
            g3_strictly_upgraded_clusters=[0, 1, 3],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec, "PROMOTE")
        self.assertTrue(det["all_6_contrasts_pass"])
        self.assertTrue(det["tier2_retention_check"]["pass"])
        self.assertTrue(det["tier1_retention_check"]["pass"])

        # Fail-closed when G3 forgets Tier-2 (3 losses vs G2)
        t2_g3_bad = [True] * 7 + [False] * 9
        dec_bad, det_bad = g3s.evaluate_g3_confirm_gate(
            arm_tier3_ok={
                "G0_raw": base_fail,
                "G1": g1_low,
                "G2": g2_mid,
                "G3": g3_win,
                "frozen_G0": g1_low,
                "placebo_wrong_route": base_fail,
                "placebo_shuffled": g2_mid,
            },
            arm_tier2_ok={"G0_raw": t2_g0, "G2": t2_g2, "G3": t2_g3_bad},
            arm_tier1_ok={"G0_raw": t1_g0, "G1": t1_g1, "G3": t1_g3},
            arm_ood_ok={"G0_raw": ood, "G3": ood},
            g0_chat_ok=chat,
            g3_chat_ok=chat,
            g0_ret_ok=ret,
            g3_ret_ok=ret,
            arm_trunc_rates={a: 0.0 for a in arms},
            arm_think_hits={a: 0 for a in arms},
            in_family_routed_rate=1.0,
            g3_admitted_clusters=[0, 1, 3],
            g3_strictly_upgraded_clusters=[0, 1, 3],
            placebo_shuffled_exec_pass_rate=0.0,
        )
        self.assertEqual(dec_bad, "HOLD")
        self.assertFalse(det_bad["tier2_retention_check"]["pass"])

    def test_evaluate_g3_lockbox_from_envlab_receipt(self) -> None:
        arms = ("G0_raw", "G1", "G2", "G3", "frozen_G0", "placebo_wrong_route", "placebo_shuffled")
        pairs = [
            {"comparison": "G3_vs_G0_raw", "candidate_only_win": 12, "baseline_only_win": 1, "net_gains": 11, "p_one_sided": 0.0017, "stratified_exact_p_one_sided": 0.0017},
            {"comparison": "G3_vs_G1", "candidate_only_win": 10, "baseline_only_win": 2, "net_gains": 8, "p_one_sided": 0.019, "stratified_exact_p_one_sided": 0.019},
            {"comparison": "G3_vs_G2", "candidate_only_win": 8, "baseline_only_win": 2, "net_gains": 6, "p_one_sided": 0.054, "stratified_exact_p_one_sided": 0.054},
            {"comparison": "G3_vs_frozen_G0", "candidate_only_win": 10, "baseline_only_win": 1, "net_gains": 9, "p_one_sided": 0.0058, "stratified_exact_p_one_sided": 0.0058},
            {"comparison": "G3_vs_placebo_wrong_route", "candidate_only_win": 14, "baseline_only_win": 1, "net_gains": 13, "p_one_sided": 0.0004, "stratified_exact_p_one_sided": 0.0004},
            {"comparison": "G3_vs_placebo_shuffled", "candidate_only_win": 9, "baseline_only_win": 3, "net_gains": 6, "p_one_sided": 0.073, "stratified_exact_p_one_sided": 0.073},
        ]
        verdict, summary = g3s.evaluate_g3_lockbox_from_envlab_receipt(
            {"aggregate_verdict": {"all_paired_comparisons": pairs}, "second_replay_refused": True},
            arm_trunc_rates={a: 0.0 for a in arms},
            arm_think_hits={a: 0 for a in arms},
        )
        self.assertEqual(verdict, "WEIGHT_RSI_G3_CONFIRMED")
        self.assertTrue(summary["frozen_pass"])
        self.assertTrue(summary["g2_strict_gain"])

        verdict_nr, _ = g3s.evaluate_g3_lockbox_from_envlab_receipt(
            {"aggregate_verdict": {"all_paired_comparisons": pairs}, "second_replay_refused": False},
            arm_trunc_rates={a: 0.0 for a in arms},
            arm_think_hits={a: 0 for a in arms},
        )
        self.assertEqual(verdict_nr, "HOLD_LOCKBOX")

        with self.assertRaisesRegex(rsr.RoutedSkillError, "E_LOCKBOX_MISSING_CONTRAST"):
            g3s.evaluate_g3_lockbox_from_envlab_receipt(
                {"aggregate_verdict": {"all_paired_comparisons": pairs[:-1]}, "second_replay_refused": True},
                arm_trunc_rates={a: 0.0 for a in arms},
                arm_think_hits={a: 0 for a in arms},
            )

    def test_prepare_corpus_reloads_and_verifies_v32_parent(self) -> None:
        v32_ws = REPO_ROOT / "data" / "evidence" / "routed_skill_rsi_v32"
        if not (v32_ws / "blind_lockbox_receipt.json").is_file():
            self.skipTest("v32 evidence workspace not present locally")
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws_v33"
            rc = g3s.main(
                [
                    "prepare-corpus",
                    "--ws-dir",
                    str(ws),
                    "--parent-ws",
                    str(v32_ws),
                    "--base-seed",
                    "2027020100",
                    "--g3-per-family",
                    "2",
                    "--cg3-per-family",
                    "2",
                    "--eval-t3-per-family",
                    "2",
                    "--eval-t2-per-family",
                    "2",
                    "--eval-t1-per-family",
                    "2",
                    "--hot-lora-parent",
                    "--same-server-baseline",
                    "--skip-remote-parent-check",
                ]
            )
            self.assertEqual(rc, 0)
            pm = json.loads((ws / "parent_v32_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(pm["parent_lockbox_verdict"], "WEIGHT_RSI_CONFIRMED")
            self.assertEqual(pm["r2_admitted_clusters"], [0, 1, 3])
            self.assertTrue((ws / "parent_skillbank" / "g2" / "router.json").is_file())
            self.assertTrue((ws / "dev_search_g3_manifest.jsonl").is_file())
            self.assertTrue((ws / "eval_confirm_manifest.jsonl").is_file())
            cfg = json.loads((ws / "run_config.json").read_text(encoding="utf-8"))
            # Must auto-exclude all v1..v32 + parent_ws manifests
            self.assertGreaterEqual(len(cfg["prior_manifests"]), 30)

    def test_sync_adapters_skip_if_dst_matches_avoids_destructive_overwrite(self) -> None:
        pipe_calls: list[str] = []
        fake_sha = "a" * 64
        fake_out = "\n".join(f"{fake_sha}  {f}" for f in vhl.REQUIRED_ADAPTER_FILES)

        def _fake_ssh(host: str, cmd: str, timeout: int) -> str:
            return fake_out

        def _fake_pipe(src: str, dst: str, adir: str, files: tuple[str, ...], timeout: int) -> None:
            pipe_calls.append(adir)

        rcpt = vhl.sync_adapters_between_hosts(
            {"g2_c0": "/workspace/nemotron-rsi-work/routed_skill_v32/adapters/g2/g2_c0"},
            src_host="gb10-node-2",
            dst_host="gb10-node-1",
            ssh_fn=_fake_ssh,
            pipe_fn=_fake_pipe,
            skip_if_dst_matches=True,
        )
        self.assertEqual(pipe_calls, [])
        self.assertEqual(rcpt["skipped_matching"], ["g2_c0"])
        self.assertTrue(rcpt["sha256_all_verified"])

    def test_full_preregistered_seed_2027020100_builds_fast_with_odd_mod_m(self) -> None:
        corpus = t3.build_routed_skill_g3_corpus(
            base_seed=2027020100,
            prior_manifests=_all_prior_manifests(),
            g3_per_family=12,
            cg3_per_family=4,
            eval_t3_per_family=8,
            eval_t2_per_family=3,
            eval_t1_per_family=3,
        )
        self.assertEqual(len(corpus.dev_search_g3), 48)
        self.assertEqual(len(corpus.eval_tier3), 32)
        self.assertEqual(len(corpus.eval_tier2), 12)
        self.assertEqual(len(corpus.eval_tier1), 12)

    def test_target_tier_t4_corpus_and_v32_router_alignment(self) -> None:
        corpus = t3.build_routed_skill_g3_corpus(
            base_seed=2027040100,
            prior_manifests=_all_prior_manifests(),
            target_tier="t4",
            g3_per_family=2,
            cg3_per_family=2,
            eval_t3_per_family=2,
            eval_t2_per_family=2,
            eval_t1_per_family=2,
        )
        self.assertEqual(len(corpus.dev_search_g3), 8)
        self.assertEqual(len(corpus.eval_tier3), 8)
        for task in corpus.dev_search_g3 + corpus.eval_tier3:
            self.assertEqual(task.tier, 4)
            self.assertTrue(task.family.startswith("rs69_t4_"))
            self.assertTrue(sst.verify_python_solution(task.reference_code, fn_name=task.fn_name, test_cases=task.test_cases).ok)
            self.assertFalse(sst.verify_python_solution(task.stub_code, fn_name=task.fn_name, test_cases=task.test_cases).ok)

        v32_router_path = REPO_ROOT / "data" / "evidence" / "routed_skill_rsi_v32" / "skillbank_g2" / "router.json"
        if v32_router_path.is_file():
            r2 = rsr.UnsupervisedSkillRouter.load(v32_router_path)
            expected_cid = {
                "rs69_t4_bitpack_sbox_cbc": 0,
                "rs69_t4_parity_heat_cooldown": 1,
                "rs69_t4_sliding_quadphase_budget": 2,
                "rs69_t4_dp_mod_skip_quad": 3,
            }
            for task in corpus.dev_search_g3 + corpus.eval_tier3:
                dec = r2.route(task.format_prompt(), ignore_admitted_filter=True)
                self.assertEqual(dec.cluster_id, expected_cid[task.family])

        with self.assertRaises(ValueError):
            t3.build_routed_skill_g3_corpus(target_tier="t99")

    def test_plan_stage_c_cluster_data_pos_all_solved_arm_c_symmetry(self) -> None:
        g3_fixes = [{"id": f"gf_{i}"} for i in range(2)]
        g3_t0 = [{"id": f"gt_{i}"} for i in range(4)]
        fr_fixes = [{"id": f"ff_{i}"} for i in range(2)]
        fr_t0 = [{"id": f"ft_{i}"} for i in range(1)]
        t2_pool = [{"id": f"t2_{i}"} for i in range(10)]
        t1_pool = [{"id": f"t1_{i}"} for i in range(10)]

        g3_sft, g3_rep, fr_sft, fr_rep, fr_elig = g3s.plan_stage_c_cluster_data(
            g3_fixes=g3_fixes,
            g3_turn0=g3_t0,
            fr_fixes=fr_fixes,
            fr_turn0=fr_t0,
            t2_pool=t2_pool,
            t1_pool=t1_pool,
            replay_t2_ratio=1,
            replay_t1_ratio=1,
            pos_all_solved=True,
        )
        self.assertEqual(len(g3_sft), 6)
        self.assertEqual(len(g3_rep), 6)  # capped to max(4, len(pos))
        self.assertEqual([r["id"] for r in g3_rep[:4]], ["t2_0", "t1_0", "t2_1", "t1_1"])
        self.assertEqual(len(fr_sft), 3)
        self.assertEqual(len(fr_rep), 4)  # max(4, 3) = 4
        self.assertTrue(fr_elig)

        # Below 3 total solves -> frozen_G0 not eligible under pos_all_solved=True (exact parity with G3!)
        _, _, _, _, fr_elig_low = g3s.plan_stage_c_cluster_data(
            g3_fixes=g3_fixes,
            g3_turn0=g3_t0,
            fr_fixes=[{"id": "ff_0"}],
            fr_turn0=[{"id": "ft_0"}],
            t2_pool=t2_pool,
            t1_pool=t1_pool,
            replay_t2_ratio=1,
            replay_t1_ratio=1,
            pos_all_solved=True,
        )
        self.assertFalse(fr_elig_low)

    def test_lockbox_reserve_scales_proportionally_with_cohorts(self) -> None:
        self.assertEqual(g3s.lockbox_reserve_secs_for_cohorts(8), 2500.0)
        self.assertEqual(g3s.lockbox_reserve_secs_for_cohorts(6), 1875.0)
        self.assertEqual(g3s.lockbox_reserve_secs_for_cohorts(4), 1250.0)
        with self.assertRaises(ValueError):
            g3s.lockbox_reserve_secs_for_cohorts(0)


if __name__ == "__main__":
    unittest.main()
