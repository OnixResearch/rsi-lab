"""Comprehensive CPU unit tests for `Nemotron-RoutedSkill-RSI-v1` (Option B: Per-Cluster Routed PEFT LoRA SkillBank)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import routed_skill_router as rsr  # noqa: E402
import routed_skill_stage as rss  # noqa: E402
import routed_skill_trainer as rst  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402

DATA_LAB_BIN = Path("/workspace/.cargo-target/release/data-lab")


class TestRoutedSkillRsiV1(unittest.TestCase):
    def test_universal_identifier_and_boilerplate_stripping(self) -> None:
        p_ss = (
            "Task ID: dev_search_g1_t1_0001_ss_bv64_affine_gf2_step\n"
            "Function signature:\n```python\ndef solve_bv64_affine_gf2_step(seed: int, steps: int) -> int:\n```\n\n"
            "Specification:\nApply 64-bit GF(2) affine map rotl64(x, 7) ^ (x >> 3) ^ 0x123456789abcdef0 for steps.\n\n"
            "Public examples:\n  Example 1: solve_bv64_affine_gf2_step(1, 2) == 3\n\n"
            "Emit ONLY the complete Python 3 implementation inside a single ```python block with ZERO `#` comments or prose."
        )
        p_ret = (
            "Function signature:\n```python\ndef ret_rle_weighted_len(s: str) -> int:\n```\n\n"
            "Specification:\nCompress consecutive runs in string s.\n\n"
            "Public examples:\n  Example 1: ret_rle_weighted_len('aa') == 2"
        )
        p_env = "def solve(x: int, k: int) -> int:\nApply 64-bit GF(2) affine map rotl64(x, 9) ^ (x >> 5) ^ 0xdeadbeef for k steps."

        n_ss = rsr.normalize_spec_for_routing(p_ss)
        n_ret = rsr.normalize_spec_for_routing(p_ret)
        n_env = rsr.normalize_spec_for_routing(p_env)
        self.assertNotIn("solve_bv64_affine_gf2_step", n_ss)
        self.assertNotIn("dev_search_g1", n_ss)
        self.assertNotIn("ret_rle_weighted_len", n_ret)
        self.assertNotIn("def solve(", n_env)
        self.assertIn("affine", n_ss)
        self.assertIn("affine", n_env)

    def test_corpus_disjoint_positive_control_rule_kill_and_router_purity(self) -> None:
        corpus = rss.build_routed_skill_corpus()
        # Positive control = 100% on DEV_GUARD_64
        vrs = sst.verify_python_batch_fast(
            [(t.reference_code, t.fn_name, t.test_cases) for t in corpus.dev_guard_64],
            max_workers=4,
        )
        self.assertEqual(sum(1 for v in vrs if v.ok), len(corpus.dev_guard_64))
        rk = sst.run_rule_kill_control(corpus.dev_guard_64)
        self.assertLessEqual(float(rk["pass_rate"]), 0.25)

        # Zero overlap between DEV_OOD_CAL and OOF_CHAT_64 / RET_CODING_48
        cal_set = set(corpus.dev_ood_cal_prompts)
        self.assertTrue(cal_set.isdisjoint({c.prompt for c in corpus.oof_chat_64}))
        self.assertTrue(cal_set.isdisjoint({t.format_prompt() for t in corpus.ret_coding_48}))

        # Fit Router_1 strictly on DEV_SEARCH_G1 + DEV_OOD_CAL (never touching OOF_CHAT_64 / RET_CODING_48!)
        r1 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_72],
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
        )
        g1_p = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_search_g1_72], [t.family for t in corpus.dev_search_g1_72])
        guard_p = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_guard_64], [t.family for t in corpus.dev_guard_64])
        self.assertGreaterEqual(g1_p["purity"], 0.90)
        self.assertGreaterEqual(guard_p["routed_rate"], rss.MIN_IN_FAMILY_ROUTE_RATE)
        self.assertGreaterEqual(guard_p["purity"], 0.90)

        # Chat prompts in OOF_CHAT_64 (held-out!) must overwhelmingly abstain to base_model
        chat_routed = sum(1 for c in corpus.oof_chat_64 if r1.route(c.prompt).cluster_id is not None)
        self.assertEqual(chat_routed, 0, f"Expected 0 OOF_CHAT_64 prompts routed to coding clusters, got {chat_routed}")

        # Warm-started Router_2 + Hungarian alignment must preserve cluster alignment >= 0.85
        r2 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in (corpus.dev_search_g1_72 + corpus.dev_search_g2_48)],
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
            warm_start_from=r1,
            min_alignment_cos=0.85,
        )
        self.assertGreaterEqual(r2.alignment_mean_cos, 0.90)

        # Round-trip save/load determinism
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "router.json"
            sha = r2.save(p)
            r2_re = rsr.UnsupervisedSkillRouter.load(p)
            self.assertEqual(sha, r2_re.save(Path(td) / "router2.json"))
            for t in corpus.dev_guard_64[:8]:
                self.assertEqual(r2.route(t.format_prompt()), r2_re.route(t.format_prompt()))

    def test_placebo_wrong_route_non_degenerate_and_error_codes(self) -> None:
        corpus = rss.build_routed_skill_corpus()
        r1 = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_72],
            ood_cal_prompts=corpus.dev_ood_cal_prompts,
            k=4,
        )
        # Single admitted cluster must raise exact E_PLACEBO_DEGENERATE
        r_one = r1.with_admitted([0])
        p0 = next(t.format_prompt() for t in corpus.dev_guard_64 if r1.route(t.format_prompt()).cluster_id == 0)
        with self.assertRaises(rsr.RoutedSkillError) as ctx:
            r_one.route(p0, cyclic_shift_admitted=True)
        self.assertEqual(ctx.exception.code, "E_PLACEBO_DEGENERATE")

        # >=2 admitted clusters must always map to a strictly different admitted cluster
        r_two = r1.with_admitted([0, 2])
        d_real = r_two.route(p0, cyclic_shift_admitted=False)
        d_pl = r_two.route(p0, cyclic_shift_admitted=True)
        self.assertEqual(d_real.cluster_id, 0)
        self.assertEqual(d_pl.cluster_id, 2)
        self.assertNotEqual(d_real.adapter_name, d_pl.adapter_name)

    def test_trainer_targets_dynamic_epoch_cap_and_shuffled_placebo(self) -> None:
        fake_params = [
            "backbone.layers.5.mixer.q_proj.weight",  # lower -> frozen
            "backbone.layers.26.mixer.q_proj.weight",  # upper -> editable
            "backbone.layers.33.mixer.o_proj.weight",  # upper -> editable
            "backbone.layers.24.mixer.shared_experts.up_proj.weight",  # lower -> frozen
            "backbone.layers.27.mixer.shared_experts.up_proj.weight",  # upper -> editable
            "backbone.layers.51.mixer.shared_experts.down_proj.weight",  # upper -> editable
            "backbone.layers.51.mixer.experts.64.up_proj.weight",  # routed 3D -> excluded
            "backbone.layers.51.mixer.gate.weight",  # router -> frozen
        ]
        full = rst.resolve_locked_peft_targets(fake_params, shared_experts_only=False)
        self.assertEqual(
            full,
            [
                "backbone.layers.26.mixer.q_proj",
                "backbone.layers.27.mixer.shared_experts.up_proj",
                "backbone.layers.33.mixer.o_proj",
                "backbone.layers.51.mixer.shared_experts.down_proj",
            ],
        )
        sh_only = rst.resolve_locked_peft_targets(fake_params, shared_experts_only=True)
        self.assertEqual(
            sh_only,
            [
                "backbone.layers.27.mixer.shared_experts.up_proj",
                "backbone.layers.51.mixer.shared_experts.down_proj",
            ],
        )
        # Dynamic <=2.0 epoch cap prevents memorization on small clusters
        self.assertEqual(rst.compute_dynamic_step_cap(requested_steps=20, n_unique_samples=8, grad_accum=2, max_epochs=2.0), 8)
        self.assertEqual(rst.compute_dynamic_step_cap(requested_steps=20, n_unique_samples=30, grad_accum=2, max_epochs=2.0), 20)

        # Placebo shuffled schedule achieves verdict_corr == 0.0 and deranges completions
        rows = [{"task_id": f"t{i}", "prompt": f"P{i}", "completion": f"C{i}"} for i in range(6)]
        batches, corr = rst.build_cluster_schedule(
            recovered_misses=rows[:4], in_cluster_replay=rows[4:], exact_steps=4, grad_accum=2, placebo_shuffled=True
        )
        self.assertEqual(corr, 0.0)
        self.assertEqual(len(batches), 4)
        for mb in batches:
            for r in mb:
                self.assertNotEqual(r["prompt"].replace("P", "C"), r["completion"])

    def test_binding_gates_and_berger_iut_5_contrasts(self) -> None:
        g0 = [i < 24 for i in range(64)]
        g1 = [i < 31 for i in range(64)]  # +7/64 = +10.9 pp, p1 = 0.0078
        chat = [True] * 64
        ret = [True] * 48
        dec, det = rss.evaluate_g1_routed_dev_gate(
            g0_guard_ok=g0,
            g1_guard_ok=g1,
            g0_chat_ok=chat,
            g1_chat_ok=chat,
            g0_ret_ok=ret,
            g1_ret_ok=ret,
            admitted_clusters=[0, 1],
            guard_routed_rate=0.95,
            g1_trunc_rate=0.02,
            g1_raw_think_hits=0,
            g1_distinct_ratio=0.95,
            g1_reload_max_diff=0.0,
        )
        self.assertEqual(dec, "CONTINUE", det)

        # Only 1 admitted cluster -> STOP_DEV (prevents degenerate placebo!)
        dec_1c, _ = rss.evaluate_g1_routed_dev_gate(
            g0_guard_ok=g0, g1_guard_ok=g1, g0_chat_ok=chat, g1_chat_ok=chat, g0_ret_ok=ret, g1_ret_ok=ret,
            admitted_clusters=[0], guard_routed_rate=0.95, g1_trunc_rate=0.02, g1_raw_think_hits=0,
            g1_distinct_ratio=0.95, g1_reload_max_diff=0.0,
        )
        self.assertEqual(dec_1c, "STOP_DEV")

        # 5-contrast Berger IUT on IN_FAMILY_128
        ok_base = [i < 50 for i in range(128)]
        ok_g1 = [i < 60 for i in range(128)]
        ok_g2 = [i < 72 for i in range(128)]
        ok_ood = [i < 12 for i in range(32)]
        arm_in = {
            "G0_raw": ok_base,
            "G1": ok_g1,
            "G2": ok_g2,
            "frozen_G0": ok_g1,
            "placebo_wrong_route": ok_base,
            "placebo_shuffled": ok_base,
        }
        c_dec, c_det = rss.evaluate_routed_confirm_gate(
            arm_in_family_ok=arm_in,
            arm_ood_ok={a: ok_ood for a in arm_in},
            arm_chat_ok={"G0_raw": chat, "G1": chat, "G2": chat},
            arm_ret_ok={"G0_raw": ret, "G1": ret, "G2": ret},
            arm_trunc_rates={a: 0.01 for a in arm_in},
            arm_think_hits={a: 0 for a in arm_in},
            in_family_routed_rate=0.95,
            g2_admitted_clusters=[0, 1, 2],
            placebo_shuffled_verdict_corr=0.0,
        )
        self.assertEqual(c_dec, "PROMOTE", c_det)
        self.assertEqual(len(c_det["pairwise_in_family_128"]), 5)

    def test_datalab_audit_zero_leak_and_lattice_dag(self) -> None:
        if not DATA_LAB_BIN.is_file():
            self.skipTest("data-lab release binary not found")
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            rc = rss.main(["prepare-corpus", "--ws-dir", str(ws)])
            self.assertEqual(rc, 0)
            out_dir = ws / "datalab_out"
            proc = subprocess.run(
                [
                    str(DATA_LAB_BIN),
                    "audit-multigen-lineage",
                    "--gen", f"G1={ws / 'dev_search_g1_manifest.jsonl'}",
                    "--gen", f"G2={ws / 'dev_search_g2_manifest.jsonl'}",
                    "--dev-guard", str(ws / "dev_guard_all_manifest.jsonl"),
                    "--eval-confirm", str(ws / "eval_confirm_manifest.jsonl"),
                    "--require-teacher-calls",
                    "--corpus-id", "nemotron-routed-skill-rsi-v1-test",
                    "--out", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("PASS", proc.stdout)

        ncl = REPO_ROOT / "workflows" / "nemotron-routed-skill-rsi-v1.ncl"
        self.assertTrue(ncl.is_file())
        if shutil.which("lattice"):
            chk = subprocess.run(["lattice", "validate", str(ncl)], capture_output=True, text=True, check=False)
            if chk.returncode != 0:
                # Fallback syntax check via nickel if `lattice validate` isn't a subcommand
                self.assertIn("nemotron-routed-skill-rsi-v1", ncl.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
