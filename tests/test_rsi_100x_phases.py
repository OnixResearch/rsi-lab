"""Verification suite for the 100x RSI Phase A + Phase B + Phase C upgrades.

Covers:
  - Phase A1: Zero-teacher contrastive pair mining, diagnostic repair SFT extraction,
    fail-closed non-DEV split guard, ORPO margin loss monotonicity, and placebo inversion.
  - Phase A2: Compositional G1/G2 Noble skill library hints (single-pass safe) and
    similarity-weighted 2-parent hierarchical LoRA warm-start blending.
  - Phase B1 + C2: Verified content-addressed step cache (`VerifiedCaStepCache`) atomic
    write-once semantics and fail-closed tamper rejection.
  - Phase B2 + C1: DEV-only hard-miss meta-bench curation, `K=4` multi-axis evolutionary
    directives, and 12-attempt proposer yield circuit-breaker.
  - Phase C3: Strict `lattice lint --strict` pass on upgraded `iroh-colab-frontier-feeder.ncl`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import ca_step_cache as csc
import compositional_skill_lib as csl
import contrastive_pair_miner as cpm
import meta_tournament_bench as mtb
import routed_skill_router as rsr


class TestRsi100xPhases(unittest.TestCase):
    def test_phase_a1_contrastive_miner_orpo_and_dev_only_guard(self) -> None:
        code_bad_syn = "pub fn f(x: u64) -> i64 { let a: u64 = x.wrapping_xor(1u64); a as i64 }"
        code_bad_ret = "pub fn f(x: u64) -> i64 { let mut acc: u64 = 1u64; acc.wrapping_add(x) as i64 }"
        code_win = "pub fn f(x: u64) -> i64 { let mut acc: u64 = 17u64; acc.wrapping_mul(31u64).wrapping_add(x) as i64 }"
        traces = [
            {
                "task_id": "dev_t1",
                "domain": "ct_crypto_fold",
                "split": "dev",
                "prompt": "Implement `f(x: u64) -> i64`.",
                "attempts": [
                    {"turn": 0, "passed": False, "code": code_bad_syn, "error_code": "E_STATIC_SYNTAX", "error_detail": "bad op"},
                    {"turn": 1, "passed": False, "code": code_bad_ret, "error_code": "E_EVAL_WRONG_RETURN", "error_detail": "got 2 expected 528"},
                    {"turn": 2, "passed": True, "code": code_win, "error_code": "", "error_detail": ""},
                ],
            }
        ]
        pairs, diag_rows, summary = cpm.mine_contrastive_pairs_and_repair_sft(traces, max_pairs_per_task=2, max_diag_sft_per_task=1)
        self.assertEqual(summary["teacher_calls"], 0)
        self.assertEqual(len(pairs), 2)
        # Highest-signal semantic error (`E_EVAL_WRONG_RETURN`) MUST rank first
        self.assertEqual(pairs[0].error_code, "E_EVAL_WRONG_RETURN")
        self.assertEqual(pairs[0].chosen, code_win)
        self.assertEqual(pairs[0].rejected, code_bad_ret)
        self.assertEqual(len(diag_rows), 1)
        self.assertIn("E_EVAL_WRONG_RETURN", diag_rows[0].prompt)

        # Fail-closed guard against non-DEV splits (explicit, substring, AND omitted split!)
        for bad_trace in (
            {"task_id": "eval_t1", "split": "eval", "prompt": "p", "attempts": []},
            {"task_id": "ef_t1", "split": "eval_frontier", "prompt": "p", "attempts": []},
            {"task_id": "omitted_t1", "prompt": "p", "attempts": []},
            {"task_id": "sp_ep38_eval_001", "split": "dev", "prompt": "p", "attempts": []},
        ):
            with self.assertRaises(cpm.ContrastiveMinerError) as ctx:
                cpm.mine_contrastive_pairs_and_repair_sft([bad_trace])
            self.assertEqual(ctx.exception.code, "E_CONTRASTIVE_NON_DEV_FORBIDDEN")

        # ORPO margin loss monotonicity
        loss_good = cpm.compute_orpo_margin_loss_pure(-0.5, -2.5, beta=0.15)
        loss_bad = cpm.compute_orpo_margin_loss_pure(-2.5, -0.5, beta=0.15)
        self.assertLess(loss_good, loss_bad)

        # Deranged contrastive placebo strictly inverts chosen/rejected
        pl = cpm.build_deranged_contrastive_placebo(pairs, seed=42)
        self.assertEqual(len(pl), len(pairs))
        for p in pl:
            self.assertTrue(p.error_code.startswith("PLACEBO_INV_"))
            self.assertEqual(p.rejected, code_win)

    def test_phase_a2_compositional_library_and_hierarchical_warmstart(self) -> None:
        idx = csl.skill_library_index()
        self.assertGreaterEqual(len(idx), 6)
        for dom in csl.DOMAIN_COMPOSITION_RECIPES:
            hint = csl.build_compositional_library_hint(dom, epoch_idx=40, kamacite_nssa_available=True)
            self.assertIn("SINGLE-PASS ONLY", hint)
            self.assertIn("NEVER `while`/`loop`", hint)
            self.assertNotIn("2-pass", hint)

        # 2-slot prior router: slot 0 = ct/mask/key (`g1_c1`), slot 1 = tlv/frame/checksum (`g2_c2`)
        router = rsr.UnsupervisedSkillRouter(
            k=2,
            idf={"ct": 2.0, "mask": 2.0, "key": 2.0, "tlv": 2.0, "frame": 2.0, "checksum": 2.0, "dsp": 2.0},
            centroids=[
                {"ct": 0.577, "mask": 0.577, "key": 0.577},
                {"tlv": 0.577, "frame": 0.577, "checksum": 0.577},
            ],
            threshold_tau=0.25,
            adapter_names={0: "g1_c1", 1: "g2_c2"},
        )
        avail = {"g1_c1": "/rem/g1_c1", "g2_c2": "/rem/g2_c2"}

        # Compositional prompt spanning BOTH `ct/mask/key` AND `tlv/frame/checksum` -> hierarchical_blend!
        comp_rows = [{"task_id": "c1", "prompt": "ct mask key tlv frame checksum"}]
        plan = csl.plan_hierarchical_warmstart_blend(
            comp_rows,
            exp_router=router,
            prior_k=2,
            parent_adapter_names={0: "g1_c1", 1: "g2_c2"},
            avail_map=avail,
            raw_prompt_by_tid={"c1": "ct mask key tlv frame checksum"},
            min_cos=0.20,
            second_min_cos=0.25,
            max_parents=2,
        )
        self.assertEqual(plan.mode, "hierarchical_blend")
        self.assertEqual(len(plan.parents), 2)
        self.assertAlmostEqual(sum(p[2] for p in plan.parents), 1.0, places=5)

        # Single-domain prompt -> single_parent
        single_plan = csl.plan_hierarchical_warmstart_blend(
            [{"task_id": "s1", "prompt": "tlv frame checksum"}],
            exp_router=router,
            prior_k=2,
            parent_adapter_names={0: "g1_c1", 1: "g2_c2"},
            avail_map=avail,
            raw_prompt_by_tid={"s1": "tlv frame checksum"},
        )
        self.assertEqual(single_plan.mode, "single_parent")
        self.assertEqual(single_plan.parents[0][0], "g2_c2")

        # Orthogonal domain -> cold_g0
        cold_plan = csl.plan_hierarchical_warmstart_blend(
            [{"task_id": "o1", "prompt": "dsp"}],
            exp_router=router,
            prior_k=2,
            parent_adapter_names={0: "g1_c1", 1: "g2_c2"},
            avail_map=avail,
            raw_prompt_by_tid={"o1": "dsp"},
        )
        self.assertEqual(cold_plan.mode, "cold_g0")
        self.assertEqual(cold_plan.parents, ())

    def test_phase_b1_c2_verified_ca_step_cache_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ca-step-cache-") as td:
            cache = csc.VerifiedCaStepCache(td)
            key = csc.canonical_eval_cache_key(
                model_id="nemotron-3.5",
                adapter_id="meta_parent:de1d",
                adapter_sha256="a" * 64,
                task_id="t01",
                prompt_text="Implement noble kernel",
                decode_cap=8192,
                temperature=0.0,
                seed=42,
            )
            self.assertIsNone(cache.get(key))
            self.assertTrue(cache.put(key, {"solved": True, "elapsed_secs": 12.5}))
            # Write-once idempotent: second put returns False without overwriting
            self.assertFalse(cache.put(key, {"solved": False, "elapsed_secs": 0.1}))
            hit = cache.get(key)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit["solved"])
            self.assertAlmostEqual(cache.stats.saved_gpu_secs, 12.5, places=2)

            # Tamper with 1 byte on disk -> MUST fail closed (return None, increment tamper_rejects)!
            ep = Path(td) / key[:2] / f"{key}.json"
            doc = json.loads(ep.read_text(encoding="utf-8"))
            doc["value"]["solved"] = False
            ep.write_text(json.dumps(doc), encoding="utf-8")
            self.assertIsNone(cache.get(key))
            self.assertEqual(cache.stats.tamper_rejects, 1)

            # Single-use blind lockbox split MUST fail closed!
            with self.assertRaises(ValueError):
                csc.canonical_eval_cache_key(
                    model_id="nemotron-3.5",
                    adapter_id="g3",
                    adapter_sha256="b" * 64,
                    task_id="lb01",
                    prompt_text="p",
                    decode_cap=8192,
                    temperature=0.0,
                    seed=1,
                    split="t3_lockbox",
                )

    def test_phase_b2_c1_meta_bench_multi_axis_and_circuit_breaker(self) -> None:
        directives = mtb.build_multi_axis_meta_directives(
            k=4,
            mneme_brief={"albi_rules": ["r1"], "voi_top_action": "compositional_tier3", "recent_dev_repair_yield": "30 vs 30"},
            epoch_idx=40,
        )
        self.assertEqual(len(directives), 4)
        self.assertEqual(len({d.axis_id for d in directives}), 4)
        self.assertIn("ALBI_rules=1", directives[0].mneme_context)

        # Proposer yield circuit-breaker: ep37 profile (1/12) trips, healthy (5/12) stays armed
        self.assertFalse(mtb.should_trip_proposer_circuit_breaker(attempts_done=6, verified_count=1))
        self.assertTrue(mtb.should_trip_proposer_circuit_breaker(attempts_done=12, verified_count=2))
        self.assertFalse(mtb.should_trip_proposer_circuit_breaker(attempts_done=12, verified_count=5))

        # DEV-only hard-miss meta-bench curation (never reads eval/val/lockbox!)
        with tempfile.TemporaryDirectory(prefix="meta-bench-") as td:
            ep1 = Path(td) / "meta_epoch_035"
            ep2 = Path(td) / "meta_epoch_036"
            ep1.mkdir()
            ep2.mkdir()
            (ep1 / "frontier_dev.jsonl").write_text(
                "\n".join(json.dumps({"task_id": f"e35_{i}", "modality": "noble_v3", "domain": "ct_crypto_fold", "prompt": f"p35_{i}"}) for i in range(6)) + "\n",
                encoding="utf-8",
            )
            (ep2 / "frontier_dev.jsonl").write_text(
                "\n".join(json.dumps({"task_id": f"e36_{i}", "modality": "noble_v3", "domain": "wire_frame_codec", "prompt": f"p36_{i}"}) for i in range(6)) + "\n",
                encoding="utf-8",
            )
            tasks, manifest = mtb.curate_dev_hard_miss_bench([ep1, ep2], max_tasks=24, max_per_epoch=4)
            self.assertEqual(len(tasks), 8)
            self.assertEqual(manifest["source_split"], "DEV_ONLY")
            self.assertEqual(manifest["val_eval_lockbox_overlap"], 0)

            # Forbidden eval/lockbox directory path MUST fail closed!
            bad_dir = Path(td) / "eval_holdout_pool"
            bad_dir.mkdir()
            (bad_dir / "frontier_dev.jsonl").write_text('{"task_id":"x","modality":"noble_v3","prompt":"p"}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                mtb.curate_dev_hard_miss_bench([bad_dir])

    def test_phase_c3_colab_feeder_dag_passes_strict_lint(self) -> None:
        lattice_bin = str(Path.home() / ".local" / "bin" / "lattice")
        if not Path(lattice_bin).is_file():
            lattice_bin = shutil.which("lattice") or ""
        if not lattice_bin:
            self.skipTest("lattice binary not found")
        cp = subprocess.run(
            [lattice_bin, "lint", "--strict", str(REPO_ROOT / "workflows" / "iroh-colab-frontier-feeder.ncl")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cp.returncode, 0, msg=f"iroh-colab-frontier-feeder lint failed:\n{cp.stdout}\n{cp.stderr}")

    def test_spec_echo_and_formula_clarity_guards(self) -> None:
        import open_ended_frontier as oef

        code = (
            "/// @pre readable_const 0 32\n"
            "/// @pre arg_bounds 1 0 32\n"
            "pub fn noble_ep43_ct_01(buf: &[u8], len: u64) -> i64 {\n"
            "    let P_A: u64 = 19u64;\n"
            "    let P_B: u64 = 7u64;\n"
            "    let mut acc: u64 = P_B;\n"
            "    for i in 0u64..len {\n"
            "        acc = acc.wrapping_mul(P_A).wrapping_add(buf[i & 31u64] as u64);\n"
            "    }\n"
            "    acc as i64\n"
            "}\n"
        )
        # 1. Echoing example_mix fails closed
        raw_echo = f"SPEC:\nLike `example_mix`, fold bytes with P_A and P_B via acc = acc.wrapping_mul(P_A).\n```rust\n{code}```\n"
        prop, err = oef.parse_noble_proposal(raw_echo, domain="ct_crypto_fold", seed=1)
        self.assertIsNone(prop)
        self.assertEqual(err, "E_PROP_SPEC_PROMPT_ECHO")

        # 2. Missing P_B in SPEC fails closed
        raw_missing_param = f"SPEC:\nFold len bytes from buf using P_A via acc = acc.wrapping_mul(P_A) + byte across 0..len.\n```rust\n{code}```\n"
        prop, err = oef.parse_noble_proposal(raw_missing_param, domain="ct_crypto_fold", seed=1)
        self.assertIsNone(prop)
        self.assertEqual(err, "E_PROP_SPEC_MISSING_PARAMS")

        # 3. Vague prose with no formula fails closed
        raw_vague = f"SPEC:\nCombine P_A and P_B across all bytes of buf to compute a rolling checksum digest for authentication.\n```rust\n{code}```\n"
        prop, err = oef.parse_noble_proposal(raw_vague, domain="ct_crypto_fold", seed=1)
        self.assertIsNone(prop)
        self.assertEqual(err, "E_PROP_SPEC_MISSING_FORMULA")

        # 4. Crisp spec with P_A, P_B, and explicit formula passes cleanly
        raw_ok = f"SPEC:\nInit acc = P_B; for i in 0..len update acc = acc.wrapping_mul(P_A).wrapping_add(buf[i & 31]). Return acc as i64.\n```rust\n{code}```\n"
        prop, err = oef.parse_noble_proposal(raw_ok, domain="ct_crypto_fold", seed=1)
        self.assertIsNotNone(prop, msg=err)
        self.assertEqual(err, "OK")


if __name__ == "__main__":
    unittest.main()
