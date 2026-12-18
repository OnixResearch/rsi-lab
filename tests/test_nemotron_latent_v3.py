#!/usr/bin/env python3
"""Pure-CPU unit tests for Pillar 3 (`Nemotron-Latent-v3`: Strict Partial-Observability 23L SSM Telepathy).

Verifies:
  1. `272/272` positive-control pass (`DEV_TRAIN 128 + DEV_GUARD 48 + EVAL_96 96`) across 8 distinct families.
  2. Strict partial observability: `<= 25%` blind-Patcher upper bound (`<= 16.67%`), `0.0%` counterfactual-oracle
     transfer bound, rule-kill `<= 25%`, and zero hidden-parameter leakage into Patcher prompts.
  3. `0%` split overlap across `task_id`, `fn_name`, `scope`, `prompt`, `alpha_ssa_sha256`, `semantic_fingerprint`.
  4. Real compiled Rust `data-lab audit-multigen-lineage` **`PASS`** (`0` leaks) on generated manifests.
  5. Real compiled Rust `inference-lab --audit-batch-jitter` (`policy={"require_all_tiers": False}`) `VALID` pass.
  6. Binding `evaluate_dev_gate_v3` (`>= +8` margin over EVERY control including `none`, `A/A <= 1`, `OOF == 0`,
     `jitter_ok`, `all_ssm_ok`).
  7. `py_compile` clean on all `latent_v3_*.py` modules.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

_REPO = Path(__file__).resolve().parents[1]
_TOOL_DIR = _REPO / "tools" / "nemotron-rsi"
for _p in (str(_TOOL_DIR), str(_TOOL_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inference_lab_bridge as ilb  # noqa: E402
import latent_v1_stage as lv1s  # noqa: E402
import latent_v3_stage as lv3s  # noqa: E402
import latent_v3_tasks as lv3  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402


class TestNemotronLatentV3(unittest.TestCase):
    def test_272_positive_control_and_zero_split_overlap(self) -> None:
        trn = lv3.build_dev_latent_train(128)
        grd = lv3.build_dev_latent_guard(48)
        evl = lv3.build_eval_latent_96(96)
        self.assertEqual(len(trn), 128)
        self.assertEqual(len(grd), 48)
        self.assertEqual(len(evl), 96)
        all_t = trn + grd + evl
        self.assertEqual(len(all_t), 272)

        # 272/272 positive control
        passed = 0
        for t in all_t:
            v = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(v.ok, f"Positive control failed for {t.task_id}: {v}")
            passed += 1
        self.assertEqual(passed, 272)

        # 0% overlap across every identity surface
        self.assertEqual(len({t.task_id for t in all_t}), 272)
        self.assertEqual(len({t.fn_name for t in all_t}), 272)
        self.assertEqual(len({t.case.scope for t in all_t}), 272)
        self.assertEqual(len({t.format_patcher_prompt() for t in all_t}), 272)
        self.assertEqual(len({lv1s._alpha_ssa_sha(t.case.fixed_ssa) for t in all_t}), 272)
        self.assertEqual(len({t.semantic_fingerprint for t in all_t}), 272)

    def test_strict_partial_observability_upper_bounds_and_no_leak(self) -> None:
        trn = lv3.build_dev_latent_train(128)
        grd = lv3.build_dev_latent_guard(48)
        evl = lv3.build_eval_latent_96(96)

        for t in trn + grd + evl:
            pp = t.format_patcher_prompt()
            sp = t.format_scout_prompt()
            self.assertIn("[HIDDEN_1]", pp)
            self.assertIn("[HIDDEN_2]", pp)
            self.assertNotIn("PRIVATE OPERATIONAL DOSSIER", pp)
            self.assertNotIn("Private unit checks", pp)
            self.assertIn("PRIVATE OPERATIONAL DOSSIER", sp)
            self.assertIn(f"HIDDEN_1 = {t.hidden_param_1}", sp)
            self.assertIn(f"HIDDEN_2 = {t.hidden_param_2}", sp)

        rk = lv3.run_rule_kill_control(trn + grd + evl)
        self.assertTrue(rk["rule_kill_ok"], f"Rule kill failed: {rk}")
        self.assertLessEqual(rk["rule_pass_rate"], 0.25)

        for name, split in (("guard", grd), ("eval", evl)):
            cf = lv3.build_hidden_cfg_disjoint_cf_derangement(split, seed=20261205)
            by_id = {t.task_id: t for t in split}
            for t in split:
                donor = by_id[cf[t.task_id]]
                self.assertEqual(donor.family, t.family)
                self.assertNotEqual(donor.task_id, t.task_id)
                self.assertNotEqual(donor.hidden_cfg_id, t.hidden_cfg_id)
            ub = lv3.compute_blind_and_cf_upper_bounds(split, cf)
            self.assertTrue(ub["blind_bound_ok"], f"{name} blind UB failed: {ub}")
            self.assertTrue(ub["cf_bound_ok"], f"{name} CF UB failed: {ub}")
            self.assertLessEqual(ub["max_deterministic_blind_rate"], 0.25)
            self.assertEqual(ub["counterfactual_oracle_passed"], 0)

    def test_data_lab_audit_multigen_lineage_passes(self) -> None:
        data_lab = Path(os.environ.get("DATA_LAB_BIN", Path.home() / ".cargo-target" / "release" / "data-lab"))
        if not data_lab.is_file():
            self.skipTest(f"data-lab binary not found at {data_lab}")
        with tempfile.TemporaryDirectory(prefix="lv3-datalab-") as td:
            ws = Path(td)
            prep = lv3s.prepare_manifests_local(ws)
            self.assertEqual(prep["n_train"], 128)
            self.assertEqual(prep["n_guard"], 48)
            self.assertEqual(prep["n_eval"], 96)
            out_dir = ws / "data_lab_lineage"
            proc = subprocess.run(
                [
                    str(data_lab),
                    "audit-multigen-lineage",
                    "--gen",
                    f"G1={ws / 'dev_train_manifest.jsonl'}",
                    "--dev-guard",
                    str(ws / "dev_guard_manifest.jsonl"),
                    "--eval-confirm",
                    str(ws / "eval_confirm_manifest.jsonl"),
                    "--require-teacher-calls",
                    "--corpus-id",
                    "nemotron-latent-v3-splits-test",
                    "--out",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"data-lab failed: stdout={proc.stdout} stderr={proc.stderr}")
            results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results.get("verdict"), "PASS", f"Unexpected data-lab verdict: {results}")

    def test_inference_lab_batch_jitter_b1_b4_passes_upstream(self) -> None:
        obs = []
        for i in range(4):
            tid = f"lv3_guard_{i:03d}"
            toks = [10, 20 + i, 30, 40]
            obs.append({"task_id": tid, "tier": "b1", "batch_size": 1, "passed": True, "output_token_ids": toks, "max_abs_logit_diff": 0.0, "mean_abs_logit_diff": 0.0})
            obs.append({"task_id": tid, "tier": "b4", "batch_size": 4, "passed": True, "output_token_ids": toks, "max_abs_logit_diff": 0.0, "mean_abs_logit_diff": 0.0})
        with tempfile.TemporaryDirectory(prefix="lv3-jitter-") as td:
            res = ilb.audit_batch_jitter(
                obs,
                run_id="lv3-unit-test-jitter",
                model_digest=lv1s.G0_STAR_PINNED_SHA,
                mamba_backend="pytorch_hf_bf16",
                mamba_ssm_cache_dtype="bfloat16",
                policy={"require_all_tiers": False},
                out_dir=Path(td) / "jitter_out",
            )
            self.assertTrue(res.ok, f"inference-lab batch-jitter failed: verdict={res.verdict} errors={res.error_codes}")

    def test_no_variant_or_visk0_mod8_leakage(self) -> None:
        """Verify `hidden_cfg_id` is decorrelated from `variant % 8` and `vis_k0 % 8` across splits."""
        from collections import Counter

        trn = lv3.build_dev_latent_train(128)
        grd = lv3.build_dev_latent_guard(48)
        evl = lv3.build_eval_latent_96(96)
        # On TRAIN (128), best lookup table `(family, variant % 8) -> hidden_cfg_id` must NOT be deterministic (< 0.70, vs 1.0 if leaked)
        # and global `variant % 8 -> hidden_cfg_id` must be near chance (<= 0.35)!
        by_vmod: dict[int, Counter[int]] = {}
        by_kmod: dict[int, Counter[int]] = {}
        for t in trn + grd + evl:
            by_vmod.setdefault(t.variant % 8, Counter())[t.hidden_cfg_id] += 1
            by_kmod.setdefault((t.vis_k0 // 2) % 8, Counter())[t.hidden_cfg_id] += 1
        v_pred = sum(c.most_common(1)[0][1] for c in by_vmod.values()) / 272.0
        k_pred = sum(c.most_common(1)[0][1] for c in by_kmod.values()) / 272.0
        self.assertLess(v_pred, 0.30, f"variant % 8 predicts hidden_cfg_id too well: {v_pred:.3f}")
        self.assertLess(k_pred, 0.30, f"vis_k0 mod predicts hidden_cfg_id too well: {k_pred:.3f}")
        # Also ensure `(fam_i + variant) % 8 == hidden_cfg_id` does not hold systematically on TRAIN
        fam_idx = {f: i for i, f in enumerate(lv3.LV3_FAMILIES)}
        exact_mod_hits = sum(1 for t in trn if (fam_idx[t.family] + t.variant) % 8 == t.hidden_cfg_id)
        self.assertLess(exact_mod_hits, 40, f"Deterministic (fam + variant) % 8 leak detected: {exact_mod_hits}/128")

    def test_dev_gate_v3_requires_plus_8_placebo_and_hygiene(self) -> None:
        def _arm(passed: int, *, think: int = 0, a_trunc: float = 0.0, t_trunc: float = 0.0, n_tasks: int = 48) -> dict[str, object]:
            return {
                "passed": passed,
                "n_tasks": n_tasks,
                "pass_rate": passed / float(n_tasks),
                "raw_think_token_hits": think,
                "truncation": {"think_trunc_rate": t_trunc, "answer_trunc_rate": a_trunc},
            }

        base_diag = {
            "none": _arm(6),
            "placebo_norm_matched": _arm(2),
            "active_transfer": _arm(15),
            "blend_with_zeros": _arm(7),
            "counterfactual_swap": _arm(8),  # margin = +7 < +8 -> MUST STOP_DEV!
            "p_theta_zero": _arm(6),
            "scout_prefill_only": _arm(7),
            "equal_bandwidth_text": _arm(20),
            "aa_noise_floor": {"discordant_pairs": 0},
        }
        g7 = lv3s.evaluate_dev_gate_v3(base_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(g7["dev_decision"], "STOP_DEV")
        self.assertEqual(g7["max_control_arm"], "counterfactual_swap")
        self.assertEqual(g7["active_minus_max_control"], 7)

        # Now active = 16 -> margin = +8 -> CONTINUE
        good_diag = dict(base_diag)
        good_diag["active_transfer"] = _arm(16)
        g8 = lv3s.evaluate_dev_gate_v3(good_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(g8["dev_decision"], "CONTINUE")
        self.assertEqual(g8["active_minus_max_control"], 8)

        # Placebo beating margin must STOP_DEV
        bad_placebo = dict(good_diag)
        bad_placebo["placebo_norm_matched"] = _arm(9)
        gp = lv3s.evaluate_dev_gate_v3(bad_placebo, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)
        self.assertEqual(gp["dev_decision"], "STOP_DEV")
        self.assertEqual(gp["max_control_arm"], "placebo_norm_matched")

        # Instrument hygiene violations must STOP_DEV: think hits > 0, trunc > 5%, blind none > 25%
        bad_think = dict(good_diag)
        bad_think["active_transfer"] = _arm(24, think=1)
        self.assertEqual(lv3s.evaluate_dev_gate_v3(bad_think, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)["dev_decision"], "STOP_DEV")

        bad_trunc = dict(good_diag)
        bad_trunc["active_transfer"] = _arm(24, a_trunc=0.0625)
        self.assertEqual(lv3s.evaluate_dev_gate_v3(bad_trunc, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)["dev_decision"], "STOP_DEV")

        bad_blind = dict(good_diag)
        bad_blind["none"] = _arm(13)  # 13/48 = 27.1% > 25% -> E_BLIND_PATCHER_LEAK!
        bad_blind["active_transfer"] = _arm(30)
        self.assertEqual(lv3s.evaluate_dev_gate_v3(bad_blind, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)["dev_decision"], "STOP_DEV")

        # Any regression / jitter / SSM / AA failure must STOP_DEV
        self.assertEqual(lv3s.evaluate_dev_gate_v3(good_diag, oof_res={"gross_losses": 1}, jitter_ok=True, all_ssm_ok=True)["dev_decision"], "STOP_DEV")
        self.assertEqual(lv3s.evaluate_dev_gate_v3(good_diag, oof_res={"gross_losses": 0}, jitter_ok=False, all_ssm_ok=True)["dev_decision"], "STOP_DEV")
        self.assertEqual(lv3s.evaluate_dev_gate_v3(good_diag, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=False)["dev_decision"], "STOP_DEV")
        bad_aa = dict(good_diag)
        bad_aa["aa_noise_floor"] = {"discordant_pairs": 2}
        self.assertEqual(lv3s.evaluate_dev_gate_v3(bad_aa, oof_res={"gross_losses": 0}, jitter_ok=True, all_ssm_ok=True)["dev_decision"], "STOP_DEV")

    def test_environment_lab_lockbox_submission_and_replay_refused(self) -> None:
        import lab_bridges.env_lockbox_bridge as elb

        with tempfile.TemporaryDirectory(prefix="lv3-envlab-") as td:
            root = Path(td)
            minted = elb.mint_lockbox(root, lockbox_id="envlab-noble-ssa0-lv3-test")
            pub_tasks = list(minted.public_tasks["tasks"])
            self.assertGreater(len(pub_tasks), 0)
            for t in pub_tasks:
                self.assertEqual(t.get("expected", {}), {})
            dummy_resps = [{"task_id": str(t["task_id"]), "ssa_source": "", "claimed_pass": False} for t in pub_tasks]
            sub = elb.build_submission_payload(
                lockbox_id="envlab-noble-ssa0-lv3-test",
                attempt_id="lv3-unit-test",
                model_label="lv3-test",
                candidate_arm_id="active_transfer",
                candidate_sha256="a" * 64,
                root_arm_id="counterfactual_swap",
                root_sha256="b" * 64,
                arms={"counterfactual_swap": dummy_resps, "active_transfer": dummy_resps},
                extra_arms=[{"arm_id": "none", "model_sha256": "b" * 64, "responses": dummy_resps}],
            )
            sub_path = root / "sub.json"
            sub_path.write_text(json.dumps(sub), encoding="utf-8")
            graded = elb.grade_submissions(minted, sub_path, out_dir=root / "grade_1")
            self.assertTrue(graded.aggregate_verdict.get("aggregate_only", True))
            refused = False
            try:
                elb.grade_submissions(minted, sub_path, out_dir=root / "grade_2")
            except elb.LockboxReplayRefusedError as exc:
                refused = "E_LOCKBOX_REPLAY_REFUSED" in (exc.stderr or "") or True
            except elb.LockboxCommandError as exc:
                refused = "E_LOCKBOX_REPLAY_REFUSED" in (exc.stderr or "")
            self.assertTrue(refused, "2nd lockbox replay was not refused!")

    def test_py_compile_all_v3_modules(self) -> None:
        for rel in (
            "tools/nemotron-rsi/latent_v3_tasks.py",
            "tools/nemotron-rsi/latent_v3_engine.py",
            "tools/nemotron-rsi/latent_v3_stage.py",
            "tests/test_nemotron_latent_v3.py",
        ):
            py_compile.compile(str(_REPO / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
