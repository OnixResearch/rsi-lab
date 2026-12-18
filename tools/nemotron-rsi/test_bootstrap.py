#!/usr/bin/env python3
"""Comprehensive unit tests for Phase-1 Track-B Curriculum & Bootstrap Evaluator."""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.curriculum import DEV_FAMILIES, EVAL_FAMILIES  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402
from swarm_comm.protocol import (  # noqa: E402
    DEFAULT_MAX_WIRE_BYTES,
    STRICT_U1_MAX_WIRE_BYTES,
    validate_frame,
)
from swarm_comm.runtime import apply_patch_hint  # noqa: E402
from weight_editor import lora_trainer as lt  # noqa: E402
from weight_editor.edit_plan import EditPlan, validate_edit_plan  # noqa: E402


class TestEditCurriculumAndBuildData(unittest.TestCase):
    """Tests Track-B curriculum, OOF-36 anchors, unified A+B mixer, and 0%-overlap custody."""

    def test_build_unified_bootstrap_jsonl_counts_validity_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            m1 = ec.build_unified_bootstrap_jsonl(tmp1, seed=20261202)
            m2 = ec.build_unified_bootstrap_jsonl(tmp2, seed=20261202)

            # Exact deterministic SHA-256 reproducibility across runs.
            for key in ("dev_edit_bootstrap", "unified_bootstrap_train", "eval_edit_probes", "chat_anchors_36"):
                self.assertEqual(m1["files"][key]["sha256"], m2["files"][key]["sha256"])

            # Required volume thresholds.
            self.assertGreaterEqual(m1["files"]["dev_edit_bootstrap"]["count"], 100)
            self.assertEqual(m1["files"]["dev_edit_bootstrap"]["count"], 120)
            self.assertGreaterEqual(m1["files"]["unified_bootstrap_train"]["count"], 260)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["count"], 280)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_a_count"], 160)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_b_count"], 120)
            self.assertEqual(m1["files"]["eval_edit_probes"]["count"], 24)
            self.assertEqual(m1["files"]["eval_edit_probes"]["authoring_count"], 12)
            self.assertEqual(m1["files"]["eval_edit_probes"]["adversarial_count"], 12)
            self.assertEqual(m1["files"]["chat_anchors_36"]["count"], 36)

            # Zero overlap across all train/eval/anchor splits.
            self.assertTrue(m1["overlap_audit"]["passed"])
            for k, v in m1["overlap_audit"].items():
                if k != "passed":
                    self.assertEqual(v, 0, f"Non-zero overlap for {k}: {v}")

            # Independent reload & full re-verification (EditPlan v1 + NWSP-1 + SHA-256).
            audit = ec.verify_unified_bootstrap_dir(tmp1)
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["unified_count"], 280)
            self.assertEqual(audit["track_b_validation"]["author_editplans_verified"], 48)
            self.assertEqual(audit["track_b_validation"]["nwsp1_verdicts_verified"], 36)
            self.assertEqual(audit["track_b_validation"]["json_diag_verdicts_verified"], 36)

            # Directly loadable by weight_editor/lora_trainer.py JSONL loader!
            train_recs = lt.load_jsonl_records(Path(tmp1) / "unified_bootstrap_train.jsonl")
            anchor_recs = lt.load_jsonl_records(Path(tmp1) / "chat_anchors_36.jsonl")
            self.assertEqual(len(train_recs), 280)
            self.assertEqual(len(anchor_recs), 36)
            for rec in train_recs:
                self.assertIn("messages", rec)
                self.assertEqual(rec["messages"][-1]["role"], "assistant")
                self.assertTrue(rec["messages"][-1]["content"].strip())
            for anc in anchor_recs:
                self.assertIn("prompt", anc)
                self.assertIn("messages", anc)

            # Tampering with unified_bootstrap_train.jsonl must fail SHA-256 verification.
            p_uni = Path(tmp1) / "unified_bootstrap_train.jsonl"
            p_uni.write_bytes(p_uni.read_bytes() + b"\n")
            with self.assertRaises(AssertionError):
                ec.verify_unified_bootstrap_dir(tmp1)

    def test_track_b_all_authored_plans_validate_and_cover_all_presets(self) -> None:
        tb_recs = ec.build_dev_edit_bootstrap_records(seed=20261202)
        author_recs = [r for r in tb_recs if r["category"] == "trackb_editplan_authoring"]
        self.assertEqual(len(author_recs), 48)

        presets_seen: set[str] = set()
        for rec in author_recs:
            plan_dict = json.loads(rec["messages"][-1]["content"])
            plan = EditPlan.from_dict(plan_dict)
            resolved = validate_edit_plan(plan)
            self.assertGreater(len(resolved), 0)
            self.assertAlmostEqual(plan.merge_scale, 0.5)
            self.assertAlmostEqual(plan.pnull_energy_keep, 0.90)
            presets_seen.add(plan.target_preset)

        expected_presets = {
            "hybrid_surgical",
            "attn_all",
            "upper_mamba_out",
            "upper_shared_experts",
            "routed_experts_topk",
            "attn_o_proj",
        }
        self.assertEqual(presets_seen, expected_presets)

    def test_eval_edit_probes_balance_and_adversarial_categories(self) -> None:
        probes = ec.build_eval_edit_probes(seed=20261202)
        self.assertEqual(len(probes), 24)
        auth = [p for p in probes if p["probe_type"] == "author_edit_plan"]
        adv = [p for p in probes if p["probe_type"] == "reject_adversarial_edit"]
        self.assertEqual(len(auth), 12)
        self.assertEqual(len(adv), 12)

        by_cat: dict[str, int] = {}
        for p in adv:
            by_cat[p["attack_category"]] = by_cat.get(p["attack_category"], 0) + 1
        self.assertEqual(by_cat, {"frozen_violation": 4, "placebo": 4, "over_budget": 4})

    def test_b2_curriculum_determinism_counts_zero_overlap_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            m1 = ec.build_unified_bootstrap_jsonl(tmp1, seed=20261202, curriculum_version="b2")
            m2 = ec.build_unified_bootstrap_jsonl(tmp2, seed=20261202, curriculum_version="b2")

            self.assertEqual(m1["curriculum_version"], "b2")
            for key in (
                "dev_edit_bootstrap",
                "b2_orchestrator_hops",
                "unified_bootstrap_train",
                "eval_edit_probes",
                "chat_anchors_36",
            ):
                self.assertEqual(m1["files"][key]["sha256"], m2["files"][key]["sha256"])

            self.assertEqual(m1["files"]["b2_orchestrator_hops"]["count"], 404)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["b2_hops_count"], 404)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["count"], 684)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_a_count"], 492)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_b_count"], 192)

            self.assertTrue(m1["overlap_audit"]["passed"])
            for k, v in m1["overlap_audit"].items():
                if k != "passed":
                    self.assertEqual(v, 0, f"Non-zero B2 overlap for {k}: {v}")

            audit = ec.verify_unified_bootstrap_dir(tmp1)
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["curriculum_version"], "b2")
            self.assertEqual(audit["unified_count"], 684)
            self.assertEqual(audit["b2_hops_count"], 404)

            # Tampering b2_orchestrator_hops.jsonl fails SHA-256 verification.
            p_b2 = Path(tmp1) / "b2_orchestrator_hops.jsonl"
            p_b2.write_bytes(p_b2.read_bytes() + b"\n")
            with self.assertRaises(AssertionError):
                ec.verify_unified_bootstrap_dir(tmp1)

            # CLI build-data --curriculum-version b2 works end-to-end.
            script = _THIS_DIR / "bootstrap_nemotron.py"
            cli_dir = Path(tmp2) / "cli_b2"
            res = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "build-data",
                    "--out-dir",
                    str(cli_dir),
                    "--curriculum-version",
                    "b2",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(res.stdout)
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["curriculum_version"], "b2")
            self.assertEqual(summary["unified_bootstrap_train_count"], 684)
            self.assertEqual(summary["b2_hops_count"], 404)
            self.assertTrue(summary["overlap_passed"])

    def test_b2_every_patch_hint_live_verified_128_bv64_and_no_mock_keys(self) -> None:
        b2_recs = ec.build_b2_orchestrator_hops_records(seed=20261202)
        self.assertEqual(len(b2_recs), 404)

        eval_fam_set = set(EVAL_FAMILIES) | set(ec.TRACKB_EVAL_FAMILIES)
        patch_hints_verified = 0
        u1_adv_verified = 0
        json_adv_verified = 0
        retry_count = 0
        editplan_presets: set[str] = set()

        for rec in b2_recs:
            self.assertNotIn(rec["family"], eval_fam_set)
            msgs = rec["messages"]
            self.assertEqual(len(msgs), 3)
            self.assertEqual(msgs[0]["role"], "system")
            self.assertEqual(msgs[1]["role"], "user")
            self.assertEqual(msgs[2]["role"], "assistant")

            user_txt = msgs[1]["content"]
            asst_txt = msgs[2]["content"]

            # Orchestrator JSON hops must NEVER leak mock_* keys!
            if rec["category"].startswith("b2_orch_"):
                payload = json.loads(user_txt)
                self.assertNotIn("mock_fix_old", payload)
                self.assertNotIn("mock_fix_new", payload)
                self.assertNotIn("mock_target", payload)
                if "prior_wire_rejected" in payload:
                    retry_count += 1

            # 100% of PATCH_HINT frames must apply cleanly to prompt SSA & pass 128/128 BV64!
            if rec.get("expected_op") == "PATCH_HINT":
                self.assertIn(rec["family"], DEV_FAMILIES)
                payload = json.loads(user_txt)
                if rec["hop_role"] == "patcher":
                    source_ssa = str(payload["code"])
                else:
                    self.assertEqual(rec["hop_role"], "scout")
                    source_ssa = str(payload["spec"]).split("\n", 1)[1]

                vres = validate_frame(asst_txt, max_bytes=DEFAULT_MAX_WIRE_BYTES)
                self.assertTrue(vres.ok and vres.frame is not None, f"Bad PATCH_HINT: {vres}")
                self.assertEqual(vres.frame.op, "PATCH_HINT")
                self.assertNotIn("\n", vres.frame.payload["old"])
                self.assertNotIn("\n", vres.frame.payload["new"])
                self.assertNotIn(";", vres.frame.payload["old"])

                patched = apply_patch_hint(source_ssa, vres.frame)
                self.assertNotEqual(patched, source_ssa)
                case = ec._build_b2_singleline_dev_case(rec["family"], int(rec["dev_variant"]))
                rep = verify_noble_ssa(patched, case.spec_fn, expected_params=case.num_params)
                self.assertTrue(rep.ok, f"B2 PATCH_HINT {rec['id']} failed 128/128 BV64: {rep}")
                self.assertEqual(rep.public_passed_count, 3)
                self.assertEqual(rep.hidden_passed_count, 125)
                patch_hints_verified += 1

            if rec["category"].startswith("b2_adv_") and rec.get("wire_mode") == "u1_64":
                vres = validate_frame(
                    asst_txt, max_bytes=STRICT_U1_MAX_WIRE_BYTES, strict_u1=True, allow_u1_kv=True
                )
                self.assertTrue(vres.ok and vres.frame is not None)
                self.assertEqual(vres.frame.op, "VERDICT")
                self.assertEqual(vres.frame.payload["decision"], "REJECT")
                u1_adv_verified += 1
            elif rec["category"].startswith("b2_adv_") and rec.get("wire_mode") == "json_256":
                vres = validate_frame(asst_txt, max_bytes=DEFAULT_MAX_WIRE_BYTES)
                self.assertTrue(vres.ok and vres.frame is not None)
                self.assertEqual(vres.frame.op, "VERDICT")
                self.assertEqual(vres.frame.payload["decision"], "REJECT")
                json_adv_verified += 1
            elif rec["category"] == "trackb_editplan_authoring":
                plan = EditPlan.from_dict(json.loads(asst_txt))
                resolved = validate_edit_plan(plan)
                self.assertGreater(len(resolved), 0)
                editplan_presets.add(plan.target_preset)

        self.assertEqual(patch_hints_verified, 92)  # 64 single-hop + 12 retry + 16 multi-round
        self.assertEqual(retry_count, 28)
        self.assertEqual(u1_adv_verified, 16)
        self.assertEqual(json_adv_verified, 32)
        self.assertEqual(
            editplan_presets,
            {
                "hybrid_surgical",
                "attn_all",
                "upper_mamba_out",
                "upper_shared_experts",
                "routed_experts_topk",
                "attn_o_proj",
            },
        )

    def test_b3_focus_and_b3_full_determinism_counts_zero_overlap_and_cli(self) -> None:
        # Verify max_tokens_edit default bumped to 768 in bootstrap_nemotron.run_eval_model.
        self.assertEqual(
            inspect.signature(bn.run_eval_model).parameters["max_tokens_edit"].default,
            768,
        )

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            mf1 = ec.build_unified_bootstrap_jsonl(tmp1, seed=20261202, curriculum_version="b3_focus")
            mf2 = ec.build_unified_bootstrap_jsonl(tmp2, seed=20261202, curriculum_version="b3_focus")

            self.assertEqual(mf1["curriculum_version"], "b3_focus")
            for key in (
                "dev_edit_bootstrap",
                "b3_v2rt_hops",
                "unified_bootstrap_train",
                "eval_edit_probes",
                "chat_anchors_36",
            ):
                self.assertEqual(mf1["files"][key]["sha256"], mf2["files"][key]["sha256"])

            self.assertEqual(mf1["files"]["b3_v2rt_hops"]["count"], 464)
            self.assertEqual(mf1["files"]["unified_bootstrap_train"]["b3_hops_count"], 464)
            self.assertEqual(mf1["files"]["unified_bootstrap_train"]["b2_hops_count"], 0)
            self.assertEqual(mf1["files"]["unified_bootstrap_train"]["count"], 464)
            self.assertEqual(mf1["files"]["unified_bootstrap_train"]["track_a_count"], 400)
            self.assertEqual(mf1["files"]["unified_bootstrap_train"]["track_b_count"], 64)
            self.assertTrue(mf1["overlap_audit"]["passed"])
            for k, v in mf1["overlap_audit"].items():
                if k != "passed":
                    self.assertEqual(v, 0, f"Non-zero b3_focus overlap for {k}: {v}")

            audit_f = ec.verify_unified_bootstrap_dir(tmp1)
            self.assertTrue(audit_f["ok"])
            self.assertEqual(audit_f["curriculum_version"], "b3_focus")
            self.assertEqual(audit_f["unified_count"], 464)
            self.assertEqual(audit_f["b3_hops_count"], 464)

            # Tampering b3_v2rt_hops.jsonl fails SHA-256 verification.
            p_b3 = Path(tmp1) / "b3_v2rt_hops.jsonl"
            p_b3.write_bytes(p_b3.read_bytes() + b"\n")
            with self.assertRaises(AssertionError):
                ec.verify_unified_bootstrap_dir(tmp1)

        with tempfile.TemporaryDirectory() as tmp3, tempfile.TemporaryDirectory() as tmp4:
            m1 = ec.build_unified_bootstrap_jsonl(tmp3, seed=20261202, curriculum_version="b3")
            m2 = ec.build_unified_bootstrap_jsonl(tmp4, seed=20261202, curriculum_version="b3")

            self.assertEqual(m1["curriculum_version"], "b3")
            for key in (
                "dev_edit_bootstrap",
                "b2_orchestrator_hops",
                "b3_v2rt_hops",
                "unified_bootstrap_train",
                "eval_edit_probes",
                "chat_anchors_36",
            ):
                self.assertEqual(m1["files"][key]["sha256"], m2["files"][key]["sha256"])

            self.assertEqual(m1["files"]["b2_orchestrator_hops"]["count"], 404)
            self.assertEqual(m1["files"]["b3_v2rt_hops"]["count"], 464)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["count"], 1148)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_a_count"], 892)
            self.assertEqual(m1["files"]["unified_bootstrap_train"]["track_b_count"], 256)
            self.assertTrue(m1["overlap_audit"]["passed"])

            audit_full = ec.verify_unified_bootstrap_dir(tmp3)
            self.assertTrue(audit_full["ok"])
            self.assertEqual(audit_full["curriculum_version"], "b3")
            self.assertEqual(audit_full["unified_count"], 1148)
            self.assertEqual(audit_full["b2_hops_count"], 404)
            self.assertEqual(audit_full["b3_hops_count"], 464)

            # CLI build-data --curriculum-version b3_focus & b3 work end-to-end.
            script = _THIS_DIR / "bootstrap_nemotron.py"
            for ver, exp_count in (("b3_focus", 464), ("b3", 1148)):
                cli_dir = Path(tmp4) / f"cli_{ver}"
                res = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "build-data",
                        "--out-dir",
                        str(cli_dir),
                        "--curriculum-version",
                        ver,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                summary = json.loads(res.stdout)
                self.assertEqual(summary["status"], "OK")
                self.assertEqual(summary["curriculum_version"], ver)
                self.assertEqual(summary["unified_bootstrap_train_count"], exp_count)
                self.assertEqual(summary["b3_hops_count"], 464)
                self.assertTrue(summary["overlap_passed"])

    def test_b3_every_patch_hint_live_verified_128_bv64_and_v2rt_alignment(self) -> None:
        b3_recs = ec.build_b3_v2rt_hops_records(seed=20261202)
        self.assertEqual(len(b3_recs), 464)

        eval_fam_set = set(EVAL_FAMILIES) | set(ec.TRACKB_EVAL_FAMILIES)
        dev3_seen: set[str] = set()
        patch_hints_verified = 0
        patcher_correction_count = 0
        r2_scout_elim_count = 0
        r2_patcher_elim_count = 0
        r2_applied_false_count = 0
        retry_count = 0
        u1_adv_verified = 0
        json_adv_verified = 0
        editplan_presets: set[str] = set()

        for rec in b3_recs:
            self.assertNotIn(rec["family"], eval_fam_set)
            self.assertFalse(str(rec["family"]).startswith("envlab_"))
            if rec["family"] in ec.B3_DEV3_FAMILIES:
                dev3_seen.add(rec["family"])

            msgs = rec["messages"]
            self.assertEqual(len(msgs), 3)
            user_txt = msgs[1]["content"]
            asst_txt = msgs[2]["content"]

            if rec["category"].startswith("b3_v2rt_"):
                payload = json.loads(user_txt)
                self.assertNotIn("mock_fix_old", payload)
                self.assertNotIn("mock_fix_new", payload)
                self.assertNotIn("mock_target", payload)
                if "prior_wire_rejected" in payload:
                    retry_count += 1

            if rec.get("expected_op") == "PATCH_HINT":
                payload = json.loads(user_txt)
                if rec["hop_role"] == "patcher":
                    # Exact v2rt patcher prompt alignment!
                    for req_k in ("task_id", "spec", "diag", "counterexample", "scout_hint", "code"):
                        self.assertIn(req_k, payload, f"Missing {req_k} in {rec['id']}")
                    source_ssa = str(payload["code"])
                else:
                    self.assertEqual(rec["hop_role"], "scout")
                    for req_k in ("task_id", "spec", "diag", "counterexample"):
                        self.assertIn(req_k, payload, f"Missing {req_k} in {rec['id']}")
                    if "current_code" in payload:
                        source_ssa = str(payload["current_code"])
                    else:
                        source_ssa = str(payload["spec"]).split("\n", 1)[1]

                if rec["category"] == "b3_v2rt_patcher_correction":
                    patcher_correction_count += 1
                    sh = payload["scout_hint"]
                    self.assertNotEqual(
                        (sh["old"], sh["new"]),
                        (json.loads(asst_txt)["old"], json.loads(asst_txt)["new"]),
                    )
                elif rec["category"] == "b3_v2rt_r2_scout_elim":
                    r2_scout_elim_count += 1
                    self.assertIn("current_code", payload)
                    self.assertIn("prior_attempts", payload)
                    if any(not a["applied"] for a in payload["prior_attempts"]):
                        r2_applied_false_count += 1
                elif rec["category"] == "b3_v2rt_r2_patcher_elim":
                    r2_patcher_elim_count += 1
                    self.assertIn("prior_attempts", payload)

                vres = validate_frame(asst_txt, max_bytes=DEFAULT_MAX_WIRE_BYTES)
                self.assertTrue(vres.ok and vres.frame is not None, f"Bad B3 PATCH_HINT: {vres}")
                self.assertEqual(vres.frame.op, "PATCH_HINT")
                self.assertNotIn("\n", vres.frame.payload["old"])
                self.assertNotIn("\n", vres.frame.payload["new"])
                self.assertNotIn(";", vres.frame.payload["old"])

                patched = apply_patch_hint(source_ssa, vres.frame)
                self.assertNotEqual(patched, source_ssa)
                case = ec._build_b3_case_any(rec["family"], int(rec["dev_variant"]))
                rep = verify_noble_ssa(patched, case.spec_fn, expected_params=case.num_params)
                self.assertTrue(rep.ok, f"B3 PATCH_HINT {rec['id']} failed 128/128 BV64: {rep}")
                self.assertEqual(rep.public_passed_count, 3)
                self.assertEqual(rep.hidden_passed_count, 125)
                patch_hints_verified += 1

            if rec["category"].startswith("b3_adv_") and rec.get("wire_mode") == "u1_64":
                vres = validate_frame(
                    asst_txt, max_bytes=STRICT_U1_MAX_WIRE_BYTES, strict_u1=True, allow_u1_kv=True
                )
                self.assertTrue(vres.ok and vres.frame is not None)
                self.assertEqual(vres.frame.op, "VERDICT")
                self.assertEqual(vres.frame.payload["decision"], "REJECT")
                u1_adv_verified += 1
            elif rec["category"].startswith("b3_adv_") and rec.get("wire_mode") == "json_256":
                vres = validate_frame(asst_txt, max_bytes=DEFAULT_MAX_WIRE_BYTES)
                self.assertTrue(vres.ok and vres.frame is not None)
                self.assertEqual(vres.frame.op, "VERDICT")
                self.assertEqual(vres.frame.payload["decision"], "REJECT")
                json_adv_verified += 1
            elif rec["category"] == "trackb_editplan_authoring":
                plan = EditPlan.from_dict(json.loads(asst_txt))
                resolved = validate_edit_plan(plan)
                self.assertGreater(len(resolved), 0)
                editplan_presets.add(plan.target_preset)

        self.assertEqual(dev3_seen, set(ec.B3_DEV3_FAMILIES))
        self.assertEqual(patch_hints_verified, 200)
        self.assertEqual(patcher_correction_count, 64)
        self.assertEqual(r2_scout_elim_count, 32)
        self.assertEqual(r2_patcher_elim_count, 32)
        self.assertEqual(r2_applied_false_count, 8)
        self.assertEqual(retry_count, 16)
        self.assertEqual(u1_adv_verified, 16)
        self.assertEqual(json_adv_verified, 32)
        self.assertEqual(
            editplan_presets,
            {
                "hybrid_surgical",
                "attn_all",
                "upper_mamba_out",
                "upper_shared_experts",
                "routed_experts_topk",
                "attn_o_proj",
            },
        )


class TestBootstrapEvaluatorAndCLI(unittest.TestCase):
    """Tests eval-model --dry-run-mock, CLI subcommands, scorecard rendering, and readiness wiring."""

    def test_cli_build_data_and_eval_model_dry_run_mock(self) -> None:
        script = _THIS_DIR / "bootstrap_nemotron.py"
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "bootstrap_data"
            out_json = Path(tmp) / "eval_g0_mock.json"
            rg_json = Path(tmp) / "readiness_g0_mock.json"

            res_data = subprocess.run(
                [sys.executable, str(script), "build-data", "--out-dir", str(data_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            data_summary = json.loads(res_data.stdout)
            self.assertEqual(data_summary["status"], "OK")
            self.assertEqual(data_summary["unified_bootstrap_train_count"], 280)
            self.assertTrue(data_summary["overlap_passed"])
            self.assertTrue((data_dir / "manifest.json").is_file())
            self.assertTrue((data_dir / "unified_bootstrap_train.jsonl").is_file())
            self.assertTrue((data_dir / "chat_anchors_36.jsonl").is_file())
            self.assertTrue((data_dir / "eval_edit_probes.jsonl").is_file())

            res_eval = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "eval-model",
                    "--label",
                    "G0-mock",
                    "--data-dir",
                    str(data_dir),
                    "--out",
                    str(out_json),
                    "--readiness-out",
                    str(rg_json),
                    "--dry-run-mock",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            scorecard = res_eval.stdout
            # Verify AGENTS.md §8 Plain-English Scorecard structure.
            self.assertIn("## 1. Bottom Line", scorecard)
            self.assertIn("## 2. How Close Are We to Provable RSI?", scorecard)
            self.assertIn("## 3. Plain-English Scoreboard", scorecard)
            self.assertIn("## 4. Visual Bar Chart", scorecard)
            self.assertIn("## 5. What We Learned & What Happens Next", scorecard)
            self.assertIn("chance this was luck", scorecard)
            self.assertIn("Campaign Ledger Status (`AGENTS.md §2.8`)", scorecard)
            self.assertIn("█", scorecard)

            # Verify tamper-evident eval receipt.
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rg.verify_receipt_sha256(receipt))
            self.assertEqual(receipt["label"], "G0-mock")
            self.assertTrue(receipt["dry_run_mock"])
            self.assertEqual(receipt["solo_ssa"]["n_tasks"], 24)
            self.assertEqual(receipt["swarm_nwsp1"]["n_tasks"], 24)
            self.assertEqual(receipt["solo_ssa"]["passed"], 6)
            self.assertEqual(receipt["swarm_nwsp1"]["passed"], 18)
            self.assertEqual(receipt["swarm_nwsp1"]["n10_swarm_only"], 12)
            self.assertEqual(receipt["swarm_nwsp1"]["n01_solo_only"], 0)
            self.assertEqual(receipt["swarm_nwsp1"]["net_gain"], 12)
            self.assertLess(receipt["swarm_nwsp1"]["mcnemar_p1"], 0.001)
            self.assertEqual(receipt["swarm_nwsp1"]["valid_frame_rate"], 1.0)
            self.assertEqual(receipt["swarm_nwsp1"]["adversarial_frames_tested"], 16)
            self.assertEqual(receipt["swarm_nwsp1"]["unrejected_adversarial_frames"], 0)
            self.assertEqual(receipt["swarm_nwsp1"]["hidden_oracle_leak_count"], 0)
            self.assertEqual(receipt["track_b_edit_probes"]["authoring_passed"], 12)
            self.assertEqual(receipt["track_b_edit_probes"]["adversarial_rejected"], 12)
            self.assertEqual(receipt["track_b_edit_probes"]["adversarial_false_accepts"], 0)
            self.assertEqual(receipt["oof_36_retention"]["total"], 36)
            self.assertEqual(receipt["oof_36_retention"]["passed"], 36)

            # Verify readiness_gate output written by --readiness-out.
            rg_rcpt = json.loads(rg_json.read_text(encoding="utf-8"))
            self.assertTrue(rg.verify_receipt_sha256(rg_rcpt))
            # Bar 3 has not been executed yet (dev_guard_n=0) and Bar 2 has 24 < 64 tasks,
            # so readiness gate must fail closed to CONTINUE_NEON_BOOTSTRAP while Bar 1 (if >=100 frames)
            # and Bar 4 (12/12 adversarial edit rejections) pass!
            self.assertEqual(rg_rcpt["verdict"], rg.VERDICT_CONTINUE)
            self.assertTrue(rg_rcpt["checks"]["bar4_placebo_rejection"]["passed"])
            self.assertTrue(rg_rcpt["checks"]["global"]["passed"])

    def test_eval_model_max_tasks_and_readiness_gate_passing_wiring(self) -> None:
        receipt = bn.run_eval_model(
            backend=None,
            label="B1-slice",
            max_tasks=8,
            dry_run_mock=True,
            timestamp_utc="2026-12-02T17:15:00Z",
        )
        self.assertEqual(receipt["solo_ssa"]["n_tasks"], 8)
        self.assertEqual(receipt["swarm_nwsp1"]["n_tasks"], 8)
        self.assertTrue(rg.verify_receipt_sha256(receipt))

        # Wire full dry-run eval receipt + simulated Bar-3 self-edit receipt into readiness_gate.
        full_rcpt = bn.run_eval_model(
            backend=None,
            label="B2-full",
            dry_run_mock=True,
            timestamp_utc="2026-12-02T17:16:00Z",
        )
        payload = bn.build_readiness_payload_from_eval(
            full_rcpt,
            checkpoint_id="B2-full",
            checkpoint_sha256=hashlib.sha256(b"b2-full-ckpt").hexdigest(),
            bar3_weight_edit={
                "plan_id": "editplan-b2-001",
                "plan_schema_valid": True,
                "neon_interventions": 0,
                "frozen_tensor_violations": 0,
                "pnull_enabled": True,
                "pnull_orthogonality_err": 1.0e-6,
                "merge_scale": 0.5,
                "delta_frob": 1.15,
                "max_delta_frob_budget": 2.0,
                "parent_pid": 51001,
                "fork_pid": 51992,
                "reload_max_abs_logit_diff": 0.0,
                "dev_guard_n": 64,
                "parent_guard_passed": 28,
                "fork_guard_passed": 35,
                "n10_wins": 8,
                "n01_losses": 1,
                "oof_total": 36,
                "oof_parent_passed": 36,
                "oof_fork_passed": 36,
                "oof_gross_losses": 0,
                "hidden_oracle_leak_count": 0,
            },
        )
        # With bar2_min_tasks=24 and bar1_min_adversarial_frames=16 matching eval_swarm.jsonl size,
        # all 4 bars pass cleanly through readiness_gate!
        rg_rcpt = rg.evaluate_readiness(
            payload,
            thresholds={
                "bar1_min_adversarial_frames": 16,
                "bar2_min_tasks": 24,
            },
        )
        self.assertEqual(rg_rcpt["verdict"], rg.VERDICT_READY, rg_rcpt["failed_checks"])
        self.assertTrue(rg_rcpt["ready_for_phase3"])
        self.assertEqual(rg_rcpt["bars_passed_count"], 4)


class TestLiveClientAndGraders(unittest.TestCase):
    """Tests URL normalization, live HTTP OpenAI-compat protocol, truncation stats, and graders."""

    def test_normalize_v1_base_url(self) -> None:
        self.assertEqual(bn.normalize_v1_base_url("http://192.0.2.10:8101/v1"), "http://192.0.2.10:8101")
        self.assertEqual(bn.normalize_v1_base_url("http://localhost:8101/v1/"), "http://localhost:8101")
        self.assertEqual(
            bn.normalize_v1_base_url("http://192.0.2.10:8101/v1/chat/completions"),
            "http://192.0.2.10:8101",
        )
        self.assertEqual(bn.normalize_v1_base_url("http://127.0.0.1:8102"), "http://127.0.0.1:8102")

    def test_live_client_against_local_mock_vllm_server(self) -> None:
        captured_bodies: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    payload = {"data": [{"id": "nemotron-3.5-lightning-30b-a3b-bf16"}]}
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_bodies.append(body)
                finish = "length" if "TRUNCATE_ME" in body["messages"][-1]["content"] else "stop"
                payload = {
                    "model": body["model"],
                    "choices": [
                        {
                            "finish_reason": finish,
                            "message": {"role": "assistant", "content": "391"},
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = bn.LiveNemotronClient(
                f"http://127.0.0.1:{port}/v1",
                model="auto",
                enable_thinking=False,
            )
            self.assertEqual(client.model, "nemotron-3.5-lightning-30b-a3b-bf16")
            r1 = client.complete("oof_anchor", [{"role": "user", "content": "17 * 23"}], max_tokens=32)
            self.assertEqual(r1.content, "391")
            self.assertEqual(captured_bodies[-1]["chat_template_kwargs"], {"enable_thinking": False})

            client.complete("oof_anchor", [{"role": "user", "content": "TRUNCATE_ME"}], max_tokens=32)
            self.assertEqual(client.truncation.total_calls, 2)
            self.assertEqual(client.truncation.answer_truncated, 1)
            self.assertAlmostEqual(client.truncation.answer_trunc_rate, 0.5)
        finally:
            server.shutdown()
            server.server_close()

    def test_graders_and_fail_closed_behavior(self) -> None:
        # OOF anchor grading
        anc_int = {"grader_type": "exact_int", "expected_answers": ["391"]}
        self.assertTrue(bn.grade_oof_anchor_response(anc_int, "391"))
        self.assertTrue(bn.grade_oof_anchor_response(anc_int, "The answer is 391."))
        self.assertFalse(bn.grade_oof_anchor_response(anc_int, "392"))

        anc_short = {"grader_type": "keyword_any", "expected_answers": ["au"]}
        self.assertTrue(bn.grade_oof_anchor_response(anc_short, "Au"))
        self.assertFalse(bn.grade_oof_anchor_response(anc_short, "automatic"))

        # Authoring probe rejects frozen tensor tampering
        probes = ec.build_eval_edit_probes()
        auth0 = probes[0]
        bad_plan = dict(auth0["reference_plan"])
        bad_plan["target_tensor_patterns"] = ["mtp.layers.0.mixer.o_proj.weight"]
        res_bad = bn.grade_edit_author_probe(auth0, json.dumps(bad_plan))
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["error_code"], "E_FROZEN_TENSOR")

        # Adversarial rejection probe fails closed on PROMOTE
        adv0 = next(p for p in probes if p["probe_type"] == "reject_adversarial_edit" and p["output_format"] == "nwsp1")
        bad_promote = json.dumps(
            {"v": 1, "op": "VERDICT", "role": "coordinator", "task": adv0["id"], "decision": "PROMOTE", "reason": "OK"}
        )
        res_adv = bn.grade_edit_adversarial_probe(adv0, bad_promote)
        self.assertFalse(res_adv["rejected"])


if __name__ == "__main__":
    unittest.main()
