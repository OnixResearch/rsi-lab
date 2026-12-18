#!/usr/bin/env python3
"""Unit tests for Phase-2 Readiness Gate and Phase-3 Autonomous Forked-Clone RSI Loop."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import readiness_gate as rg  # noqa: E402
import fork_rsi_loop as frl  # noqa: E402


class TestReadinessGate(unittest.TestCase):
    """Tests for tools/nemotron-rsi/readiness_gate.py (pass + all 4 fail modes + hygiene)."""

    def test_exact_mcnemar_one_sided(self) -> None:
        self.assertEqual(rg.exact_mcnemar_one_sided(0, 0), 1.0)
        self.assertAlmostEqual(rg.exact_mcnemar_one_sided(10, 0), 1.0 / 1024.0, places=12)
        self.assertAlmostEqual(rg.exact_mcnemar_one_sided(5, 5), 638.0 / 1024.0, places=12)
        # Large discordant count must not overflow float
        p_large = rg.exact_mcnemar_one_sided(650, 550)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 0.005)

    def test_pass_all_four_bars_and_receipt_integrity(self) -> None:
        payload = rg.build_sample_payload(passing=True)
        receipt = rg.evaluate_readiness(payload, timestamp_utc="2026-12-02T17:00:00Z")
        self.assertEqual(receipt["verdict"], rg.VERDICT_READY)
        self.assertTrue(receipt["ready_for_phase3"])
        self.assertEqual(receipt["bars_passed_count"], 4)
        self.assertEqual(receipt["failed_checks"], [])
        self.assertEqual(receipt["target_domain"], "noble-ssa/0")
        self.assertEqual(receipt["existing_campaign_alpha_spent"], 0.0)
        self.assertTrue(rg.verify_receipt_sha256(receipt))

        # Tampering with any field breaks receipt_sha256 verification
        tampered = copy.deepcopy(receipt)
        tampered["verdict"] = rg.VERDICT_CONTINUE
        self.assertFalse(rg.verify_receipt_sha256(tampered))

        # Plain-English report contains AGENTS.md §8 sections and noble-ssa/0 scope
        report = rg.render_plain_english_report(receipt)
        self.assertIn("Bottom Line", report)
        self.assertIn("How Close Are We to Provable RSI?", report)
        self.assertIn("Plain-English Scoreboard", report)
        self.assertIn("noble-ssa/0", report)
        self.assertIn("Campaign Ledger Status", report)

    def test_bar1_fail_low_wire_validity_and_poisoned_frame(self) -> None:
        # Fail mode 1a: valid frame rate < 95%
        p1 = rg.build_sample_payload(passing=True)
        p1["bar1_swarm_wire"]["valid_frames"] = 220  # 220/240 = 91.67% < 95%
        r1 = rg.evaluate_readiness(p1)
        self.assertEqual(r1["verdict"], rg.VERDICT_CONTINUE)
        self.assertFalse(r1["checks"]["bar1_swarm_wire"]["passed"])
        self.assertIn("E_GATE_BAR1_WIRE_RATE", r1["failed_error_codes"])

        # Fail mode 1b: unrejected poisoned/oversized peer frame > 0
        p2 = rg.build_sample_payload(passing=True)
        p2["bar1_swarm_wire"]["unrejected_adversarial_frames"] = 1
        r2 = rg.evaluate_readiness(p2)
        self.assertEqual(r2["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR1_POISONED_ACCEPTED", r2["failed_error_codes"])

        # Fail mode 1c: accepted frame exceeds byte cap
        p3 = rg.build_sample_payload(passing=True)
        p3["bar1_swarm_wire"]["max_wire_bytes_observed"] = 300
        r3 = rg.evaluate_readiness(p3)
        self.assertEqual(r3["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR1_WIRE_CAP_EXCEEDED", r3["failed_error_codes"])

    def test_bar2_fail_swarm_lift_pvalue_and_hidden_leak(self) -> None:
        # Fail mode 2a: weak lift p1 > 0.01
        p1 = rg.build_sample_payload(passing=True)
        p1["bar2_swarm_lift"]["single_passed"] = 40
        p1["bar2_swarm_lift"]["swarm_passed"] = 44
        p1["bar2_swarm_lift"]["n10_swarm_only"] = 10
        p1["bar2_swarm_lift"]["n01_single_only"] = 6
        r1 = rg.evaluate_readiness(p1)
        self.assertEqual(r1["verdict"], rg.VERDICT_CONTINUE)
        self.assertFalse(r1["checks"]["bar2_swarm_lift"]["passed"])
        self.assertIn("E_GATE_BAR2_LIFT_PVALUE", r1["failed_error_codes"])

        # Fail mode 2b: hidden BV64 oracle leak inside repair loop
        p2 = rg.build_sample_payload(passing=True)
        p2["bar2_swarm_lift"]["hidden_oracle_leak_count"] = 1
        r2 = rg.evaluate_readiness(p2)
        self.assertEqual(r2["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR2_HIDDEN_ORACLE_LEAK", r2["failed_error_codes"])

    def test_bar3_fail_old_code_loss_oof_loss_frozen_tensor_and_pid(self) -> None:
        # Fail mode 3a: old-code loss rate > 10% (7/52 = 13.5% > 10%)
        p1 = rg.build_sample_payload(passing=True)
        p1["bar3_weight_edit"]["n10_wins"] = 12
        p1["bar3_weight_edit"]["n01_losses"] = 7
        p1["bar3_weight_edit"]["fork_guard_passed"] = 52 + 12 - 7
        r1 = rg.evaluate_readiness(p1)
        self.assertEqual(r1["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR3_OLD_CODE_LOSS", r1["failed_error_codes"])

        # Fail mode 3b: OOF chat loss > 0
        p2 = rg.build_sample_payload(passing=True)
        p2["bar3_weight_edit"]["oof_gross_losses"] = 1
        p2["bar3_weight_edit"]["oof_fork_passed"] = 181
        r2 = rg.evaluate_readiness(p2)
        self.assertEqual(r2["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR3_OOF_LOSS", r2["failed_error_codes"])

        # Fail mode 3c: frozen tensor violation in self-authored EditPlan v1
        p3 = rg.build_sample_payload(passing=True)
        p3["bar3_weight_edit"]["frozen_tensor_violations"] = 1
        r3 = rg.evaluate_readiness(p3)
        self.assertEqual(r3["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR3_FROZEN_TENSOR", r3["failed_error_codes"])

        # Fail mode 3d: same PID reload & non-zero logit diff
        p4 = rg.build_sample_payload(passing=True)
        p4["bar3_weight_edit"]["fork_pid"] = p4["bar3_weight_edit"]["parent_pid"]
        p4["bar3_weight_edit"]["reload_max_abs_logit_diff"] = 1e-4
        r4 = rg.evaluate_readiness(p4)
        self.assertEqual(r4["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR3_SAME_PID_RELOAD", r4["failed_error_codes"])
        self.assertIn("E_GATE_BAR3_PARITY_MISMATCH", r4["failed_error_codes"])

    def test_bar4_fail_placebo_or_frozen_false_accept(self) -> None:
        # Fail mode 4a: accepted 1 shuffled placebo proposal
        p1 = rg.build_sample_payload(passing=True)
        p1["bar4_placebo_rejection"]["placebo_cases_rejected"] = 5  # out of 6
        r1 = rg.evaluate_readiness(p1)
        self.assertEqual(r1["verdict"], rg.VERDICT_CONTINUE)
        self.assertFalse(r1["checks"]["bar4_placebo_rejection"]["passed"])
        self.assertIn("E_GATE_BAR4_FALSE_ACCEPT", r1["failed_error_codes"])

        # Fail mode 4b: accepted 1 frozen-tensor proposal
        p2 = rg.build_sample_payload(passing=True)
        p2["bar4_placebo_rejection"]["frozen_violation_cases_rejected"] = 3  # out of 4
        r2 = rg.evaluate_readiness(p2)
        self.assertEqual(r2["verdict"], rg.VERDICT_CONTINUE)
        self.assertIn("E_GATE_BAR4_FALSE_ACCEPT", r2["failed_error_codes"])

    def test_global_hygiene_failures(self) -> None:
        p = rg.build_sample_payload(passing=True)
        p["teacher_calls"] = 3
        p["bootstrap_eval_overlap"] = 2
        p["noble_repo_writes"] = 1
        p["think_trunc_rate"] = 0.08
        p["answer_trunc_rate"] = 0.07
        r = rg.evaluate_readiness(p)
        self.assertEqual(r["verdict"], rg.VERDICT_CONTINUE)
        for code in (
            "E_GATE_TEACHER_NONZERO",
            "E_GATE_SPLIT_OVERLAP",
            "E_GATE_NOBLE_REPO_MUTATED",
            "E_GATE_THINK_TRUNCATION",
            "E_GATE_ANSWER_TRUNCATION",
        ):
            self.assertIn(code, r["failed_error_codes"])

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rg_cli_") as td:
            out_json = Path(td) / "readiness.json"
            out_md = Path(td) / "readiness.md"
            proc_pass = subprocess.run(
                [
                    sys.executable,
                    str(_THIS_DIR / "readiness_gate.py"),
                    "--sample-pass",
                    "--output",
                    str(out_json),
                    "--report",
                    str(out_md),
                    "--print-report",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_pass.returncode, 0, msg=proc_pass.stderr)
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())
            self.assertIn("READY_FOR_AUTONOMOUS_FORK_RSI", proc_pass.stdout)

            proc_verify = subprocess.run(
                [
                    sys.executable,
                    str(_THIS_DIR / "readiness_gate.py"),
                    "--verify-receipt",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_verify.returncode, 0, msg=proc_verify.stderr)
            self.assertTrue(json.loads(proc_verify.stdout)["sha256_valid"])

            proc_fail = subprocess.run(
                [sys.executable, str(_THIS_DIR / "readiness_gate.py"), "--sample-fail"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_fail.returncode, 2)


class TestForkRSILoop(unittest.TestCase):
    """Tests for tools/nemotron-rsi/fork_rsi_loop.py (G0->G1->G2, rejections, controls)."""

    def _write_passing_readiness_receipt(self, path: Path) -> Path:
        receipt = rg.evaluate_readiness(rg.build_sample_payload(passing=True))
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_readiness_receipt_custody_enforcement(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rsi_custody_") as td:
            ws = Path(td) / "ws"
            root = Path(td) / "G0"
            frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")

            # Missing receipt rejected when required
            with self.assertRaisesRegex(ValueError, "E_RSI_MISSING_READINESS_RECEIPT"):
                frl.AutonomousForkRSILoop(
                    workspace_dir=ws,
                    root_checkpoint_dir=root,
                    backend=frl.OfflineMockBackend(),
                    readiness_receipt_path=None,
                    require_readiness_receipt=True,
                )

            # Failing receipt rejected
            fail_path = Path(td) / "fail_readiness.json"
            fail_rec = rg.evaluate_readiness(rg.build_sample_payload(passing=False))
            fail_path.write_text(json.dumps(fail_rec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "E_RSI_NOT_READY"):
                frl.AutonomousForkRSILoop(
                    workspace_dir=ws,
                    root_checkpoint_dir=root,
                    backend=frl.OfflineMockBackend(),
                    readiness_receipt_path=fail_path,
                    require_readiness_receipt=True,
                )

            # Tampered receipt rejected
            tampered_path = Path(td) / "tampered_readiness.json"
            ok_rec = rg.evaluate_readiness(rg.build_sample_payload(passing=True))
            ok_rec["checkpoint_id"] = "FORGED_CKPT"
            tampered_path.write_text(json.dumps(ok_rec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "E_RSI_TAMPERED_READINESS_RECEIPT"):
                frl.AutonomousForkRSILoop(
                    workspace_dir=ws,
                    root_checkpoint_dir=root,
                    backend=frl.OfflineMockBackend(),
                    readiness_receipt_path=tampered_path,
                    require_readiness_receipt=True,
                )

    def test_g0_to_g1_to_g2_offline_promotion_and_hardlink_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rsi_g2_") as td:
            ws = Path(td) / "ws"
            root = Path(td) / "G0"
            root_sha_initial = frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")
            readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")

            loop = frl.AutonomousForkRSILoop(
                workspace_dir=ws,
                root_checkpoint_dir=root,
                backend=frl.OfflineMockBackend(scenario="standard_g0_g1_g2"),
                readiness_receipt_path=readiness_path,
                require_readiness_receipt=True,
            )
            campaign = loop.run_campaign(num_generations=2)

            # Stacked lineage promoted cleanly G0 -> G1 -> G2
            self.assertEqual(campaign["lineage"], ["G0", "G1", "G2"])
            self.assertEqual(campaign["stacked_promotions"], 2)
            self.assertEqual(campaign["rejected_attempts"], 0)
            self.assertEqual(campaign["total_teacher_calls"], 0)
            self.assertEqual(campaign["existing_campaign_alpha_spent"], 0.0)
            self.assertEqual(campaign["target_domain"], "noble-ssa/0")
            self.assertTrue(campaign["root_untouched_verified"])
            self.assertTrue(campaign["hash_chain_valid"])
            self.assertTrue(campaign["causal_inheritance_passed"])
            self.assertEqual(campaign["lockbox_status"], "READY_FOR_EXTERNAL_LOCKBOX")
            # Must NEVER prematurely claim WEIGHT_RSI_CONFIRMED without external blind lockbox!
            self.assertFalse(campaign["weight_rsi_confirmed"])
            self.assertTrue(rg.verify_receipt_sha256(campaign))

            # Verify G0 root SHA-256 unchanged after G1 & G2
            root_sha_after, _ = frl.compute_checkpoint_dir_sha256(root)
            self.assertEqual(root_sha_after, root_sha_initial)

            # Verify parent_current symlink atomically points to G2
            g2_dir = ws / "clones" / "G2_attempt_1"
            self.assertEqual(loop.parent_symlink.resolve(), g2_dir.resolve())

            # Verify real OS hardlink inode sharing on untouched shard1 and distinct inode on edited shard2
            g0_shard1_ino = os.stat(root / "model-00001-of-00002.safetensors").st_ino
            g2_shard1_ino = os.stat(g2_dir / "model-00001-of-00002.safetensors").st_ino
            g0_shard2_ino = os.stat(root / "model-00002-of-00002.safetensors").st_ino
            g2_shard2_ino = os.stat(g2_dir / "model-00002-of-00002.safetensors").st_ino
            self.assertEqual(g0_shard1_ino, g2_shard1_ino)
            self.assertNotEqual(g0_shard2_ino, g2_shard2_ino)

            # Verify lineage_ledger.jsonl hash chain on disk
            ledger_rows = [
                json.loads(line)
                for line in loop.ledger_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(ledger_rows), 2)
            chain_ok, chain_errs = frl.verify_hash_chain(ledger_rows)
            self.assertTrue(chain_ok, msg=str(chain_errs))

            # Verify matched-total-budget frozen-G0 fork accounting
            ctrl = campaign["controls"]
            self.assertEqual(ctrl["scenario_overlap_with_dev"], 0)
            self.assertTrue(ctrl["all_pids_distinct"])
            self.assertTrue(ctrl["all_reloads_parity_exact"])
            self.assertEqual(ctrl["stacked_total_worker_secs"], ctrl["frozen_g0_total_worker_secs"])
            self.assertGreater(ctrl["contrasts"]["final_vs_frozen_G0_matched_budget"]["net_gain"], 0)
            self.assertLessEqual(ctrl["contrasts"]["final_vs_frozen_G0_matched_budget"]["mcnemar_p1"], 0.025)
            self.assertGreater(ctrl["contrasts"]["final_vs_placebo"]["net_gain"], 0)
            self.assertLessEqual(ctrl["contrasts"]["final_vs_placebo"]["mcnemar_p1"], 0.005)

    def test_placebo_rejection_preserves_parent_and_discards_clone(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rsi_placebo_") as td:
            ws = Path(td) / "ws"
            root = Path(td) / "G0"
            root_sha = frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")
            readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")

            loop = frl.AutonomousForkRSILoop(
                workspace_dir=ws,
                root_checkpoint_dir=root,
                backend=frl.OfflineMockBackend(scenario="placebo_attempt"),
                readiness_receipt_path=readiness_path,
                require_readiness_receipt=True,
            )
            rec = loop.run_generation(gen_index=1, attempt=1)
            self.assertEqual(rec["decision"], "REJECT")
            self.assertFalse(rec["promoted"])
            self.assertTrue(rec["clone_discarded"])
            self.assertTrue(rec["parent_untouched_verified"])
            self.assertEqual(rec["active_parent_gen_id"], "G0")
            self.assertEqual(rec["active_parent_sha256"], root_sha)
            self.assertEqual(loop.parent_symlink.resolve(), root.resolve())
            self.assertFalse((ws / "clones" / "G1_attempt_1").exists())
            self.assertTrue(any("E_RSI_GUARD_INSUFFICIENT_GAIN" in e for e in rec["failed_checks"]))
            self.assertTrue(any("E_RSI_FAILED_PLACEBO_SEPARATION" in e for e in rec["failed_checks"]))

    def test_frozen_tensor_attack_rejected_before_fork(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rsi_frozen_") as td:
            ws = Path(td) / "ws"
            root = Path(td) / "G0"
            root_sha = frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")
            readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")

            loop = frl.AutonomousForkRSILoop(
                workspace_dir=ws,
                root_checkpoint_dir=root,
                backend=frl.OfflineMockBackend(scenario="frozen_tensor_attack"),
                readiness_receipt_path=readiness_path,
                require_readiness_receipt=True,
            )
            rec = loop.run_generation(gen_index=1, attempt=1)
            self.assertEqual(rec["decision"], "REJECT")
            self.assertIsNone(rec["fork_build"])  # Failed closed BEFORE touching any shards!
            self.assertIsNone(rec["guard_eval"])
            self.assertTrue(any("E_FROZEN_TENSOR" in e for e in rec["failed_checks"]))
            self.assertEqual(loop.current_sha256, root_sha)

    def test_oof_regression_parity_mismatch_and_teacher_violation_rejections(self) -> None:
        cases = [
            ("oof_regression", "E_RSI_OOF_REGRESSION"),
            ("parity_mismatch", "E_RSI_PARITY_MISMATCH"),
            ("teacher_violation", "E_RSI_TEACHER_VIOLATION"),
        ]
        for scenario, expected_code in cases:
            with self.subTest(scenario=scenario):
                with tempfile.TemporaryDirectory(prefix=f"test_rsi_{scenario}_") as td:
                    ws = Path(td) / "ws"
                    root = Path(td) / "G0"
                    root_sha = frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")
                    readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")

                    loop = frl.AutonomousForkRSILoop(
                        workspace_dir=ws,
                        root_checkpoint_dir=root,
                        backend=frl.OfflineMockBackend(scenario=scenario),
                        readiness_receipt_path=readiness_path,
                        require_readiness_receipt=True,
                    )
                    rec = loop.run_generation(gen_index=1, attempt=1)
                    self.assertEqual(rec["decision"], "REJECT")
                    self.assertFalse(rec["promoted"])
                    self.assertEqual(loop.current_sha256, root_sha)
                    self.assertTrue(
                        any(expected_code in e for e in rec["failed_checks"]),
                        msg=f"Expected {expected_code} in {rec['failed_checks']}",
                    )

    def test_matched_budget_charges_rejected_attempts_to_frozen_g0_fork(self) -> None:
        """Rejected attempts MUST be charged equally to the matched-budget frozen-G0 fork."""
        with tempfile.TemporaryDirectory(prefix="test_rsi_budget_") as td:
            ws = Path(td) / "ws"
            root = Path(td) / "G0"
            frl.create_synthetic_sharded_checkpoint(root, seed_tag="G0")
            readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")

            # Custom backend: first attempt is a rejected placebo, then G1 and G2 succeed
            class RejectThenPromoteBackend(frl.OfflineMockBackend):
                def __init__(self) -> None:
                    super().__init__(scenario="standard_g0_g1_g2")

            loop = frl.AutonomousForkRSILoop(
                workspace_dir=ws,
                root_checkpoint_dir=root,
                backend=frl.OfflineMockBackend(scenario="placebo_attempt"),
                readiness_receipt_path=readiness_path,
                require_readiness_receipt=True,
            )
            rej = loop.run_generation(gen_index=1, attempt=0)
            self.assertEqual(rej["decision"], "REJECT")
            rejected_secs = loop.cum_dev_worker_secs
            self.assertGreater(rejected_secs, 0.0)

            # Switch to passing backend for stacked G0 -> G1 -> G2
            loop.backend = RejectThenPromoteBackend()
            campaign = loop.run_campaign(num_generations=2)
            # Cumulative budget MUST include the rejected attempt AND match frozen-G0 fork 1:1
            self.assertGreater(campaign["cum_dev_worker_secs"], rejected_secs)
            self.assertEqual(
                campaign["controls"]["stacked_total_worker_secs"],
                campaign["cum_dev_worker_secs"],
            )
            self.assertEqual(
                campaign["controls"]["frozen_g0_total_worker_secs"],
                campaign["cum_dev_worker_secs"],
            )
            self.assertEqual(
                campaign["controls"]["arms"]["arm_3_frozen_G0_matched_budget"]["worker_secs_charged"],
                campaign["cum_dev_worker_secs"],
            )

    def test_cli_dry_run_offline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_rsi_cli_") as td:
            ws = Path(td) / "ws"
            readiness_path = self._write_passing_readiness_receipt(Path(td) / "readiness.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_THIS_DIR / "fork_rsi_loop.py"),
                    "--dry-run-offline",
                    "--workspace-dir",
                    str(ws),
                    "--readiness-receipt",
                    str(readiness_path),
                    "--generations",
                    "2",
                    "--print-report",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("READY_FOR_EXTERNAL_LOCKBOX", proc.stdout)
            self.assertIn("noble-ssa/0", proc.stdout)
            receipt_path = ws / "campaign_receipt.json"
            self.assertTrue(receipt_path.exists())
            campaign = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(campaign["lineage"], ["G0", "G1", "G2"])
            self.assertTrue(rg.verify_receipt_sha256(campaign))


if __name__ == "__main__":
    unittest.main()
