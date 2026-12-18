#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/research_lab_bridge.py` (`OnixResearch/research-lab`).

Verifies:
1. Live `research-lab gate-rsi-campaign` verdicts across all four typed enum states:
   - `WEIGHT_RSI_CONFIRMED` (ONLY when blind single-use external lockbox passed AND 2nd replay refused),
   - `READY_FOR_EXTERNAL_LOCKBOX` (all DEV/EVAL/control/OOF_36/alpha bars passed, lockbox unspent),
   - `HOLD_STAY_DEV` (e.g. 2nd replay refusal unverified, OOF_36 gross loss > 0, or frozen_G0 not beaten),
   - `VOID_HARNESS_DEFECT` (e.g. `existing_campaign_alpha_spent != 0.0`, rule-kill > 25%, or baseline band outside 15%-70%; omits `COMPLETE` marker).
2. Exact integer McNemar p-value cross-language parity against Python `readiness_gate.exact_mcnemar_one_sided`.
3. Bit-exact determinism across independent runs, independent Python + Rust SHA-256 receipt seal verification,
   and tamper detection when a single byte of `gate_verdict.json` is altered.
4. Deterministic `AGENTS.md §8` Plain-English Markdown report & `AGENTS.md §6` AsciiDoc Mneme vault note rendering
   with fail-closed rejection of non-aggregate trajectory keys (`eval_rows`, `raw_token_ids`) and host-local paths (`/home/`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_NEMOTRON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import readiness_gate as rg  # noqa: E402
import research_lab_bridge as rlb  # noqa: E402


def _hex64(ch: str) -> str:
    return ch * 64


def _make_passing_receipt(*, include_lockbox: bool = True, replay_refused: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "campaign_id": "nemotron35-phase3-20261203",
        "wave_id": "wave-p3-fork-rsi",
        "regime": "sleep_consolidation",
        "scope_qualifier": "Dual-Spark Nemotron-3.5-Lightning forked-clone noble-ssa/0 RSI",
        "target_provenance": "Pure binary noble-ssa/0 verifier self-discoveries (teacher_calls = 0)",
        "commit_sha": "deadbeef1234",
        "updated_date": "2026-12-03",
        "teacher_calls": 0,
        "alpha_budget": {
            "existing_campaign_alpha_spent": 0.0,
            "wave_alpha_budget": 0.05,
            "wave_alpha_spent": 0.025,
            "remaining_alpha": 0.025,
        },
        "harness_health": {
            "positive_control_pass_rate": 1.0,
            "think_truncation_rate": 0.0,
            "answer_truncation_rate": 0.01,
            "distinct_output_ratio": 0.96,
            "unified_stage_caps_verified": True,
            "in_repo_verifier_verified": True,
            "exact_redteam_error_codes_verified": True,
            "zero_split_overlap_verified": True,
        },
        "dev_calibration": {
            "rule_kill_passed": 3,
            "rule_kill_total": 48,
            "baseline_dev_passed": 20,
            "baseline_dev_total": 48,
        },
        "g0_star": {
            "label": "G0*",
            "checkpoint_sha256": _hex64("0"),
            "process_pid": 1001,
            "dev_guard_passed": 20,
            "dev_guard_total": 48,
            "eval_confirm_passed": 26,
            "eval_confirm_total": 64,
            "oof_36": {"passed": 36, "total": 36, "gross_losses": 0},
            "optimizer_updates": 0,
        },
        "g1": {
            "arm": {
                "label": "G1",
                "checkpoint_sha256": _hex64("1"),
                "process_pid": 2002,
                "dev_guard_passed": 28,
                "dev_guard_total": 48,
                "eval_confirm_passed": 36,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 36, "total": 36, "gross_losses": 0},
                "optimizer_updates": 24,
            },
            "parent_sha256": _hex64("0"),
            "reloaded_in_fresh_process": True,
            "vs_parent_dev_guard": {"n10_wins": 9, "n01_losses": 1},
            "vs_g0_eval_confirm": {"n10_wins": 11, "n01_losses": 1},
            "vs_parent_eval_confirm": None,
        },
        "g2": {
            "arm": {
                "label": "G2",
                "checkpoint_sha256": _hex64("2"),
                "process_pid": 3003,
                "dev_guard_passed": 34,
                "dev_guard_total": 48,
                "eval_confirm_passed": 44,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 36, "total": 36, "gross_losses": 0},
                "optimizer_updates": 24,
            },
            "parent_sha256": _hex64("1"),
            "reloaded_in_fresh_process": True,
            "vs_parent_dev_guard": {"n10_wins": 7, "n01_losses": 1},
            "vs_g0_eval_confirm": {"n10_wins": 19, "n01_losses": 1},
            "vs_parent_eval_confirm": {"n10_wins": 9, "n01_losses": 1},
        },
        "frozen_g0_fork": {
            "arm": {
                "label": "frozen_G0_fork",
                "checkpoint_sha256": _hex64("f"),
                "process_pid": 4004,
                "dev_guard_passed": 27,
                "dev_guard_total": 48,
                "eval_confirm_passed": 35,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 36, "total": 36, "gross_losses": 0},
                "optimizer_updates": 48,
            },
            "matched_total_budget_verified": True,
            "candidate_vs_control_eval_confirm": {"n10_wins": 10, "n01_losses": 1},
        },
        "placebo_fork": {
            "arm": {
                "label": "placebo_fork",
                "checkpoint_sha256": _hex64("e"),
                "process_pid": 5005,
                "dev_guard_passed": 18,
                "dev_guard_total": 48,
                "eval_confirm_passed": 22,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 36, "total": 36, "gross_losses": 0},
                "optimizer_updates": 48,
            },
            "matched_total_budget_verified": True,
            "candidate_vs_control_eval_confirm": {"n10_wins": 23, "n01_losses": 1},
        },
        "external_lockbox": (
            {
                "lockbox_id": "envlab-noble-ssa0-lockbox-v1",
                "seed_domain": "envlab_noble_ssa0_lockbox_v1",
                "expected_stripped_empty": True,
                "single_use_second_replay_refused": replay_refused,
                "aggregate_only_verified": True,
                "baseline_passed": 14,
                "candidate_passed": 24,
                "total": 32,
                "candidate_vs_baseline": {"n10_wins": 11, "n01_losses": 1},
                "environment_lab_passed": True,
                "environment_lab_decision": "ADVANCE_BLIND_LOCKBOX",
                "receipt_sha256": _hex64("a"),
            }
            if include_lockbox
            else None
        ),
        "ledger_status": {
            "prior_campaign_id": "beyond-rules-20261122",
            "prior_campaign_status": "ACTIVE",
            "prior_latest_decision": "ADVANCE",
            "no_advance_streak": 0,
            "no_advance_limit": 5,
        },
        "artifact_digests": [
            {
                "rel_path": "data/evidence/nemotron_rsi_phase3/gen2_receipt.json",
                "sha256": _hex64("b"),
            }
        ],
    }
    return payload


class TestResearchLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `research-lab` Rust binary."""

    def test_01_weight_rsi_confirmed_determinism_seal_and_mcnemar_parity(self) -> None:
        payload = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        with tempfile.TemporaryDirectory(prefix="test-rlb-confirm-") as td:
            out1 = Path(td) / "run-1"
            out2 = Path(td) / "run-2"
            res1 = rlb.gate_rsi_campaign(receipt_payload=payload, out_dir=out1, fail_on_reject=True)
            res2 = rlb.gate_rsi_campaign(receipt_payload=payload, out_dir=out2, fail_on_reject=True)

            self.assertTrue(res1.ok)
            self.assertEqual(res1.verdict, rlb.VERDICT_WEIGHT_RSI_CONFIRMED)
            self.assertEqual(res1.returncode, 0)
            self.assertTrue(res1.complete_marker_exists)
            self.assertTrue(res1.receipt_seal_verified)
            self.assertTrue(res1.pipeline_valid)
            self.assertTrue(res1.alpha_budget_valid)
            self.assertTrue(res1.dev_calibration_valid)
            self.assertTrue(res1.oof_36_zero_loss_verified)
            self.assertTrue(res1.causal_inheritance_verified)
            self.assertTrue(res1.external_lockbox_confirmed)
            self.assertEqual(res1.failures, [])
            self.assertEqual(len(res1.receipt_sha256), 64)

            # Bit-exact determinism across independent runs
            self.assertEqual(res1.receipt_sha256, res2.receipt_sha256)
            for fname in ("gate_verdict.json", "plain_english_report.md", "vault_note.adoc", "COMPLETE"):
                self.assertEqual((out1 / fname).read_bytes(), (out2 / fname).read_bytes())
                raw_text = (out1 / fname).read_text(encoding="utf-8")
                for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                    self.assertNotIn(forbidden, raw_text)

            # Cross-language exact McNemar parity with readiness_gate.exact_mcnemar_one_sided
            for key, (w, l) in (
                ("g1_vs_g0_eval_confirm", (11, 1)),
                ("g2_vs_g0_eval_confirm", (19, 1)),
                ("final_vs_frozen_g0_eval_confirm", (10, 1)),
                ("final_vs_placebo_eval_confirm", (23, 1)),
                ("external_lockbox_vs_g0", (11, 1)),
            ):
                rust_p = float(res1.contrasts[key]["p_one_sided"])
                py_p = rg.exact_mcnemar_one_sided(w, l)
                self.assertAlmostEqual(rust_p, py_p, places=15)

            # Rust + Python dual seal verification & tamper detection
            verdict_path = out1 / "gate_verdict.json"
            self.assertTrue(rlb.verify_sealed_receipt(verdict_path))

            tampered = Path(td) / "tampered_verdict.json"
            tampered.write_text(
                verdict_path.read_text(encoding="utf-8").replace(
                    "WEIGHT_RSI_CONFIRMED", "HOLD_STAY_DEV"
                ),
                encoding="utf-8",
            )
            self.assertFalse(rlb.verify_gate_receipt_seal(tampered))
            self.assertFalse(rlb.verify_sealed_receipt(tampered))

            # Plain-English report (§8) & AsciiDoc vault note (§6) invariants
            self.assertIn("### Bottom Line", res1.plain_english_report)
            self.assertIn("### How Close Are We to Provable RSI?", res1.plain_english_report)
            self.assertIn("Ledger (`AGENTS.md §2.8`)", res1.plain_english_report)
            self.assertIn("= Vault Note: wave-p3-fork-rsi", res1.vault_note_adoc)
            self.assertIn(":verdict: WEIGHT_RSI_CONFIRMED", res1.vault_note_adoc)
            self.assertIn(res1.receipt_sha256, res1.vault_note_adoc)

    def test_02_ready_for_lockbox_and_replay_refusal_mandatory_for_confirmation(self) -> None:
        # Without lockbox -> READY_FOR_EXTERNAL_LOCKBOX
        ready_payload = _make_passing_receipt(include_lockbox=False)
        res_ready = rlb.gate_rsi_campaign(receipt_payload=ready_payload, fail_on_reject=True)
        self.assertTrue(res_ready.ok)
        self.assertEqual(res_ready.verdict, rlb.VERDICT_READY_FOR_LOCKBOX)
        self.assertFalse(res_ready.external_lockbox_confirmed)
        self.assertTrue(res_ready.causal_inheritance_verified)

        # With lockbox passed BUT 2nd replay NOT refused -> MUST NOT emit WEIGHT_RSI_CONFIRMED!
        no_replay_payload = _make_passing_receipt(include_lockbox=True, replay_refused=False)
        res_hold = rlb.gate_rsi_campaign(receipt_payload=no_replay_payload, fail_on_reject=False)
        self.assertFalse(res_hold.ok)
        self.assertEqual(res_hold.verdict, rlb.VERDICT_HOLD_STAY_DEV)
        self.assertFalse(res_hold.external_lockbox_confirmed)
        self.assertTrue(res_hold.receipt_seal_verified)
        codes = [f["code"] for f in res_hold.failures]
        self.assertIn("E_LOCKBOX_REPLAY_REFUSAL_UNVERIFIED", codes)

        with self.assertRaises(rlb.ResearchLabGateError) as ctx:
            rlb.gate_rsi_campaign(receipt_payload=no_replay_payload, fail_on_reject=True)
        self.assertEqual(ctx.exception.result.verdict, rlb.VERDICT_HOLD_STAY_DEV)

    def test_03_void_defects_and_oof36_regression_fail_closed(self) -> None:
        # 1. existing_campaign_alpha_spent != 0.0 -> VOID_HARNESS_DEFECT + absent COMPLETE
        bad_alpha = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        bad_alpha["alpha_budget"]["existing_campaign_alpha_spent"] = 0.005
        res_alpha = rlb.gate_rsi_campaign(receipt_payload=bad_alpha, fail_on_reject=False)
        self.assertFalse(res_alpha.ok)
        self.assertEqual(res_alpha.verdict, rlb.VERDICT_VOID_HARNESS_DEFECT)
        self.assertEqual(res_alpha.returncode, 3)
        self.assertFalse(res_alpha.complete_marker_exists)
        self.assertIn("E_EXISTING_CAMPAIGN_ALPHA_SPENT", [f["code"] for f in res_alpha.failures])

        # 2. Rule-kill > 25% -> VOID_HARNESS_DEFECT
        bad_rk = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        bad_rk["dev_calibration"]["rule_kill_passed"] = 14
        bad_rk["dev_calibration"]["rule_kill_total"] = 48
        res_rk = rlb.gate_rsi_campaign(receipt_payload=bad_rk, fail_on_reject=False)
        self.assertEqual(res_rk.verdict, rlb.VERDICT_VOID_HARNESS_DEFECT)
        self.assertIn("E_VOID_RULE_SOLVABLE", [f["code"] for f in res_rk.failures])

        # 3. Baseline DEV rate outside 15%-70% -> VOID_HARNESS_DEFECT
        bad_band = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        bad_band["dev_calibration"]["baseline_dev_passed"] = 4
        bad_band["dev_calibration"]["baseline_dev_total"] = 48
        res_band = rlb.gate_rsi_campaign(receipt_payload=bad_band, fail_on_reject=False)
        self.assertEqual(res_band.verdict, rlb.VERDICT_VOID_HARNESS_DEFECT)
        self.assertIn("E_VOID_BASELINE_BAND_OUT_OF_RANGE", [f["code"] for f in res_band.failures])

        # 4. OOF_36 1 gross loss -> HOLD_STAY_DEV
        bad_oof = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        bad_oof["g2"]["arm"]["oof_36"]["gross_losses"] = 1
        bad_oof["g2"]["arm"]["oof_36"]["passed"] = 35
        res_oof = rlb.gate_rsi_campaign(receipt_payload=bad_oof, fail_on_reject=False)
        self.assertEqual(res_oof.verdict, rlb.VERDICT_HOLD_STAY_DEV)
        self.assertFalse(res_oof.oof_36_zero_loss_verified)
        self.assertIn("E_OOF36_RETENTION_LOSS", [f["code"] for f in res_oof.failures])

    def test_04_aggregate_only_firewall_and_render_subcommand(self) -> None:
        # Non-aggregate trajectory key must be rejected before evaluation
        poisoned = copy.deepcopy(_make_passing_receipt(include_lockbox=False))
        poisoned["eval_rows"] = [{"task_id": "t0", "raw_output": "fn leak() {}"}]
        res = rlb.gate_rsi_campaign(receipt_payload=poisoned, fail_on_reject=False)
        self.assertFalse(res.ok)
        self.assertNotEqual(res.returncode, 0)
        self.assertFalse(res.complete_marker_exists)
        self.assertIn("eval_rows", res.stderr)

        # Host-local path leak in scope_qualifier must be rejected before writing disk
        leaked_path = copy.deepcopy(_make_passing_receipt(include_lockbox=False))
        leaked_path["scope_qualifier"] = "Leaked /workspace/private/receipt.json"
        res_path = rlb.gate_rsi_campaign(receipt_payload=leaked_path, fail_on_reject=False)
        self.assertFalse(res_path.ok)
        self.assertFalse(res_path.complete_marker_exists)
        self.assertIn("/home/", res_path.stderr)

        # Standalone render_rsi_report helper emits both Markdown and AsciiDoc cleanly
        clean = _make_passing_receipt(include_lockbox=True, replay_refused=True)
        md = rlb.render_rsi_report(receipt_payload=clean, fmt="markdown")
        adoc = rlb.render_rsi_report(receipt_payload=clean, fmt="asciidoc")
        self.assertIn("WEIGHT_RSI_CONFIRMED", md)
        self.assertIn("= Vault Note: wave-p3-fork-rsi", adoc)


if __name__ == "__main__":
    unittest.main()
