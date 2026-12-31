"""Behavioral & wiring unit tests for 100x RSI + Meta-RSI v6 (Blind-Spot Elimination Edition)
coordinator wiring in `open_ended_rsi_stage.py` and `shift_left_verifier.py`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import open_ended_rsi_stage as oers  # noqa: E402
import shift_left_verifier as slv  # noqa: E402


class TestV6RsiStageWiring(unittest.TestCase):
    def test_v6_resolve_proposal_max_tokens_precedence(self) -> None:
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V6": "1"}), 4096)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V6": "1", "RSI_100X_V4": "1"}), 4096)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V4": "1"}), 3072)

    def test_f1_materialize_eval_for_solved_families_symmetric_union_and_zero_overlap(self) -> None:
        """F1 behavioral test: when only 1 of 3 families solves across G_next U frozen_G0,
        re-allocates all 36 EVAL + 6 anchor variants to the active family with 0% DEV overlap."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            base_ref = (
                "/// @pre arg_bounds 0 0 1000\n"
                "pub fn noble_ep59_demo(x: i64) -> i64 {\n"
                "    let P_A: u64 = 19u64;\n"
                "    let P_B: u64 = 7u64;\n"
                "    let mut acc: u64 = (x as u64).wrapping_mul(P_A).wrapping_add(P_B);\n"
                "    acc as i64\n"
                "}\n"
            )
            fams_meta = [
                {
                    "family_id": f"fam_{i}",
                    "task_id": f"sp_ep059_00{i}_demo",
                    "domain": "graph_queue_sched",
                    "fn_name": "noble_ep59_demo",
                    "signature": "pub fn noble_ep59_demo(x: i64) -> i64",
                    "spec": "Compute stateful hash mixing x with parameters P_A and P_B using wrapping multiplication and addition.",
                    "ref_code_source": base_ref,
                    "require_ct": False,
                    "require_pre_count": 1,
                    "epoch_index": 59,
                    "used_param_pairs": [[19, 7], [21, 9]],
                }
                for i in range(3)
            ]
            (ws / "selected_families_meta.json").write_text(
                json.dumps({"schema": "rsi-lab.v6-selected-families.v1", "epoch_index": 59, "families": fams_meta}),
                encoding="utf-8",
            )
            # Only fam_1 solved (in frozen_G0!) -> verifies symmetric union G_next U frozen_G0!
            (ws / "sft_g_next.jsonl").write_text("", encoding="utf-8")
            (ws / "sft_frozen.jsonl").write_text(
                json.dumps({"task_id": "sp_ep059_001_demo_v00", "family_id": "fam_1"}) + "\n",
                encoding="utf-8",
            )
            (ws / "frontier_dev.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "sp_ep059_001_demo_v00",
                        "family_id": "fam_1",
                        "prompt": "DEV_PROMPT_0",
                        "spec_sha256": "dev_sha_0",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ws / "frontier_eval.jsonl").write_text(
                json.dumps({"task_id": "old_eval_0", "family_id": "fam_0"}) + "\n",
                encoding="utf-8",
            )
            (ws / "frontier_anchor_next.jsonl").write_text(
                json.dumps({"task_id": "old_anc_0", "family_id": "fam_0"}) + "\n",
                encoding="utf-8",
            )

            class _FakeVT:
                def __init__(self, tid: str, spec: str) -> None:
                    self._tid = tid
                    self._spec = spec

                def to_dict(self) -> dict[str, object]:
                    return {
                        "task_id": self._tid,
                        "prompt": f"PROMPT::{self._tid}::{self._spec[:40]}",
                        "spec": self._spec,
                        "spec_sha256": f"sha::{self._tid}",
                        "fn_name": "noble_ep59_demo",
                        "domain": "graph_queue_sched",
                    }

            def _fake_verify(prop, *, task_id, epoch_index, noble_bin="", verifier_pool=None, **kw):
                return _FakeVT(task_id, prop.spec), "OK"

            class _DummyPool:
                def __init__(self, *a, **kw) -> None:
                    pass

                def close(self) -> None:
                    pass

            args = argparse.Namespace(
                ws=str(ws),
                noble_bin="/opt/sandbox/noble",
                target_eval_total=36,
                anchor_next_total=6,
            )
            with mock.patch.object(oers.oef, "verify_noble_proposal_with_compiler", side_effect=_fake_verify), mock.patch.object(
                slv, "ThreadSafeNobleVerifierPool", _DummyPool
            ):
                rc = oers.cmd_materialize_eval_for_solved_families(args)
            self.assertEqual(rc, 0)
            summary = json.loads((ws / "materialize_eval_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "MATERIALIZED_ACTIVE_FAMILIES")
            self.assertEqual(summary["active_families"], ["fam_1"])
            self.assertEqual(summary["eval_count"], 36)
            self.assertEqual(summary["anchor_next_count"], 6)
            self.assertEqual(summary["dev_eval_overlap"], 0)
            eval_rows = [json.loads(l) for l in (ws / "frontier_eval.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual(len(eval_rows), 36)
            self.assertTrue(all(r["family_id"] == "fam_1" for r in eval_rows))
            # Verify none of the materialized pairs reused DEV pairs [19, 7] or [21, 9]
            # AND strictly match DEV parameter distribution [7, 63] odd x [3, 31] (Stage-0 B2)!
            for r in eval_rows:
                pp = r.get("param_pair")
                self.assertNotIn(pp, ([19, 7], [21, 9]))
                self.assertTrue(7 <= pp[0] <= 63 and (pp[0] % 2 == 1))
                self.assertTrue(3 <= pp[1] <= 31)

            # Stage-0 B3: verify RSI_DEFERRED_EVAL_EXPANSION=0 acts as explicit opt-out
            with mock.patch.dict("os.environ", {"RSI_DEFERRED_EVAL_EXPANSION": "0"}):
                rc_skip = oers.cmd_materialize_eval_for_solved_families(args)
            self.assertEqual(rc_skip, 0)
            self.assertEqual(
                json.loads((ws / "materialize_eval_summary.json").read_text(encoding="utf-8"))["status"],
                "SKIPPED_OPT_OUT_ENV",
            )

    def test_f1_materialize_eval_keeps_existing_when_all_families_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            fams_meta = [{"family_id": "fam_0"}, {"family_id": "fam_1"}]
            (ws / "selected_families_meta.json").write_text(
                json.dumps({"epoch_index": 59, "families": fams_meta}), encoding="utf-8"
            )
            (ws / "sft_g_next.jsonl").write_text(
                json.dumps({"family_id": "fam_0"}) + "\n" + json.dumps({"family_id": "fam_1"}) + "\n",
                encoding="utf-8",
            )
            (ws / "sft_frozen.jsonl").write_text("", encoding="utf-8")
            (ws / "frontier_eval.jsonl").write_text(json.dumps({"task_id": "orig"}) + "\n", encoding="utf-8")
            args = argparse.Namespace(ws=str(ws), noble_bin="/opt/sandbox/noble", target_eval_total=36, anchor_next_total=6)
            rc = oers.cmd_materialize_eval_for_solved_families(args)
            self.assertEqual(rc, 0)
            summary = json.loads((ws / "materialize_eval_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "KEPT_EXISTING_ALL_ACTIVE")
            self.assertIn("orig", (ws / "frontier_eval.jsonl").read_text(encoding="utf-8"))

    def test_v6_wiring_guards_and_strict_default_off_parity(self) -> None:
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        # F2 adaptive frontier
        self.assertIn("v6af.compute_dev_domain_weights(", src)
        self.assertIn("v6af.resolve_v6_frontier_temp(", src)
        self.assertIn("v6af.choose_v6_complexity_tier(", src)
        # F3 verified DEV skill bank & 3W:0L donor admission
        self.assertIn("v6dsb.build_verified_dev_skill_bank(", src)
        self.assertIn("v6dsb.select_domain_matched_bank_rows(", src)
        self.assertIn("v6dsb.mine_all_task_compiler_trap_pairs(", src)
        self.assertIn("allow_clean_zero_loss_min_wins=(3 if _mode_100x_v6_fin else None)", src)
        # F4 crossover + F6 adaptive phase 2
        self.assertIn('mode_m == "crossover_drafts"', src)
        self.assertIn("v6af.plan_adaptive_phase2_turns(", src)
        # CLI parser registration
        parser = oers.build_parser()
        ns = parser.parse_args(["materialize-eval-for-solved-families", "--ws", "/opt/sandbox/ws"])
        self.assertEqual(ns.cmd, "materialize-eval-for-solved-families")
        self.assertEqual(ns.target_eval_total, 36)
        self.assertEqual(ns.anchor_next_total, 6)


if __name__ == "__main__":
    unittest.main()
