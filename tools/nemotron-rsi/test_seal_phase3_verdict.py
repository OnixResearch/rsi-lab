#!/usr/bin/env python3
"""End-to-end live Lattice DAG tests for `workflows/nemotron-phase3-seal-verdict.ncl`.

Executes the REAL compiled `lattice` binary invoking the REAL compiled Rust
`data-lab` and `research-lab` binaries directly from Lattice DAG nodes on BOTH:
  1. `WEIGHT_RSI_CONFIRMED` path (renders Markdown + AsciiDoc Mneme note, skips HOLD branch, joins via Merge(First))
  2. `HOLD_STAY_DEV` path (renders Markdown only, physically skips CONFIRMED branch, joins via Merge(First))
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
_RUNNER = _REPO_ROOT / "workflows" / "run-lattice-rsi.sh"
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import seal_phase3_verdict as spv  # noqa: E402


def _hex64(ch: str) -> str:
    return ch * 64


def _make_task_map(prefix: str, total: int, passed_indices: set[int]) -> dict[str, bool]:
    return {f"{prefix}-{i:03d}": (i in passed_indices) for i in range(total)}


def _find_lattice_bin() -> Path | None:
    for raw in (
        os.environ.get("LATTICE_BIN", ""),
        str(Path.home() / ".cargo-target" / "lattice" / "release" / "lattice"),
        str(Path.home() / ".cargo-target" / "lattice" / "debug" / "lattice"),
        shutil.which("lattice") or "",
    ):
        if raw and Path(raw).is_file() and os.access(raw, os.X_OK):
            return Path(raw)
    return None


class TestPhase3SealVerdictLatticeDAG(unittest.TestCase):
    lattice_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_lattice_bin()
        if cls.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found")

    def _populate_mock_ws(self, ws: Path, *, strong_controls: bool = True) -> None:
        g0_guard = _make_task_map("p3-grd", 48, set(range(18)))
        g1_guard = _make_task_map("p3-grd", 48, set(range(24)))
        g2_guard = _make_task_map("p3-grd", 48, set(range(30)))

        g0_confirm = _make_task_map("p3-evc", 64, set(range(17)))
        g1_confirm = _make_task_map("p3-evc", 64, set(range(23)))
        g2_confirm = _make_task_map("p3-evc", 64, set(range(36)))
        frozen_confirm = _make_task_map("p3-evc", 64, set(range(22 if strong_controls else 35)))
        placebo_confirm = _make_task_map("p3-evc", 64, set(range(15)))

        oof = {f"oof-{i}": (i < 34) for i in range(36)}
        trunc = {"answer_trunc_rate": 0.0, "think_trunc_rate": 0.0, "total_calls": 64}

        (ws / "stage_baseline.json").write_text(
            json.dumps(
                {
                    "g0_pid": 1001,
                    "g0_index_sha": _hex64("0"),
                    "rule_kill_control": {"dev_guard": {"passed": 3, "n_tasks": 48}},
                    "g0_guard": {"n_tasks": 48, "passed": 18, "per_task_ok": g0_guard, "truncation": trunc},
                    "g0_confirm": {"n_tasks": 64, "passed": 17, "per_task_ok": g0_confirm, "truncation": trunc},
                    "g0_oof": {"passed": 34, "total": 36, "per_id_ok": oof},
                }
            ),
            encoding="utf-8",
        )
        (ws / "gen1_receipt.json").write_text(
            json.dumps(
                {
                    "mine_g1": {"teacher_calls": 0},
                    "build_g1": {
                        "parent_sha_before": _hex64("0"),
                        "clone_sha256": _hex64("1"),
                        "train_receipt": {"optimizer_updates": 20},
                    },
                    "reload_g1": {"pid": 2002},
                    "g1_guard": {"n_tasks": 48, "passed": 24, "per_task_ok": g1_guard, "truncation": trunc},
                    "g1_confirm": {"n_tasks": 64, "passed": 23, "per_task_ok": g1_confirm, "truncation": trunc},
                    "g1_oof": {"passed": 34, "total": 36, "per_id_ok": oof},
                    "g1_oof_gross_losses": 0,
                }
            ),
            encoding="utf-8",
        )
        (ws / "gen2_receipt.json").write_text(
            json.dumps(
                {
                    "mine_g2": {"teacher_calls": 0},
                    "build_g2": {
                        "parent_sha_before": _hex64("1"),
                        "clone_sha256": _hex64("2"),
                        "train_receipt": {"optimizer_updates": 24},
                    },
                    "reload_g2": {"pid": 3003},
                    "g2_guard": {"n_tasks": 48, "passed": 30, "per_task_ok": g2_guard, "truncation": trunc},
                    "g2_confirm": {"n_tasks": 64, "passed": 36, "per_task_ok": g2_confirm, "truncation": trunc},
                    "g2_oof": {"passed": 34, "total": 36, "per_id_ok": oof},
                    "g2_oof_gross_losses": 0,
                }
            ),
            encoding="utf-8",
        )
        (ws / "stage_controls.json").write_text(
            json.dumps(
                {
                    "final_label": "G2",
                    "build_frozen": {"clone_sha256": _hex64("f"), "train_receipt": {"optimizer_updates": 44}},
                    "reload_frozen": {"pid": 4004},
                    "frozen_confirm": {
                        "n_tasks": 64,
                        "passed": 22 if strong_controls else 35,
                        "per_task_ok": frozen_confirm,
                        "truncation": trunc,
                    },
                    "frozen_oof": {"passed": 34, "total": 36, "per_id_ok": oof},
                    "build_placebo": {"clone_sha256": _hex64("e"), "train_receipt": {"optimizer_updates": 44}},
                    "reload_placebo": {"pid": 5005},
                    "placebo_confirm": {"n_tasks": 64, "passed": 15, "per_task_ok": placebo_confirm, "truncation": trunc},
                    "placebo_oof": {"passed": 34, "total": 36, "per_id_ok": oof},
                }
            ),
            encoding="utf-8",
        )
        (ws / "lockbox_verdict.json").write_text(
            json.dumps(
                {
                    "lockbox_id": "nemotron35-rsi-lockbox-test",
                    "seed_domain": "envlab_noble_ssa0_lockbox_v1",
                    "n_tasks": 32,
                    "baseline_label": "G0_star",
                    "candidate_label": "G2",
                    "decision": "ADVANCE_BLIND_LOCKBOX",
                    "passed": True,
                    "replay_refused_verified": True,
                    "aggregate_verdict": {
                        "zero_hidden_vector_leakage": True,
                        "arm_summaries": {
                            "G0_star": {"passed": 10, "total": 32},
                            "G2": {"passed": 22, "total": 32},
                        },
                        "paired_comparison": {"n10_wins": 13, "n01_losses": 1},
                    },
                    "receipt": {"verdict_sha256": _hex64("a")},
                }
            ),
            encoding="utf-8",
        )

    def _run_seal_dag(self, p3_ws: Path, out_ws: Path, vault_out: Path | None = None) -> dict:
        env = os.environ.copy()
        env["LATTICE_BIN"] = str(self.lattice_bin)
        env["RSI_PHASE3_WS"] = str(p3_ws)
        if vault_out is not None:
            env["RSI_VAULT_NOTE_OUT"] = str(vault_out)
        proc = subprocess.run(
            [str(_RUNNER), "--workflow", "phase3-seal", "--mode", "local", "--workspace", str(out_ws)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout)

    def test_lattice_seal_dag_confirmed_path_live(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-seal-pass-") as td:
            root = Path(td)
            p3_ws = root / "p3"
            out_ws = root / "out"
            vault_out = root / "66-vault.adoc"
            p3_ws.mkdir()
            self._populate_mock_ws(p3_ws, strong_controls=True)

            res = self._run_seal_dag(p3_ws, out_ws, vault_out=vault_out)
            run = res["runs"]["nemotron-phase3-seal-verdict"]
            obs = run["lattice_observation"]
            summary = run["summary"]

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 11)
            self.assertEqual(obs["completed"], 10)  # hold branch physically skipped!
            self.assertIsNotNone(summary)
            self.assertEqual(summary["orchestrator"], "lattice:nemotron-phase3-seal-verdict")
            self.assertEqual(summary["research_lab_verdict"], "WEIGHT_RSI_CONFIRMED")
            self.assertTrue(summary["research_lab_seal_verified"])
            self.assertTrue(summary["confirmed_branch_executed"])
            self.assertFalse(summary["hold_branch_executed"])
            self.assertTrue(summary["plain_english_report_present"])
            self.assertTrue(summary["mneme_vault_note_present"])
            self.assertTrue(vault_out.is_file())

    def test_lattice_seal_dag_hold_path_physically_skips_confirmed_branch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-seal-hold-") as td:
            root = Path(td)
            p3_ws = root / "p3"
            out_ws = root / "out"
            vault_out = root / "66-vault.adoc"
            p3_ws.mkdir()
            self._populate_mock_ws(p3_ws, strong_controls=False)

            res = self._run_seal_dag(p3_ws, out_ws, vault_out=vault_out)
            run = res["runs"]["nemotron-phase3-seal-verdict"]
            obs = run["lattice_observation"]
            summary = run["summary"]

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 11)
            self.assertEqual(obs["completed"], 10)  # confirmed branch physically skipped!
            self.assertEqual(summary["research_lab_verdict"], "HOLD_STAY_DEV")
            self.assertTrue(summary["research_lab_seal_verified"])
            self.assertFalse(summary["confirmed_branch_executed"])
            self.assertTrue(summary["hold_branch_executed"])
            self.assertTrue(summary["plain_english_report_present"])
            self.assertFalse(summary["mneme_vault_note_present"])
            self.assertFalse(vault_out.exists(), "HOLD path must NEVER write confirmed vault note!")

    def test_payload_builder_is_pure_and_aggregate_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seal-pure-") as td:
            ws = Path(td)
            self._populate_mock_ws(ws, strong_controls=True)
            payload = spv.build_research_lab_receipt_payload(ws_dir=ws, commit_sha="abc123def456")
            self.assertEqual(payload["teacher_calls"], 0)
            self.assertEqual(payload["alpha_budget"]["existing_campaign_alpha_spent"], 0.0)


if __name__ == "__main__":
    unittest.main()
