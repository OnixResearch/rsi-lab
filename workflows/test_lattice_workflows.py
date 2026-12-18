#!/usr/bin/env python3
"""Automated end-to-end verification of rsi-lab's typed Lattice Nickel workflows.

Exercises the REAL compiled `lattice` binary (`lattice import`, `lattice export`,
`lattice run --allow-local-effects --env ...`, and `lattice workflow-exchange serve`)
against:
  - workflows/nemotron-phase1-bootstrap.ncl (local + workflow-exchange with #50b consumer_ref)
  - workflows/nemotron-phase3-fork-rsi.ncl (both PROMOTE and fail-closed HOLD paths)
  - workflows/lattice-self-improve.ncl (both PASS and FAIL paths proving #42 physical branch skip)

Skips gracefully only if the compiled `lattice` binary is not present.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WORKFLOWS_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORKFLOWS_DIR.parent
RUNNER = WORKFLOWS_DIR / "run-lattice-rsi.sh"
SELF_IMPROVE_SCRIPT = WORKFLOWS_DIR / "steps" / "lattice_self_improve.py"


def _find_lattice_bin() -> Path | None:
    candidates = [
        os.environ.get("LATTICE_BIN", ""),
        str(Path.home() / ".cargo-target" / "lattice" / "release" / "lattice"),
        str(Path.home() / ".cargo-target" / "lattice" / "debug" / "lattice"),
        shutil.which("lattice") or "",
        "/workspace/git/OnixResearch/lattice/target/release/lattice",
        "/workspace/git/OnixResearch/lattice/target/debug/lattice",
    ]
    for raw in candidates:
        if raw and Path(raw).is_file() and os.access(raw, os.X_OK):
            return Path(raw)
    return None


def _find_exchange_client_bin() -> Path | None:
    candidates = [
        os.environ.get("LATTICE_EXCHANGE_CLIENT_BIN", ""),
        str(Path.home() / ".cargo-target" / "lattice-exchange-client" / "release" / "rsi-lattice-exchange-client"),
        str(Path.home() / ".cargo-target" / "lattice-exchange-client" / "debug" / "rsi-lattice-exchange-client"),
        shutil.which("rsi-lattice-exchange-client") or "",
    ]
    for raw in candidates:
        if raw and Path(raw).is_file() and os.access(raw, os.X_OK):
            return Path(raw)
    return None


class TestLatticeRSIWorkflows(unittest.TestCase):
    lattice_bin: Path | None = None
    client_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_lattice_bin()
        cls.client_bin = _find_exchange_client_bin()
        if cls.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found (set LATTICE_BIN)")

    def _run_runner(
        self,
        workflow: str,
        workspace: Path,
        mode: str = "exchange",
        extra_env: dict[str, str] | None = None,
    ) -> dict:
        if mode == "exchange" and self.client_bin is None:
            self.skipTest("compiled `rsi-lattice-exchange-client` binary not found")
        env = os.environ.copy()
        env["LATTICE_BIN"] = str(self.lattice_bin)
        if self.client_bin is not None:
            env["LATTICE_EXCHANGE_CLIENT_BIN"] = str(self.client_bin)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [str(RUNNER), "--workflow", workflow, "--mode", mode, "--workspace", str(workspace)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"run-lattice-rsi.sh --workflow {workflow} --mode {mode} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        return json.loads(proc.stdout)

    def test_import_and_direct_run_fails_closed_without_authority(self) -> None:
        """Verify all 3 .ncl workflows import cleanly and bare `lattice run --output json` fails closed."""
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-import-test-") as td:
            tmp = Path(td)
            cfg = tmp / "config.ncl"
            init = subprocess.run(
                [str(self.lattice_bin), "--config", str(cfg), "--init"],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(init.returncode, 0, init.stderr)
            cfg.write_text(
                cfg.read_text(encoding="utf-8").replace('data_dir = "~/.lattice"', f'data_dir = "{tmp / "data"}"'),
                encoding="utf-8",
            )
            for wf_file in (
                WORKFLOWS_DIR / "nemotron-phase1-bootstrap.ncl",
                WORKFLOWS_DIR / "nemotron-phase3-fork-rsi.ncl",
                WORKFLOWS_DIR / "lattice-self-improve.ncl",
                WORKFLOWS_DIR / "nemotron-lab-flywheel.ncl",
                WORKFLOWS_DIR / "nemotron-phase3-seal-verdict.ncl",
                WORKFLOWS_DIR / "nemotron-phase3b-synthesis-rsi.ncl",
            ):
                imp = subprocess.run(
                    [str(self.lattice_bin), "--config", str(cfg), "import", str(wf_file)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(imp.returncode, 0, f"import {wf_file.name} failed: {imp.stderr}")

            # Bare `lattice run` without `--allow-local-effects` must still fail closed
            direct = subprocess.run(
                [str(self.lattice_bin), "--config", str(cfg), "run", "nemotron-phase1-bootstrap", "--output", "json"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(direct.returncode, 0)
            summary = json.loads(direct.stdout)
            self.assertEqual(summary["workflow_name"], "nemotron-phase1-bootstrap")
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["failures"], 1)

    def test_phase1_bootstrap_direct_local_run_allow_local_effects(self) -> None:
        """Prove Lattice #51 (`lattice run --allow-local-effects --env ...`) + #49 live on phase1."""
        with tempfile.TemporaryDirectory(prefix="lattice-p1-local-") as td:
            ws = Path(td)
            res = self._run_runner("phase1", ws, mode="local")
            self.assertEqual(res["mode"], "local")
            run = res["runs"]["nemotron-phase1-bootstrap"]
            obs = run["lattice_observation"]
            summary = run["summary"]

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["completed"], 6)
            self.assertEqual(obs["node_count"], 6)
            self.assertEqual(summary["pipeline_verdict"], "PHASE1_PIPELINE_PASS")
            self.assertEqual(summary["teacher_calls"], 0)
            self.assertEqual(summary["noble_repo_writes"], 0)

    def test_phase1_bootstrap_end_to_end_live_lattice_exchange_50b(self) -> None:
        """Run nemotron-phase1-bootstrap.ncl live through workflow-exchange with #50b consumer_ref (kiln: None)."""
        with tempfile.TemporaryDirectory(prefix="lattice-p1-e2e-") as td:
            ws = Path(td)
            res = self._run_runner("phase1", ws, mode="exchange")
            run = res["runs"]["nemotron-phase1-bootstrap"]
            obs = run["lattice_observation"]
            summary = run["summary"]

            self.assertTrue(obs["terminal"])
            self.assertTrue(obs["successful"])
            self.assertEqual(obs["state"], "completed")
            self.assertEqual(len(obs["nodes"]), 6)
            self.assertTrue(all(n["state"] == "completed" and n["successful"] for n in obs["nodes"]))

            self.assertEqual(summary["pipeline_verdict"], "PHASE1_PIPELINE_PASS")
            self.assertEqual(summary["teacher_calls"], 0)
            self.assertEqual(summary["noble_repo_writes"], 0)
            self.assertEqual(summary["data_lab"]["verdict"], "PASS")
            self.assertEqual(summary["data_lab"]["cross_split_overlap_count"], 0)
            self.assertEqual(summary["data_lab"]["nwsp_hygiene_violation_count"], 0)
            self.assertTrue(summary["trace_lab"]["valid"])
            self.assertEqual(summary["noble_parity"]["status"], "PASS")
            self.assertTrue(summary["noble_parity"]["noble_repo_untouched"])
            self.assertTrue(summary["readiness"]["sha256_valid"])
            self.assertTrue((ws / "phase1" / "phase1_scorecard.md").is_file())

    def test_lattice_self_improve_pass_path_live(self) -> None:
        """Run lattice-self-improve.ncl PASS path via direct `lattice run --allow-local-effects`."""
        with tempfile.TemporaryDirectory(prefix="lattice-si-pass-") as td:
            ws = Path(td)
            res = self._run_runner(
                "self-improve",
                ws,
                mode="local",
                extra_env={"LATTICE_SELF_IMPROVE_MODE": "dry_run", "LATTICE_FORCE_GATE_FAIL": "0"},
            )
            run = res["runs"]["lattice-self-improve"]
            obs = run["lattice_observation"]
            si_dir = ws / "self-improve"

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 12)

            plan = json.loads((si_dir / "triage_plan.json").read_text(encoding="utf-8"))
            self.assertTrue(plan["disjoint_verified"])
            self.assertEqual(plan["file_overlap_count"], 0)
            self.assertEqual(sorted(plan["slices"].keys()), ["slice_0", "slice_1", "slice_2"])

            for wname in ("worker-engine", "worker-cli", "worker-dx"):
                wrec = json.loads((si_dir / "workers" / f"{wname}.json").read_text(encoding="utf-8"))
                self.assertEqual(wrec["status"], "PASS")
                self.assertEqual(wrec["outside_slice_writes"], 0)

            gate = json.loads((si_dir / "gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["verdict"], "PASS")

            # Physical branch execution proofs (#42): PASS executes publish & skips cleanup-fail
            self.assertTrue((si_dir / "publish_executed.marker").is_file())
            self.assertFalse((si_dir / "cleanup_fail_executed.marker").exists())
            self.assertTrue((si_dir / "pr_artifact.json").is_file())
            self.assertTrue((si_dir / "promotion_receipt.json").is_file())
            self.assertFalse((si_dir / "mneme_failure_diagnostic.adoc").exists())
            self.assertFalse((si_dir / "worktree").exists(), "worktree must be pruned after publish")

            pr_art = json.loads((si_dir / "pr_artifact.json").read_text(encoding="utf-8"))
            self.assertFalse(pr_art["pushed_to_main"])
            self.assertFalse(pr_art["host_binary_overwritten"])

            outcome = json.loads((si_dir / "outcome.json").read_text(encoding="utf-8"))
            self.assertEqual(outcome["branch"], "pass")
            self.assertTrue(outcome["pr_branch_created"])
            self.assertTrue(outcome["cleanup_completed"])

            # Verify summary receipt (either emitted by node 11 or directly checked)
            summary = run["summary"]
            if summary is None:
                proc = subprocess.run(
                    ["python3", str(SELF_IMPROVE_SCRIPT), "summary", "--workspace", str(si_dir)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                summary = json.loads(proc.stdout)
            self.assertEqual(summary["mode"], "dry_run")
            self.assertEqual(summary["candidate_verdict"], "PASS")
            self.assertTrue(summary["pr_branch_created"])
            self.assertTrue(summary["cleanup_completed"])
            self.assertTrue(summary["host_binary_untouched"])
            self.assertEqual(summary["noble_repo_writes"], 0)

    def test_lattice_self_improve_fail_path_physically_skips_publish(self) -> None:
        """Run lattice-self-improve.ncl FAIL path proving #42 physically skips publish-pr-and-release."""
        with tempfile.TemporaryDirectory(prefix="lattice-si-fail-") as td:
            ws = Path(td)
            res = self._run_runner(
                "self-improve",
                ws,
                mode="local",
                extra_env={"LATTICE_SELF_IMPROVE_MODE": "dry_run", "LATTICE_FORCE_GATE_FAIL": "1"},
            )
            run = res["runs"]["lattice-self-improve"]
            obs = run["lattice_observation"]
            si_dir = ws / "self-improve"

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 12)

            gate = json.loads((si_dir / "gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["verdict"], "FAIL")

            # CRITICAL: publish-pr-and-release must NEVER execute and create ZERO PR artifacts!
            self.assertFalse(
                (si_dir / "publish_executed.marker").exists(),
                "FAIL path must physically skip publish-pr-and-release!",
            )
            self.assertFalse((si_dir / "pr_artifact.json").exists(), "FAIL path must create ZERO PR artifacts!")
            self.assertFalse((si_dir / "promotion_receipt.json").exists())

            # FAIL branch must archive Mneme diagnostic + prune worktree + release claim
            self.assertTrue((si_dir / "cleanup_fail_executed.marker").is_file())
            self.assertTrue((si_dir / "mneme_failure_diagnostic.adoc").is_file())
            self.assertTrue((si_dir / "failure_diagnostic.json").is_file())
            self.assertFalse((si_dir / "worktree").exists(), "worktree must be pruned on FAIL")

            outcome = json.loads((si_dir / "outcome.json").read_text(encoding="utf-8"))
            self.assertEqual(outcome["branch"], "fail")
            self.assertFalse(outcome["pr_branch_created"])
            self.assertTrue(outcome["cleanup_completed"])

            summary = run["summary"]
            if summary is None:
                proc = subprocess.run(
                    ["python3", str(SELF_IMPROVE_SCRIPT), "summary", "--workspace", str(si_dir)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                summary = json.loads(proc.stdout)
            self.assertEqual(summary["candidate_verdict"], "FAIL")
            self.assertFalse(summary["publish_branch_executed"])
            self.assertTrue(summary["failure_branch_executed"])
            self.assertFalse(summary["pr_artifact_exists"])
            self.assertFalse(summary["pr_branch_created"])
            self.assertTrue(summary["cleanup_completed"])
            self.assertTrue(summary["host_binary_untouched"])

    def test_phase3_fork_rsi_promote_and_blind_lockbox_live_local(self) -> None:
        """Run nemotron-phase3-fork-rsi.ncl live (PROMOTE path + single-use lockbox + 2nd replay refusal)."""
        with tempfile.TemporaryDirectory(prefix="lattice-p3-promote-") as td:
            ws = Path(td)
            res = self._run_runner("phase3", ws, mode="local")
            run = res["runs"]["nemotron-phase3-fork-rsi"]
            obs = run["lattice_observation"]
            p3_dir = ws / "phase3"

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 8)

            gate = json.loads((p3_dir / "gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["decision"], "PROMOTE")
            lockbox = json.loads((p3_dir / "lockbox.json").read_text(encoding="utf-8"))
            self.assertEqual(lockbox["status"], "LOCKBOX_PASS")
            self.assertTrue(lockbox["second_replay_refused"])
            self.assertTrue((p3_dir / "lockbox").is_dir())

    def test_phase3_fork_rsi_hold_path_never_spends_lockbox(self) -> None:
        """Verify fail-closed HOLD path on placebo_attempt never mints or spends the blind lockbox."""
        with tempfile.TemporaryDirectory(prefix="lattice-p3-hold-") as td:
            ws = Path(td)
            res = self._run_runner(
                "phase3",
                ws,
                mode="local",
                extra_env={"RSI_OFFLINE_SCENARIO": "placebo_attempt"},
            )
            run = res["runs"]["nemotron-phase3-fork-rsi"]
            obs = run["lattice_observation"]
            p3_dir = ws / "phase3"

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            gate = json.loads((p3_dir / "gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["decision"], "HOLD")
            lockbox = json.loads((p3_dir / "lockbox.json").read_text(encoding="utf-8"))
            self.assertEqual(lockbox["status"], "HELD_FAIL_CLOSED")
            self.assertFalse((p3_dir / "lockbox").exists(), "HOLD path must NEVER mint single-use lockbox!")

    def test_eight_lab_flywheel_promote_path_live(self) -> None:
        """Run nemotron-lab-flywheel.ncl live across ALL 8 compiled Rust *-lab binaries (PROMOTE + Merge(First))."""
        with tempfile.TemporaryDirectory(prefix="lattice-fw-promote-") as td:
            ws = Path(td)
            res = self._run_runner(
                "lab-flywheel",
                ws,
                mode="local",
                extra_env={"RSI_FLYWHEEL_SCENARIO": "promote"},
            )
            run = res["runs"]["nemotron-lab-flywheel"]
            obs = run["lattice_observation"]
            fw_dir = ws / "lab-flywheel"
            summary = run["summary"]

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 15)
            # 14/15 nodes execute (record-hold-diagnostic physically skipped; join-verdict + flywheel-summary run!)
            self.assertEqual(obs["completed"], 14)
            self.assertIsNotNone(summary, "flywheel-summary must execute downstream of Merge(First)")
            self.assertTrue(summary["all_eight_labs_wired"])
            self.assertEqual(summary["labs_verified_count"], 8)
            self.assertEqual(summary["decision"], "PROMOTE")
            self.assertEqual(summary["research_verdict"], "WEIGHT_RSI_CONFIRMED")
            self.assertTrue(summary["publish_branch_executed"])
            self.assertFalse(summary["hold_branch_executed"])
            self.assertTrue((fw_dir / "flywheel_report.md").is_file())
            self.assertTrue((fw_dir / "flywheel_mneme_note.adoc").is_file())
            self.assertTrue(summary["labs"]["environment_lab"]["second_replay_refused"])
            self.assertTrue(summary["labs"]["environment_lab"]["calibration_passed"])
            self.assertEqual(summary["labs"]["compiler_lab"]["discrepancy_count"], 0)
            self.assertTrue(summary["labs"]["systems_lab"]["ok"])
            self.assertTrue(summary["labs"]["inference_lab"]["ok"])
            self.assertTrue(summary["labs"]["memory_lab"]["ok"])
            self.assertTrue(summary["labs"]["trace_lab"]["clean"])

    def test_eight_lab_flywheel_hold_path_physically_skips_publish_and_joins_summary(self) -> None:
        """Run nemotron-lab-flywheel.ncl HOLD path proving physical skip of publish AND Merge(First) summary execution."""
        with tempfile.TemporaryDirectory(prefix="lattice-fw-hold-") as td:
            ws = Path(td)
            res = self._run_runner(
                "lab-flywheel",
                ws,
                mode="local",
                extra_env={"RSI_FLYWHEEL_SCENARIO": "hold"},
            )
            run = res["runs"]["nemotron-lab-flywheel"]
            obs = run["lattice_observation"]
            fw_dir = ws / "lab-flywheel"
            summary = run["summary"]

            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertEqual(obs["node_count"], 15)
            self.assertEqual(obs["completed"], 14)
            self.assertIsNotNone(summary, "flywheel-summary must execute downstream of Merge(First) on HOLD too")
            self.assertEqual(summary["decision"], "HOLD")
            self.assertEqual(summary["branch"], "hold")
            self.assertFalse(summary["publish_branch_executed"])
            self.assertTrue(summary["hold_branch_executed"])
            self.assertFalse((fw_dir / "flywheel_report.md").exists())
            self.assertFalse((fw_dir / "flywheel_mneme_note.adoc").exists())


if __name__ == "__main__":
    unittest.main()
