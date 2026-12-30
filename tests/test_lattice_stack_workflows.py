"""Verification suite for Lattice ac8b8e40 DAG primitives and multi-lab workflows.

Validates:
  - `lattice lint --strict --json` (fatal_count=0, warning_count=0, validation_diagnostics=[])
  - `lattice import --check` and real store `lattice import --data-dir`
  - `sh -n` and `bash -n` syntax on every exported shell node across all upgraded/new DAGs
    plus existing `workflows/open_ended_meta_rsi_3spark.ncl` (regression guard)
  - Structural invariants for Lattice ac8b8e40 `json_eq`, `else`, `Merge("all")`,
    `Merge("collect")`, and `Merge("settled")` custody joins
  - Live offline `lattice run --allow-local-effects` execution of `gb10-silicon-qual.ncl`
    (both PASS and fail-closed HOLD paths) and `fleet-self-improve-rsi.ncl` (IDLE path),
    without touching any Spark GPU hosts.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / "workflows"

ALL_VERIFIED_WORKFLOWS = (
    "open_ended_meta_rsi_epoch.ncl",
    "open_ended_meta_rsi_campaign.ncl",
    "rsi-noble-hotswap-rlvr.ncl",
    "fleet-self-improve-rsi.ncl",
    "gb10-silicon-qual.ncl",
    "open_ended_meta_rsi_3spark.ncl",
    "mneme-epistemic-audit.ncl",
    "mneme-wave-verify.ncl",
    "onix-stack-sync-and-audit.ncl",
)


def _find_bin(name: str, env_var: str = "") -> str | None:
    candidates = [
        os.environ.get(env_var, "") if env_var else "",
        str(Path.home() / ".local" / "bin" / name),
        shutil.which(name) or "",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _export_nickel(path: Path) -> dict:
    nickel_bin = _find_bin("nickel")
    if nickel_bin is None:
        raise unittest.SkipTest("nickel binary not found")
    cp = subprocess.run(
        [nickel_bin, "export", str(path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        raise AssertionError(f"nickel export failed for {path.name}:\n{cp.stderr}")
    return json.loads(cp.stdout)


class TestLatticeStackWorkflows(unittest.TestCase):
    lattice_bin: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_bin("lattice", "LATTICE_BIN")
        if cls.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found")

    def test_all_upgraded_new_and_3spark_dags_lint_strict_and_import_clean(self) -> None:
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-stack-imp-") as td:
            data_dir = Path(td) / "store"
            for wf_name in ALL_VERIFIED_WORKFLOWS:
                wf_path = WORKFLOWS_DIR / wf_name
                self.assertTrue(wf_path.is_file(), msg=f"missing workflow {wf_path}")

                # 1. `lattice lint --strict --json` must report fatal=0, warnings=0, validation_diagnostics=[]
                lint_cp = subprocess.run(
                    [self.lattice_bin, "lint", "--strict", "--json", str(wf_path)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    lint_cp.returncode,
                    0,
                    msg=f"lattice lint --strict failed on {wf_name}:\n{lint_cp.stdout}\n{lint_cp.stderr}",
                )
                report = json.loads(lint_cp.stdout)
                self.assertEqual(report["schema"], "lattice.lint.v1", msg=wf_name)
                self.assertTrue(report["passed"], msg=f"{wf_name}: {report}")
                self.assertEqual(report["fatal_count"], 0, msg=f"{wf_name}: {report}")
                self.assertEqual(report["warning_count"], 0, msg=f"{wf_name}: {report}")
                self.assertEqual(report["validation_diagnostics"], [], msg=f"{wf_name}: {report}")
                self.assertEqual(report["diagnostics"], [], msg=f"{wf_name}: {report}")

                # 2. `lattice import --check`
                chk_cp = subprocess.run(
                    [self.lattice_bin, "import", "--check", str(wf_path)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    chk_cp.returncode,
                    0,
                    msg=f"lattice import --check failed on {wf_name}:\n{chk_cp.stdout}\n{chk_cp.stderr}",
                )

                # 3. Real store `lattice import --data-dir`
                imp_cp = subprocess.run(
                    [self.lattice_bin, "import", "--data-dir", str(data_dir), str(wf_path)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    imp_cp.returncode,
                    0,
                    msg=f"lattice import failed on {wf_name}:\n{imp_cp.stdout}\n{imp_cp.stderr}",
                )

    def test_all_shell_nodes_pass_sh_n_and_bash_n_syntax_checks(self) -> None:
        for wf_name in ALL_VERIFIED_WORKFLOWS:
            wf_path = WORKFLOWS_DIR / wf_name
            data = _export_nickel(wf_path)
            shell_count = 0
            for cfg in data.get("configs", []):
                if isinstance(cfg, dict) and cfg.get("kind") == "shell":
                    cmd = cfg.get("command", "")
                    self.assertTrue(isinstance(cmd, str) and cmd.strip(), msg=f"{wf_name} node {cfg.get('node_id')}")
                    for sh_bin in ("sh", "bash"):
                        chk = subprocess.run(
                            [sh_bin, "-n", "-c", cmd],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            chk.returncode,
                            0,
                            msg=f"{wf_name} node {cfg.get('node_id')} failed `{sh_bin} -n`:\n{chk.stderr}\nCMD:\n{cmd[:400]}",
                        )
                    shell_count += 1
            self.assertGreaterEqual(shell_count, 4, msg=f"expected >= 4 shell nodes in {wf_name}")

    def test_ac8b8e40_primitives_wired_in_upgraded_and_new_dags(self) -> None:
        # 1. open_ended_meta_rsi_epoch.ncl: `else` fallback + Merge("settled") + env-bound templates
        ep = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_epoch.ncl")
        ep_cfgs = {c["node_id"]: c for c in ep["configs"]}
        self.assertEqual(
            ep_cfgs[10]["condition_branches"],
            [
                {"label": "run_lockbox", "predicate": "eq:RUN_LOCKBOX"},
                {"label": "skip_lockbox", "predicate": "else"},
            ],
        )
        self.assertEqual(ep_cfgs[16]["merge_policy"], "settled")
        for nid in (11, 13, 15, 17):
            self.assertNotIn("{{", ep_cfgs[nid]["command"], msg=f"node {nid} must bind templates via env")
            self.assertTrue(
                any(ev["key"] == "RSI_EPOCH_WS" for ev in ep_cfgs[nid]["env"]),
                msg=f"node {nid} missing RSI_EPOCH_WS env binding",
            )

        # 2. rsi-noble-hotswap-rlvr.ncl: `json_eq:/passed=true` + `else` + Merge("settled")
        rlvr = _export_nickel(WORKFLOWS_DIR / "rsi-noble-hotswap-rlvr.ncl")
        rlvr_cfgs = {c["node_id"]: c for c in rlvr["configs"]}
        self.assertEqual(
            rlvr_cfgs[3]["condition_branches"],
            [
                {"label": "pass", "predicate": "json_eq:/passed=true"},
                {"label": "fail", "predicate": "else"},
            ],
        )
        self.assertEqual(rlvr_cfgs[8]["merge_policy"], "settled")

        # 3. fleet-self-improve-rsi.ncl: json_eq/else + Merge("all") over 3 oracles + Merge("settled")
        fleet = _export_nickel(WORKFLOWS_DIR / "fleet-self-improve-rsi.ncl")
        fleet_cfgs = {c["node_id"]: c for c in fleet["configs"]}
        self.assertEqual(
            fleet_cfgs[2]["condition_branches"],
            [
                {"label": "proposed", "predicate": 'json_eq:/status="proposed"'},
                {"label": "idle", "predicate": "else"},
            ],
        )
        self.assertEqual(fleet_cfgs[8]["merge_policy"], "all")
        self.assertEqual(fleet_cfgs[8]["merge_required_inputs"], ["cairn_mneme", "octet_guard", "unittest"])
        self.assertEqual(
            fleet_cfgs[10]["condition_branches"],
            [
                {"label": "pass", "predicate": "json_eq:/passed=true"},
                {"label": "fail", "predicate": "else"},
            ],
        )
        self.assertEqual(fleet_cfgs[15]["merge_policy"], "settled")
        self.assertIn("--mneme-check", fleet_cfgs[5]["command"])
        self.assertIn("guard", fleet_cfgs[6]["command"])
        self.assertIn("unittest", fleet_cfgs[7]["command"])

        # 4. gb10-silicon-qual.ncl: inference-lab + compiler-lab + Merge("collect") + json_eq/else + Merge("settled")
        gb10 = _export_nickel(WORKFLOWS_DIR / "gb10-silicon-qual.ncl")
        gb10_cfgs = {c["node_id"]: c for c in gb10["configs"]}
        self.assertIn("gb10-fp8-dual-spark", gb10_cfgs[1]["command"])
        self.assertIn("mxfp8_small_m/qualify.py", gb10_cfgs[2]["command"])
        self.assertIn("silicon_qual_manifest.rs", gb10_cfgs[2]["command"])
        self.assertEqual(gb10_cfgs[3]["merge_policy"], "collect")
        self.assertEqual(gb10_cfgs[3]["merge_required_inputs"], ["inference_lab", "compiler_lab"])
        self.assertEqual(
            gb10_cfgs[5]["condition_branches"],
            [
                {"label": "pass", "predicate": "json_eq:/passed=true"},
                {"label": "fail", "predicate": "else"},
            ],
        )
        self.assertEqual(gb10_cfgs[9]["merge_policy"], "settled")

    def _run_lattice_local(
        self,
        wf_name: str,
        workflow_id: str,
        extra_env: dict[str, str],
    ) -> dict:
        assert self.lattice_bin is not None
        wf_path = WORKFLOWS_DIR / wf_name
        with tempfile.TemporaryDirectory(prefix=f"lattice-run-{workflow_id}-") as td:
            data_dir = Path(td) / "store"
            imp = subprocess.run(
                [self.lattice_bin, "import", "--data-dir", str(data_dir), str(wf_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp.returncode, 0, msg=f"import failed: {imp.stderr}")

            cmd = [
                self.lattice_bin,
                "run",
                workflow_id,
                "--data-dir",
                str(data_dir),
                "--allow-local-effects",
                "--output",
                "json",
            ]
            for key, value in sorted(extra_env.items()):
                cmd.extend(["--env", f"{key}={value}"])

            run_cp = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(
                run_cp.returncode,
                0,
                msg=f"lattice run {workflow_id} failed (rc={run_cp.returncode}):\nSTDOUT:\n{run_cp.stdout}\nSTDERR:\n{run_cp.stderr}",
            )
            return json.loads(run_cp.stdout)

    def test_gb10_silicon_qual_live_pass_and_fail_closed_paths(self) -> None:
        ilab_bin = _find_bin("inference-lab", "INFERENCE_LAB_BIN")
        clab_root = Path(os.environ.get("COMPILER_LAB_ROOT", str(Path.home() / "git" / "OnixResearch" / "compiler-lab")))
        if ilab_bin is None or not (clab_root / "src" / "silicon_qual_manifest.rs").is_file():
            self.skipTest("inference-lab binary or compiler-lab checkout missing")

        # PASS path: real inference-lab@1ee9f9b + real compiler-lab@fbb69335 offline check
        with tempfile.TemporaryDirectory(prefix="gb10-qual-pass-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "gb10-silicon-qual.ncl",
                "gb10-silicon-qual",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "RSI_PYTHON_BIN": sys.executable,
                    "GB10_QUAL_WS": str(ws),
                    "INFERENCE_LAB_BIN": ilab_bin,
                    "COMPILER_LAB_ROOT": str(clab_root),
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            verdict = json.loads((ws / "gb10_preflight_verdict.json").read_text(encoding="utf-8"))
            self.assertTrue(verdict["passed"])
            self.assertTrue(verdict["inference_passed"])
            self.assertTrue(verdict["compiler_passed"])
            decision = json.loads((ws / "preflight_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "QUAL_CLEARED")
            self.assertTrue(decision["ready_for_gb10_dispatch"])
            custody = json.loads((ws / "custody_settled.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["settled"])
            self.assertTrue(custody["decision_present"])

        # FAIL-CLOSED path: broken inference-lab binary -> routes via `else` to quarantine + settles custody
        with tempfile.TemporaryDirectory(prefix="gb10-qual-fail-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "gb10-silicon-qual.ncl",
                "gb10-silicon-qual",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "RSI_PYTHON_BIN": sys.executable,
                    "GB10_QUAL_WS": str(ws),
                    "INFERENCE_LAB_BIN": "/nonexistent/inference-lab",
                    "COMPILER_LAB_ROOT": str(clab_root),
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            verdict = json.loads((ws / "gb10_preflight_verdict.json").read_text(encoding="utf-8"))
            self.assertFalse(verdict["passed"])
            self.assertFalse(verdict["inference_passed"])
            self.assertTrue(verdict["compiler_passed"])
            decision = json.loads((ws / "preflight_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "QUAL_HOLD_FAIL_CLOSED")
            self.assertFalse(decision["ready_for_gb10_dispatch"])
            custody = json.loads((ws / "custody_settled.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["settled"])
            self.assertTrue(custody["decision_present"])

    def test_fleet_self_improve_rsi_live_idle_path_and_settled_custody(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fleet-si-idle-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "fleet-self-improve-rsi.ncl",
                "fleet-self-improve-rsi",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "RSI_PYTHON_BIN": sys.executable,
                    "RSI_FLEET_WS": str(ws),
                    "RSI_MNEME_VAULT_DIR": str(Path(td) / "missing-vault"),
                    "RSI_FLEET_DRY_RUN_PROPOSE": "0",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            verdict = json.loads((ws / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["decision"], "halt_idle")
            self.assertFalse(verdict["accepted"])
            custody = json.loads((ws / "custody_settled.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["settled"])
            self.assertTrue(custody["verdict_present"])

    def test_open_ended_meta_rsi_campaign_dry_run_single_and_two_epoch(self) -> None:
        # Single-epoch dry-run: skips Epoch B via `else`, settles custody cleanly
        with tempfile.TemporaryDirectory(prefix="campaign-dry-1-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_dry_1",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            summary = json.loads((ws / "campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_dry_run")

        # Two-epoch dry-run: routes through Epoch B + Mneme Audit B + settled custody
        with tempfile.TemporaryDirectory(prefix="campaign-dry-2-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "meta_epoch_dry_b",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertTrue((ws / "epoch_b.json").is_file())
            self.assertTrue((ws / "mneme_b.json").is_file())

    def test_mneme_wave_verify_clean_and_fail_closed_violation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wave-verify-clean-") as td:
            ws = Path(td) / "ws"
            rcpt = Path(td) / "clean.json"
            rcpt.write_text(json.dumps({"epoch": 38, "verdict": "HOLD", "wins": 10}), encoding="utf-8")
            obs = self._run_lattice_local(
                "mneme-wave-verify.ncl",
                "mneme-wave-verify",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "RSI_WAVE_VERIFY_WS": str(ws),
                    "RSI_WAVE_RECEIPT_JSON": str(rcpt),
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            obs_json = json.loads((ws / "observation.json").read_text(encoding="utf-8"))
            self.assertEqual(obs_json["status"], "CLEAN")

        # Forbidden trajectory key MUST fail closed via `else` -> exit 2!
        with tempfile.TemporaryDirectory(prefix="wave-verify-bad-") as td:
            ws = Path(td) / "ws"
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({"epoch": 38, "eval_rows": [{"secret": 1}]}), encoding="utf-8")
            data_dir = Path(td) / "lattice_data"
            subprocess.run(
                [self.lattice_bin, "import", "--data-dir", str(data_dir), str(WORKFLOWS_DIR / "mneme-wave-verify.ncl")],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
            )
            run_cp = subprocess.run(
                [
                    self.lattice_bin,
                    "run",
                    "mneme-wave-verify",
                    "--data-dir",
                    str(data_dir),
                    "--allow-local-effects",
                    "--env",
                    f"RSI_LAB_ROOT={REPO_ROOT}",
                    "--env",
                    f"RSI_WAVE_VERIFY_WS={ws}",
                    "--env",
                    f"RSI_WAVE_RECEIPT_JSON={bad}",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(run_cp.returncode, 0, "forbidden trajectory key must fail closed!")
            hygiene = json.loads((ws / "01-hygiene.json").read_text(encoding="utf-8"))
            self.assertFalse(hygiene["clean"])
            self.assertIn("eval_rows", hygiene["violations"])

    def test_onix_stack_sync_and_audit_live_dag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="onix-stack-audit-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "onix-stack-sync-and-audit.ncl",
                "onix-stack-sync-and-audit",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_STACK_AUDIT_WS": str(ws),
                    "RSI_STACK_AUDIT_SKIP_TESTS": "1",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            rcpt = json.loads((ws / "stack_audit_receipt.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(rcpt["dags"]["dags_linted"], 7)
            self.assertEqual(rcpt["cairn_mneme"]["cairn_mneme_check"], "PASS")
            self.assertGreaterEqual(rcpt["provenance"]["bin_count"], 5)


if __name__ == "__main__":
    unittest.main()
