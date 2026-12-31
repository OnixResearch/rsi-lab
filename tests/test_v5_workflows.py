"""Verification suite for 100x RSI + Meta-RSI v5 (Breakthrough Edition) Lattice workflows.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and store `lattice import --data-dir`
  - `sh -n` and `bash -n` syntax on every shell node in:
      * `workflows/open_ended_meta_rsi_3spark_v5.ncl`
      * `workflows/open_ended_meta_rsi_campaign.ncl`
  - `lattice sim --all-branches --json` (`5/5` scenarios, `8/8` branches, `0` deadlocks on v5;
    `2/2` scenarios, `2/2` branches, `0` deadlocks on campaign)
  - `lattice sim --fail-at search-frontier` and `--fail-at train-epoch` (unconditional
    `Merge("settled")` restoration of `restore-3spark-vllm-dsv41`)
  - Exact 42-node / 55-edge DAG topology preservation from v4
  - All 7 Spark-2 trainer v5 capabilities checked in `EOF_TR1` and `EOF_TR2` (>= 3 occurrences each)
    plus `rsync`/`tar`-over-SSH fallback
  - All v5 node defaults (`RSI_MULTIDOMAIN:-0`, `RSI_FRONTIER_ATTEMPTS:-48`,
    `RSI_PROPOSE_MAX_TOKENS:-4096`, `RSI_META_CANDIDATES:-6`, `RSI_META_ATTEMPTS:-10`,
    `RSI_META_SCREEN_TASKS:-6`, `RSI_SECOND_MIN_COS:-0.15`, `RSI_PROBE_MAX_PAIRS:-3`,
    `RSI_PROBE_BATCH_SIZE:-1`, `RSI_MIN_TRAIN_STEPS:-12`,
    `RSI_SURGERY_INCLUDE_EXTRAPOLATION:-1`)
  - Campaign v5 precedence (`V5 > V4 > V3 > V2 > V1`) in live offline single-epoch and two-epoch dry-runs
  - Stage-0 preregistration hygiene (zero host-local paths, all B1-B6 pillars & campaign footer present)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / "workflows"
PREREG_V5_PATH = REPO_ROOT / "docs" / "prereg" / "open-ended-meta-rsi-ep55-100x-v5-breakthrough.md"

V5_WORKFLOWS = (
    "open_ended_meta_rsi_3spark_v5.ncl",
    "open_ended_meta_rsi_campaign.ncl",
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


class TestV5Workflows(unittest.TestCase):
    lattice_bin: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_bin("lattice", "LATTICE_BIN")
        if cls.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found")

    def _run_lattice_local(
        self,
        wf_name: str,
        workflow_id: str,
        extra_env: dict[str, str],
    ) -> dict:
        assert self.lattice_bin is not None
        wf_path = WORKFLOWS_DIR / wf_name
        with tempfile.TemporaryDirectory(prefix=f"lattice-v5-{workflow_id}-") as td:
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
                msg=(
                    f"lattice run {workflow_id} failed (rc={run_cp.returncode}):\n"
                    f"STDOUT:\n{run_cp.stdout}\nSTDERR:\n{run_cp.stderr}"
                ),
            )
            return json.loads(run_cp.stdout)

    def test_lint_strict_and_import_for_v5_and_campaign(self) -> None:
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-v5-imp-") as td:
            data_dir = Path(td) / "store"
            for wf_name in V5_WORKFLOWS:
                wf_path = WORKFLOWS_DIR / wf_name
                self.assertTrue(wf_path.is_file(), msg=f"missing workflow {wf_path}")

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
                    msg=f"lattice import --data-dir failed on {wf_name}:\n{imp_cp.stdout}\n{imp_cp.stderr}",
                )

    def test_all_shell_nodes_pass_sh_n_and_bash_n(self) -> None:
        for wf_name in V5_WORKFLOWS:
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
            self.assertGreaterEqual(shell_count, 5, msg=f"expected >= 5 shell nodes in {wf_name}")

    def test_v5_sim_all_branches_and_fail_at_custody_restore(self) -> None:
        assert self.lattice_bin is not None
        expected = {
            "open_ended_meta_rsi_3spark_v5.ncl": (5, 8),
            "open_ended_meta_rsi_campaign.ncl": (2, 2),
        }
        for wf_name, (exp_scenarios, exp_branches) in expected.items():
            wf_path = WORKFLOWS_DIR / wf_name
            sim_cp = subprocess.run(
                [self.lattice_bin, "sim", "--all-branches", "--json", str(wf_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                sim_cp.returncode,
                0,
                msg=f"lattice sim failed on {wf_name}:\n{sim_cp.stdout}\n{sim_cp.stderr}",
            )
            sim = json.loads(sim_cp.stdout)
            self.assertEqual(sim["schema"], "lattice.sim.v1", msg=wf_name)
            self.assertEqual(sim["scenarios_run"], exp_scenarios, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["completed_scenarios"], exp_scenarios, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["deadlocked_scenarios"], 0, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["failed_scenarios"], 0, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["branches_covered"], exp_branches, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["total_branches"], exp_branches, msg=f"{wf_name}: {sim}")
            self.assertEqual(sim["branch_coverage_pct"], 100.0, msg=f"{wf_name}: {sim}")

            if wf_name == "open_ended_meta_rsi_3spark_v5.ncl":
                for sc in sim["scenarios"]:
                    executed = set(sc["executed_nodes"])
                    self.assertTrue(
                        "commit-kernels-and-gate-meta" in executed
                        or "early-stop-commit-kernels-and-gate-meta" in executed,
                        msg=f"scenario missing decoupled Branch B meta evolution: {sc['decisions']}",
                    )
                    self.assertIn("finalize-epoch", executed)
                    self.assertIn("restore-3spark-vllm-dsv41", executed)

        # Unconditional Merge("settled") custody restore on upstream failures
        for fail_node in ("search-frontier", "train-epoch"):
            fail_cp = subprocess.run(
                [
                    self.lattice_bin,
                    "sim",
                    "--fail-at",
                    fail_node,
                    "--json",
                    str(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v5.ncl"),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_cp.returncode, 0, msg=f"fail-at {fail_node}: {fail_cp.stderr}")
            fail_sim = json.loads(fail_cp.stdout)
            self.assertEqual(fail_sim["deadlocked_scenarios"], 0, msg=f"fail-at {fail_node}: {fail_sim}")
            self.assertGreaterEqual(len(fail_sim["scenarios"]), 1, msg=f"fail-at {fail_node}")
            for sc in fail_sim["scenarios"]:
                self.assertIn("merge-settled-restore", sc["executed_nodes"], msg=f"fail-at {fail_node}")
                self.assertIn("restore-3spark-vllm-dsv41", sc["executed_nodes"], msg=f"fail-at {fail_node}")

    def test_v5_topology_7_capabilities_and_defaults(self) -> None:
        v4 = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v4.ncl")
        v5 = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v5.ncl")

        self.assertEqual(v5["meta"]["name"], "open-ended-meta-rsi-3spark-v5")
        # Exact 100% DAG topology preservation (42 nodes, 55 edges)
        self.assertEqual(len(v5["nodes"]), 42)
        self.assertEqual(len(v5["edges"]), 55)
        self.assertEqual(v5["nodes"], v4["nodes"])
        self.assertEqual(v5["edges"], v4["edges"])

        cfgs = {c["node_id"]: c for c in v5["configs"]}

        # Node 0: all 7 Spark-2 trainer capabilities checked in EOF_TR1 + EOF_TR2 pre-check & wait loop (>= 3 each)
        boot_cmd = cfgs[0]["command"]
        seven_caps = (
            '"logit_margin_probe_in_vram"',
            '"weight_surgery_margin_sweep"',
            '"batched_logit_margin_probe"',
            '"antipattern_early_prune_surgery"',
            '"weight_surgery_extrapolation_125"',
            '"orpo_exact_2pass_fast"',
            '"orpo_diff_masked"',
        )
        for cap in seven_caps:
            self.assertGreaterEqual(
                boot_cmd.count(cap),
                3,
                msg=f"Node 0 must check trainer capability {cap} in EOF_TR1 + EOF_TR2 pre-check & wait loop",
            )
        self.assertIn("command -v rsync", boot_cmd)
        self.assertIn("tar czf -", boot_cmd)

        # Node 2: B5 pure-Noble high-yield funnel defaults
        prop_cmd = cfgs[2]["command"]
        self.assertIn("RSI_MULTIDOMAIN:-0", prop_cmd)
        self.assertNotIn("RSI_MULTIDOMAIN:-1", prop_cmd)
        self.assertIn("RSI_FRONTIER_ATTEMPTS:-48", prop_cmd)
        self.assertIn("RSI_PROPOSE_MAX_TOKENS:-4096", prop_cmd)

        # Branch B (Nodes 11 & 31): B1 tree-search meta-propose defaults on BOTH run_train and early-stop
        for nid in (11, 31):
            mcmd = cfgs[nid]["command"]
            self.assertIn("RSI_META_CANDIDATES:-6", mcmd, msg=f"node {nid} missing RSI_META_CANDIDATES:-6")
            self.assertIn("RSI_META_ATTEMPTS:-10", mcmd, msg=f"node {nid} missing RSI_META_ATTEMPTS:-10")
            self.assertIn("RSI_META_SCREEN_TASKS:-6", mcmd, msg=f"node {nid} missing RSI_META_SCREEN_TASKS:-6")

        # Node 10: B3/B4/B6 train-epoch defaults
        train_cmd = cfgs[10]["command"]
        for expected_default in (
            "RSI_SECOND_MIN_COS:-0.15",
            "RSI_PROBE_MAX_PAIRS:-3",
            "RSI_PROBE_BATCH_SIZE:-1",
            "RSI_MIN_TRAIN_STEPS:-12",
            "RSI_SURGERY_INCLUDE_EXTRAPOLATION:-1",
        ):
            self.assertIn(expected_default, train_cmd, msg=f"Node 10 missing {expected_default}")

        # Node 21: B3 dual-Spark DEV slot preflight resolves RSI_PEER_ENDPOINT
        self.assertIn("RSI_PEER_ENDPOINT", cfgs[21]["command"])
        # Node 40: Unconditional Merge("settled") custody restore
        self.assertEqual(cfgs[40]["merge_policy"], "settled")

    def test_campaign_v5_precedence_and_offline_dry_run(self) -> None:
        camp = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_campaign.ncl")
        cfgs = {c["node_id"]: c for c in camp["configs"]}
        for nid in (0, 1, 4):
            cmd = cfgs[nid]["command"]
            v5_pos = cmd.find("RSI_100X_V5")
            v4_pos = cmd.find("RSI_100X_V4")
            v3_pos = cmd.find("RSI_100X_V3")
            v2_pos = cmd.find("RSI_100X_V2")
            self.assertGreater(v5_pos, 0, msg=f"node {nid} missing RSI_100X_V5")
            self.assertGreater(v4_pos, v5_pos, msg=f"node {nid} must check RSI_100X_V5 before RSI_100X_V4")
            self.assertGreater(v3_pos, v4_pos, msg=f"node {nid} must check RSI_100X_V4 before RSI_100X_V3")
            self.assertGreater(v2_pos, v3_pos, msg=f"node {nid} must check RSI_100X_V3 before RSI_100X_V2")
            self.assertIn("open_ended_meta_rsi_3spark_v5.ncl", cmd)
            self.assertIn("open-ended-meta-rsi-3spark-v5", cmd)

        # Node 0 runs mneme check --strict + lattice sim --all-branches for V5 as well as V4/V3, and logs mode_100x_v5
        n0_cmd = cfgs[0]["command"]
        self.assertIn('"mode_100x_v5"', n0_cmd)
        self.assertIn("docs/architecture.mneme", n0_cmd)
        self.assertIn("sim --all-branches", n0_cmd)
        self.assertIn('if [ "${RSI_100X_V5:-0}" = "1" ]; then RUN_PRE_SIM=1; fi;', n0_cmd)

        # Single-epoch offline dry-run with V5=1, V4=1, V3=1, V2=1 -> verifies V5 > V4 > V3 > V2 precedence!
        with tempfile.TemporaryDirectory(prefix="campaign-v5-dry-1-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V5": "1",
                    "RSI_100X_V4": "1",
                    "RSI_100X_V3": "1",
                    "RSI_100X_V2": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_055_dry",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v5.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v5")
            self.assertTrue(pre["mode_100x_v5"])
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            summary = json.loads((ws / "campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_dry_run")

        # Standalone V5=1 (with V4=0, V3=0, V2=0) two-epoch offline dry-run
        with tempfile.TemporaryDirectory(prefix="campaign-v5-dry-2-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V5": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_055_dry",
                    "RSI_CAMPAIGN_EPOCH_B": "meta_epoch_056_dry",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v5.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v5")
            self.assertTrue(pre["mode_100x_v5"])
            self.assertFalse(pre["mode_100x_v4"])
            self.assertTrue((ws / "epoch_a.json").is_file())
            self.assertTrue((ws / "epoch_b.json").is_file())
            self.assertTrue((ws / "mneme_b.json").is_file())

    def test_v5_stage0_preregistration_hygiene_and_pillars(self) -> None:
        self.assertTrue(PREREG_V5_PATH.is_file(), msg=f"missing preregistration {PREREG_V5_PATH}")
        text = PREREG_V5_PATH.read_text(encoding="utf-8")
        # Zero host-local absolute paths
        for forbidden in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
            self.assertNotIn(forbidden, text, msg=f"host-local path {forbidden!r} found in {PREREG_V5_PATH.name}")
        # Required pillars, controls, Vault Note 219 citation, and §2.8 footer
        for marker in (
            "select_next_repair_action",
            "E_META_TRIVIAL_EPSILON_TWEAK",
            "_dry_check_kernel_evolution",
            "store-backend-mismatch",
            "dev_slot_preflight",
            "lexical_tokens",
            "RSI_SECOND_MIN_COS",
            "ThreadSafeNobleVerifierPool",
            "scale_1.25",
            "weight_surgery_extrapolation_125",
            "RSI_MIN_TRAIN_STEPS",
            "755f7f2d",
            "1ddbec73",
            "Upstream Friction:",
            "no_advance_streak",
        ):
            self.assertIn(marker, text, msg=f"missing required preregistration marker {marker!r}")


if __name__ == "__main__":
    unittest.main()
