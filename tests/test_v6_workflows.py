"""Verification suite for 100x RSI + Meta-RSI v6 (Blind-Spot Elimination Edition) Lattice workflows.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and store `lattice import --data-dir`
  - `sh -n` and `bash -n` syntax on every shell node in:
      * `workflows/open_ended_meta_rsi_3spark_v6.ncl`
      * `workflows/open_ended_meta_rsi_campaign.ncl`
  - `lattice sim --all-branches --json` (`5/5` scenarios, `8/8` branches, `0` deadlocks on v6;
    `2/2` scenarios, `2/2` branches, `0` deadlocks on campaign)
  - `lattice sim --fail-at search-frontier`, `--fail-at materialize-eval-for-solved-families`,
    and `--fail-at train-epoch` (unconditional `Merge("settled")` restoration of
    `restore-3spark-vllm-dsv41`)
  - Exact 43-node / 56-edge DAG topology with dedicated F1 `materialize-eval-for-solved-families`
    node ordered strictly between `search-repair-gate -> run_train` and `lint-noble-sft`
  - All 7 Spark-2 trainer capabilities checked in `EOF_TR1` and `EOF_TR2` (>= 3 occurrences each)
    plus `rsync`/`tar`-over-SSH fallback
  - All v6 exports & defaults (`RSI_100X_V6=1`, `RSI_DEFERRED_EVAL_EXPANSION:-1`,
    `RSI_GOLDILOCKS_PROBE_TASKS:-4`, `RSI_META_KERNEL_REPAIR_TURNS:-5`, plus preserved v5 defaults)
  - Campaign v6 precedence (`V6 > V5 > V4 > V3 > V2 > V1`) in live offline single-epoch and
    two-epoch dry-runs
  - Stage-0 preregistration hygiene (zero host-local paths, all F1-F6 pillars, causal symmetry
    invariants, Vault Note 220 citations, and §2.8 campaign footer)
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
PREREG_V6_PATH = (
    REPO_ROOT / "docs" / "prereg" / "open-ended-meta-rsi-ep59-100x-v6-blindspot-elimination.md"
)

V6_WORKFLOWS = (
    "open_ended_meta_rsi_3spark_v6.ncl",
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


class TestV6Workflows(unittest.TestCase):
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
        with tempfile.TemporaryDirectory(prefix=f"lattice-v6-{workflow_id}-") as td:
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

    def test_lint_strict_and_import_for_v6_and_campaign(self) -> None:
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-v6-imp-") as td:
            data_dir = Path(td) / "store"
            for wf_name in V6_WORKFLOWS:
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
        for wf_name in V6_WORKFLOWS:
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

    def test_v6_sim_all_branches_and_fail_at_custody_restore(self) -> None:
        assert self.lattice_bin is not None
        expected = {
            "open_ended_meta_rsi_3spark_v6.ncl": (5, 8),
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

            if wf_name == "open_ended_meta_rsi_3spark_v6.ncl":
                for sc in sim["scenarios"]:
                    executed = set(sc["executed_nodes"])
                    skipped = set(sc["skipped_nodes"])
                    self.assertTrue(
                        "commit-kernels-and-gate-meta" in executed
                        or "early-stop-commit-kernels-and-gate-meta" in executed,
                        msg=f"scenario missing decoupled Branch B meta evolution: {sc['decisions']}",
                    )
                    self.assertIn("finalize-epoch", executed)
                    self.assertIn("restore-3spark-vllm-dsv41", executed)

                    took_run_train = any(
                        d["condition_node"] == "search-repair-gate" and d["selected_branch"] == "run_train"
                        for d in sc["decisions"]
                    )
                    if took_run_train:
                        self.assertIn("materialize-eval-for-solved-families", executed)
                        exec_list = sc["executed_nodes"]
                        self.assertLess(
                            exec_list.index("search-repair-gate"),
                            exec_list.index("materialize-eval-for-solved-families"),
                        )
                        self.assertLess(
                            exec_list.index("materialize-eval-for-solved-families"),
                            exec_list.index("lint-noble-sft"),
                        )
                        self.assertLess(
                            exec_list.index("lint-noble-sft"),
                            exec_list.index("train-epoch"),
                        )
                    else:
                        self.assertIn("materialize-eval-for-solved-families", skipped)

        # Unconditional Merge("settled") custody restore on upstream failures
        for fail_node in (
            "search-frontier",
            "materialize-eval-for-solved-families",
            "train-epoch",
        ):
            fail_cp = subprocess.run(
                [
                    self.lattice_bin,
                    "sim",
                    "--fail-at",
                    fail_node,
                    "--json",
                    str(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v6.ncl"),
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

    def test_v6_topology_f1_ordering_7_capabilities_and_defaults(self) -> None:
        v6 = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v6.ncl")

        self.assertEqual(v6["meta"]["name"], "open-ended-meta-rsi-3spark-v6")
        # 43 nodes / 56 edges (v5's 42/55 + dedicated F1 materialize-eval-for-solved-families node)
        self.assertEqual(len(v6["nodes"]), 43)
        self.assertEqual(len(v6["edges"]), 56)

        nodes_by_id = {n["id"]: n for n in v6["nodes"]}
        cfgs = {c["node_id"]: c for c in v6["configs"]}
        edges = {(e["source"], e["target"]) for e in v6["edges"]}

        # Exact F1 node ordering: search-repair-gate (8, run_train port 32) -> materialize-eval-for-solved-families (9, in 34, stdout 35) -> lint-noble-sft (10, in 38, stdout 39) -> train-epoch (11, in 42)
        self.assertEqual(nodes_by_id[8]["label"], "search-repair-gate")
        self.assertEqual(nodes_by_id[9]["label"], "materialize-eval-for-solved-families")
        self.assertEqual(nodes_by_id[10]["label"], "lint-noble-sft")
        self.assertEqual(nodes_by_id[11]["label"], "train-epoch")

        run_train_port = next(p["id"] for p in nodes_by_id[8]["output_ports"] if p["label"] == "run_train")
        mat_in = nodes_by_id[9]["input_ports"][0]["id"]
        mat_out = next(p["id"] for p in nodes_by_id[9]["output_ports"] if p["label"] == "stdout")
        lint_in = nodes_by_id[10]["input_ports"][0]["id"]
        lint_out = next(p["id"] for p in nodes_by_id[10]["output_ports"] if p["label"] == "stdout")
        train_in = nodes_by_id[11]["input_ports"][0]["id"]

        self.assertIn((run_train_port, mat_in), edges)
        self.assertNotIn((run_train_port, lint_in), edges)
        self.assertIn((mat_out, lint_in), edges)
        self.assertIn((lint_out, train_in), edges)

        # F1 command contract on Node 9
        mat_cmd = cfgs[9]["command"]
        for needle in (
            "RSI_100X_V6=1",
            "RSI_DEFERRED_EVAL_EXPANSION:-1",
            "materialize-eval-for-solved-families",
            '--ws "$W"',
            "--noble-bin",
            "--target-eval-total",
            "RSI_TARGET_EVAL_TOTAL:-36",
            "--anchor-next-total",
            "RSI_ANCHOR_NEXT_TOTAL:-6",
            "08b-materialize-eval.out",
            "08b-materialize-eval.err",
        ):
            self.assertIn(needle, mat_cmd, msg=f"Node 9 missing {needle!r}")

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

        # Export RSI_100X_V6=1 & RSI_DEFERRED_EVAL_EXPANSION:-1 across all required compute/meta stages
        v6_env_nodes = (
            2,   # propose-frontier
            4,   # expand-router-and-goldilocks
            7,   # search-frontier
            9,   # materialize-eval-for-solved-families
            11,  # train-epoch
            12,  # propose-meta-program
            13,  # evolve-kernel-skill-router-dot
            14,  # evolve-kernel-paired-gate
            15,  # evolve-kernel-q16-gemv-relu
            16,  # evolve-kernel-evidence-tlv-crc
            18,  # commit-kernels-and-gate-meta
            22,  # eval-epoch
            32,  # early-stop-propose-meta-program
            33,  # early-stop-evolve-kernel-skill-router-dot
            34,  # early-stop-evolve-kernel-paired-gate
            35,  # early-stop-evolve-kernel-q16-gemv-relu
            36,  # early-stop-evolve-kernel-evidence-tlv-crc
            38,  # early-stop-commit-kernels-and-gate-meta
            40,  # finalize-epoch
        )
        for nid in v6_env_nodes:
            cmd = cfgs[nid]["command"]
            self.assertIn("RSI_100X_V6=1", cmd, msg=f"node {nid} ({nodes_by_id[nid]['label']}) missing RSI_100X_V6=1")
            self.assertIn(
                "RSI_DEFERRED_EVAL_EXPANSION:-1",
                cmd,
                msg=f"node {nid} ({nodes_by_id[nid]['label']}) missing RSI_DEFERRED_EVAL_EXPANSION:-1",
            )

        # Node 2: pure-Noble high-yield funnel defaults preserved
        prop_cmd = cfgs[2]["command"]
        self.assertIn("RSI_MULTIDOMAIN:-0", prop_cmd)
        self.assertNotIn("RSI_MULTIDOMAIN:-1", prop_cmd)
        self.assertIn("RSI_FRONTIER_ATTEMPTS:-48", prop_cmd)
        self.assertIn("RSI_PROPOSE_MAX_TOKENS:-4096", prop_cmd)

        # Node 4: F2 4-variant Goldilocks triage probes
        self.assertIn("RSI_GOLDILOCKS_PROBE_TASKS:-4", cfgs[4]["command"])

        # F5: 5-turn NSSA IR-guided kernel repair across ALL 8 kernel nodes (both run_train & early-stop)
        for nid in (13, 14, 15, 16, 33, 34, 35, 36):
            kcmd = cfgs[nid]["command"]
            self.assertIn("RSI_META_KERNEL_REPAIR_TURNS:-5", kcmd, msg=f"kernel node {nid} missing 5-turn default")
            self.assertNotIn("RSI_META_KERNEL_REPAIR_TURNS:-3", kcmd, msg=f"kernel node {nid} still on 3-turn default")

        # Branch B meta propose defaults preserved on BOTH run_train (12) and early-stop (32)
        for nid in (12, 32):
            mcmd = cfgs[nid]["command"]
            self.assertIn("RSI_META_CANDIDATES:-6", mcmd)
            self.assertIn("RSI_META_ATTEMPTS:-10", mcmd)
            self.assertIn("RSI_META_SCREEN_TASKS:-6", mcmd)

        # Node 11: train-epoch defaults preserved
        train_cmd = cfgs[11]["command"]
        for expected_default in (
            "RSI_SECOND_MIN_COS:-0.15",
            "RSI_PROBE_MAX_PAIRS:-3",
            "RSI_PROBE_BATCH_SIZE:-1",
            "RSI_MIN_TRAIN_STEPS:-12",
            "RSI_SURGERY_INCLUDE_EXTRAPOLATION:-1",
        ):
            self.assertIn(expected_default, train_cmd, msg=f"Node 11 missing {expected_default}")

        # Node 22: dual-Spark DEV slot preflight resolves RSI_PEER_ENDPOINT
        self.assertIn("RSI_PEER_ENDPOINT", cfgs[22]["command"])
        # Node 41: Unconditional Merge("settled") custody restore
        self.assertEqual(nodes_by_id[41]["label"], "merge-settled-restore")
        self.assertEqual(cfgs[41]["merge_policy"], "settled")

    def test_campaign_v6_precedence_and_offline_dry_run(self) -> None:
        camp = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_campaign.ncl")
        cfgs = {c["node_id"]: c for c in camp["configs"]}
        for nid in (0, 1, 4):
            cmd = cfgs[nid]["command"]
            v6_pos = cmd.find("RSI_100X_V6")
            v5_pos = cmd.find("RSI_100X_V5")
            v4_pos = cmd.find("RSI_100X_V4")
            v3_pos = cmd.find("RSI_100X_V3")
            v2_pos = cmd.find("RSI_100X_V2")
            self.assertGreater(v6_pos, 0, msg=f"node {nid} missing RSI_100X_V6")
            self.assertGreater(v5_pos, v6_pos, msg=f"node {nid} must check RSI_100X_V6 before RSI_100X_V5")
            self.assertGreater(v4_pos, v5_pos, msg=f"node {nid} must check RSI_100X_V5 before RSI_100X_V4")
            self.assertGreater(v3_pos, v4_pos, msg=f"node {nid} must check RSI_100X_V4 before RSI_100X_V3")
            self.assertGreater(v2_pos, v3_pos, msg=f"node {nid} must check RSI_100X_V3 before RSI_100X_V2")
            self.assertIn("open_ended_meta_rsi_3spark_v6.ncl", cmd)
            self.assertIn("open-ended-meta-rsi-3spark-v6", cmd)

        # Node 0 runs mneme check --strict + lattice sim --all-branches for V6 as well as V5/V4/V3, and logs mode_100x_v6
        n0_cmd = cfgs[0]["command"]
        self.assertIn('"mode_100x_v6"', n0_cmd)
        self.assertIn("docs/architecture.mneme", n0_cmd)
        self.assertIn("sim --all-branches", n0_cmd)
        self.assertIn('if [ "${RSI_100X_V6:-0}" = "1" ]; then RUN_PRE_SIM=1; fi;', n0_cmd)

        # Single-epoch offline dry-run with V6=1, V5=1, V4=1, V3=1, V2=1 -> verifies V6 > V5 > V4 > V3 > V2 precedence!
        with tempfile.TemporaryDirectory(prefix="campaign-v6-dry-1-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V6": "1",
                    "RSI_100X_V5": "1",
                    "RSI_100X_V4": "1",
                    "RSI_100X_V3": "1",
                    "RSI_100X_V2": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_059_dry",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v6.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v6")
            self.assertTrue(pre["mode_100x_v6"])
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            summary = json.loads((ws / "campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_dry_run")

        # Standalone V6=1 (with V5=0, V4=0, V3=0, V2=0) two-epoch offline dry-run
        with tempfile.TemporaryDirectory(prefix="campaign-v6-dry-2-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V6": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_059_dry",
                    "RSI_CAMPAIGN_EPOCH_B": "meta_epoch_060_dry",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v6.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v6")
            self.assertTrue(pre["mode_100x_v6"])
            self.assertFalse(pre["mode_100x_v5"])
            self.assertFalse(pre["mode_100x_v4"])
            self.assertTrue((ws / "epoch_a.json").is_file())
            self.assertTrue((ws / "epoch_b.json").is_file())
            self.assertTrue((ws / "mneme_b.json").is_file())

    def test_v6_stage0_preregistration_hygiene_and_pillars(self) -> None:
        self.assertTrue(PREREG_V6_PATH.is_file(), msg=f"missing preregistration {PREREG_V6_PATH}")
        text = PREREG_V6_PATH.read_text(encoding="utf-8")
        # Zero host-local absolute paths
        for forbidden in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
            self.assertNotIn(forbidden, text, msg=f"host-local path {forbidden!r} found in {PREREG_V6_PATH.name}")
        # Required F1-F6 pillars, causal symmetry invariants, Vault Note 220 citations, and §2.8 footer
        for marker in (
            "RSI_100X_V6=1",
            "RSI_100X_V6=0",
            "materialize-eval-for-solved-families",
            "RSI_DEFERRED_EVAL_EXPANSION",
            "solved_by(G_next) ∪ solved_by(frozen_G0)",
            "choose_v6_complexity_tier",
            "compute_dev_domain_weights",
            "RSI_GOLDILOCKS_PROBE_TASKS",
            "build_verified_dev_skill_bank",
            "mine_all_task_compiler_trap_pairs",
            "frozen_G0",
            "placebo_shuffled",
            "meta_archive.json",
            ".ca_meta_step_cache",
            "screen_task_ids",
            "transpile_rust_to_nssa_text",
            "RSI_META_KERNEL_REPAIR_TURNS",
            "plan_adaptive_phase2_turns",
            "7,200s",
            "6bd1fdc4",
            "5988fb71",
            "d20ecae9",
            "no_advance_streak",
            "Upstream Friction:",
        ):
            self.assertIn(marker, text, msg=f"missing required preregistration marker {marker!r}")


if __name__ == "__main__":
    unittest.main()
