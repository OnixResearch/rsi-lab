"""Verification suite for 100x RSI v4 (Shift-Left Edition) Lattice workflows.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and store `lattice import --data-dir`
  - `sh -n` and `bash -n` syntax on every shell node in:
      * `workflows/open_ended_meta_rsi_3spark_v4.ncl`
      * `workflows/open_ended_meta_rsi_campaign.ncl`
      * `workflows/pre-commit.ncl`
  - `lattice sim --all-branches --json` (100% branch coverage, 0 deadlocks) on all 3 workflows
  - `lattice sim --fail-at search-frontier` and `--fail-at train-epoch` (unconditional
    `Merge("settled")` restoration of `restore-3spark-vllm-dsv41`)
  - V1 (pure-Noble `RSI_MULTIDOMAIN:-0`), V2 (live execution of `post-triage-goldilocks-gate`
    shell logic on synthetic `frontier_split_summary.json`), V3 (decoupled early-stop Branch B
    `M_t -> M_{t+1}` + 4 Noble kernels on BOTH `dead_frontier` and `stop_dev` paths),
    and V5 (all 6 Spark-2 trainer v4 capabilities checked in `EOF_TR1` and `EOF_TR2`)
  - Campaign v4 precedence (`V4 > V3 > V2 > V1`) in live offline dry-run
  - Track V7 `pre-commit.ncl` AST undefined-name / `NameError` gate:
      * 0 false positives across EVERY real file in `tools/nemotron-rsi/*.py`
      * 100% fail-closed catch on injected `NameError` snippets (including R1 `data_path`)
        executed end-to-end through the real Node 14 shell gate on staged git blobs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / "workflows"

SHIFT_LEFT_V4_WORKFLOWS = (
    "open_ended_meta_rsi_3spark_v4.ncl",
    "open_ended_meta_rsi_campaign.ncl",
    "pre-commit.ncl",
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


def _extract_pre_commit_ast_checker(pre_commit_node14_cmd: str) -> str:
    start_marker = "cat <<'EOF_AST_CHECK' > \"$tmp_dir/check_nemotron_py.py\"\n"
    end_marker = "\nEOF_AST_CHECK\n"
    s = pre_commit_node14_cmd.index(start_marker) + len(start_marker)
    e = pre_commit_node14_cmd.index(end_marker, s)
    return pre_commit_node14_cmd[s:e]


class TestShiftLeftV4Workflows(unittest.TestCase):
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
        with tempfile.TemporaryDirectory(prefix=f"lattice-v4-{workflow_id}-") as td:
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

    def test_lint_strict_and_import_check_for_v4_campaign_and_pre_commit(self) -> None:
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-v4-imp-") as td:
            data_dir = Path(td) / "store"
            for wf_name in SHIFT_LEFT_V4_WORKFLOWS:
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
        for wf_name in SHIFT_LEFT_V4_WORKFLOWS:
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

    def test_lattice_sim_all_branches_and_failure_injection_custody(self) -> None:
        assert self.lattice_bin is not None
        expected = {
            "open_ended_meta_rsi_3spark_v4.ncl": (5, 8),
            "open_ended_meta_rsi_campaign.ncl": (2, 2),
            "pre-commit.ncl": (1, 5),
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

            if wf_name == "open_ended_meta_rsi_3spark_v4.ncl":
                # Every single scenario (all 5!) must execute meta-evolution + finalize + custody restore
                for sc in sim["scenarios"]:
                    executed = set(sc["executed_nodes"])
                    self.assertTrue(
                        "commit-kernels-and-gate-meta" in executed
                        or "early-stop-commit-kernels-and-gate-meta" in executed,
                        msg=f"scenario missing meta evolution: {sc['decisions']}",
                    )
                    self.assertIn("finalize-epoch", executed)
                    self.assertIn("restore-3spark-vllm-dsv41", executed)

                # V2 + V3: dead_frontier skips search-frontier/train-epoch/eval-epoch AND runs early-stop Branch B!
                dead_scs = [
                    sc
                    for sc in sim["scenarios"]
                    if any(
                        d["condition_node"] == "post-triage-goldilocks-gate"
                        and d["selected_branch"] == "dead_frontier"
                        for d in sc["decisions"]
                    )
                ]
                self.assertEqual(len(dead_scs), 1)
                dsc = dead_scs[0]
                for req in (
                    "check-post-triage-goldilocks",
                    "skip-search-dead-frontier",
                    "join-early-stop",
                    "early-stop-propose-meta-program",
                    "early-stop-evolve-kernel-skill-router-dot",
                    "early-stop-evolve-kernel-paired-gate",
                    "early-stop-evolve-kernel-q16-gemv-relu",
                    "early-stop-evolve-kernel-evidence-tlv-crc",
                    "early-stop-join-meta-parallel",
                    "early-stop-commit-kernels-and-gate-meta",
                    "finalize-epoch",
                    "restore-3spark-vllm-dsv41",
                ):
                    self.assertIn(req, dsc["executed_nodes"])
                for skipped in ("search-frontier", "train-epoch", "eval-epoch", "skip-train-no-repair-gain"):
                    self.assertIn(skipped, dsc["skipped_nodes"])

                # V3: stop_dev also runs early-stop Branch B (M_t -> M_{t+1} + 4 Noble kernels)!
                stop_scs = [
                    sc
                    for sc in sim["scenarios"]
                    if any(
                        d["condition_node"] == "search-repair-gate" and d["selected_branch"] == "stop_dev"
                        for d in sc["decisions"]
                    )
                ]
                self.assertEqual(len(stop_scs), 1)
                ssc = stop_scs[0]
                for req in (
                    "search-frontier",
                    "skip-train-no-repair-gain",
                    "join-early-stop",
                    "early-stop-propose-meta-program",
                    "early-stop-commit-kernels-and-gate-meta",
                    "finalize-epoch",
                    "restore-3spark-vllm-dsv41",
                ):
                    self.assertIn(req, ssc["executed_nodes"])
                for skipped in ("train-epoch", "eval-epoch", "skip-search-dead-frontier"):
                    self.assertIn(skipped, ssc["skipped_nodes"])

                # Shift-left kill_eval still short-circuits eval-epoch cleanly
                kill_scs = [
                    sc
                    for sc in sim["scenarios"]
                    if any(
                        d["condition_node"] == "post-train-margin-gate" and d["selected_branch"] == "kill_eval"
                        for d in sc["decisions"]
                    )
                ]
                self.assertEqual(len(kill_scs), 1)
                ksc = kill_scs[0]
                self.assertIn("check-train-margin-gate", ksc["executed_nodes"])
                self.assertIn("skip-eval-shift-left-kill", ksc["executed_nodes"])
                self.assertIn("eval-epoch", ksc["skipped_nodes"])
                self.assertIn("seal-and-eval-t3-lockbox", ksc["skipped_nodes"])

        # Failure injection at BOTH search-frontier AND train-epoch MUST reach Merge("settled") custody restore!
        for fail_node in ("search-frontier", "train-epoch"):
            fail_cp = subprocess.run(
                [
                    self.lattice_bin,
                    "sim",
                    "--fail-at",
                    fail_node,
                    "--json",
                    str(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v4.ncl"),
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

    def test_v4_dag_invariants_and_live_post_triage_goldilocks_gate(self) -> None:
        v4 = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v4.ncl")
        self.assertEqual(v4["meta"]["name"], "open-ended-meta-rsi-3spark-v4")
        cfgs = {c["node_id"]: c for c in v4["configs"]}
        nodes = {n["id"]: n["label"] for n in v4["nodes"]}

        # V5: Node 0 checks all 6 trainer v4 capabilities across EOF_TR1 + EOF_TR2 (>= 3 total checks) + rsync/tar fallback
        boot_cmd = cfgs[0]["command"]
        for cap in (
            '"logit_margin_probe_in_vram"',
            '"weight_surgery_margin_sweep"',
            '"batched_logit_margin_probe"',
            '"antipattern_early_prune_surgery"',
            '"orpo_exact_2pass_fast"',
            '"orpo_diff_masked"',
        ):
            self.assertGreaterEqual(boot_cmd.count(cap), 3, msg=f"missing trainer v4 capability {cap}")
        self.assertIn("command -v rsync", boot_cmd)
        self.assertIn("tar czf -", boot_cmd)

        # V1: Node 2 defaults RSI_MULTIDOMAIN:-0 (pure-Noble 12-family funnel)
        self.assertIn("RSI_MULTIDOMAIN:-0", cfgs[2]["command"])
        self.assertNotIn("RSI_MULTIDOMAIN:-1", cfgs[2]["command"])

        # V2: Node 5 & 6 post-triage-goldilocks-gate before search-frontier + Node 28 STOP_DEV_DEAD_FRONTIER
        self.assertEqual(nodes[5], "check-post-triage-goldilocks")
        self.assertEqual(nodes[6], "post-triage-goldilocks-gate")
        self.assertEqual(
            cfgs[6]["condition_branches"],
            [
                {"label": "run_search", "predicate": "eq:RUN_SEARCH"},
                {"label": "dead_frontier", "predicate": "ne:RUN_SEARCH"},
            ],
        )
        self.assertIn("--reason STOP_DEV_DEAD_FRONTIER", cfgs[28]["command"])
        self.assertIn("RSI_MIN_FIX_ROWS_FOR_EVAL:-2", cfgs[7]["command"])
        self.assertIn("--reason STOP_DEV_POISONED_OR_WEAK", cfgs[26]["command"])

        # V3: Decoupled early-stop Branch B structure
        self.assertEqual(nodes[30], "join-early-stop")
        self.assertEqual(cfgs[30]["merge_policy"], "first")
        self.assertEqual(cfgs[30]["merge_required_inputs"], ["dead_frontier_branch", "stop_dev_branch"])
        self.assertIn("propose-meta-mutation", cfgs[31]["command"])
        for nid, kernel in (
            (32, "skill_router_dot"),
            (33, "paired_gate"),
            (34, "q16_gemv_relu"),
            (35, "evidence_tlv_crc"),
        ):
            self.assertIn("evolve-single-kernel", cfgs[nid]["command"])
            self.assertIn(f"--target-kernel {kernel}", cfgs[nid]["command"])
        self.assertEqual(cfgs[36]["merge_policy"], "all")
        self.assertIn("eval-and-gate-meta", cfgs[37]["command"])
        self.assertEqual(cfgs[38]["merge_policy"], "first")
        self.assertEqual(cfgs[40]["merge_policy"], "settled")

        # Live execution of Node 5 (`check-post-triage-goldilocks`) on synthetic `frontier_split_summary.json`
        with tempfile.TemporaryDirectory(prefix="v4-triage-gate-") as td:
            cases = (
                (
                    "goldilocks_hit",
                    {
                        "goldilocks_prefilter": {
                            "enabled": True,
                            "goldilocks_hits_count": 1,
                            "probes": [{"compile_ok_count": 0}, {"compile_ok_count": 0}],
                        }
                    },
                    {},
                    "RUN_SEARCH",
                ),
                (
                    "zero_hits_two_compiles",
                    {
                        "goldilocks_prefilter": {
                            "enabled": True,
                            "goldilocks_hits_count": 0,
                            "probes": [{"compile_ok_count": 1}, {"compile_ok_count": 1}],
                        }
                    },
                    {},
                    "RUN_SEARCH",
                ),
                (
                    "zero_hits_one_compile_dead",
                    {
                        "goldilocks_prefilter": {
                            "enabled": True,
                            "goldilocks_hits_count": 0,
                            "probes": [{"compile_ok_count": 1}, {"compile_ok_count": 0}],
                        }
                    },
                    {},
                    "STOP_DEV_DEAD_FRONTIER",
                ),
                (
                    "zero_hits_zero_compiles_dead",
                    {
                        "goldilocks_prefilter": {
                            "enabled": True,
                            "goldilocks_hits_count": 0,
                            "probes": [{"compile_ok_count": 0}, {"compile_ok_count": 0}],
                        }
                    },
                    {},
                    "STOP_DEV_DEAD_FRONTIER",
                ),
                (
                    "override_allow_dead_frontier",
                    {
                        "goldilocks_prefilter": {
                            "enabled": True,
                            "goldilocks_hits_count": 0,
                            "probes": [{"compile_ok_count": 0}],
                        }
                    },
                    {"RSI_ALLOW_DEAD_FRONTIER_SEARCH": "1"},
                    "RUN_SEARCH",
                ),
                (
                    "prefilter_disabled",
                    {
                        "goldilocks_prefilter": {
                            "enabled": False,
                            "goldilocks_hits_count": 0,
                            "probes": [],
                        }
                    },
                    {},
                    "RUN_SEARCH",
                ),
                (
                    "missing_summary_file",
                    None,
                    {},
                    "RUN_SEARCH",
                ),
            )
            for name, payload, extra_env, expected_out in cases:
                ws = Path(td) / name
                ws.mkdir()
                if payload is not None:
                    (ws / "frontier_split_summary.json").write_text(json.dumps(payload), encoding="utf-8")
                env = os.environ.copy()
                env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
                env["RSI_LAB_ROOT"] = str(REPO_ROOT)
                env["RSI_OPEN_ENDED_WS_DIR"] = str(ws)
                env.pop("RSI_ALLOW_DEAD_FRONTIER_SEARCH", None)
                env.update(extra_env)
                cp = subprocess.run(
                    ["sh", "-c", cfgs[5]["command"]],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(cp.returncode, 0, msg=f"{name}: {cp.stderr}")
                self.assertEqual(cp.stdout, expected_out, msg=name)

    def test_campaign_v4_precedence_and_offline_dry_run(self) -> None:
        camp = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_campaign.ncl")
        cfgs = {c["node_id"]: c for c in camp["configs"]}
        for nid in (0, 1, 4):
            cmd = cfgs[nid]["command"]
            v4_pos = cmd.find("RSI_100X_V4")
            v3_pos = cmd.find("RSI_100X_V3")
            v2_pos = cmd.find("RSI_100X_V2")
            self.assertGreater(v4_pos, 0, msg=f"node {nid} missing RSI_100X_V4")
            self.assertGreater(v3_pos, v4_pos, msg=f"node {nid} must check RSI_100X_V4 before RSI_100X_V3")
            self.assertGreater(v2_pos, v3_pos, msg=f"node {nid} must check RSI_100X_V3 before RSI_100X_V2")
            self.assertIn("open_ended_meta_rsi_3spark_v4.ncl", cmd)
            self.assertIn("open-ended-meta-rsi-3spark-v4", cmd)
        self.assertIn('if [ "${RSI_100X_V4:-0}" = "1" ] || [ "${RSI_100X_V3:-0}" = "1" ]; then', cfgs[0]["command"])
        self.assertIn('"mode_100x_v4"', cfgs[0]["command"])

        # Single-epoch offline dry-run with V4=1, V3=1, V2=1 -> verifies V4 > V3 > V2 precedence!
        with tempfile.TemporaryDirectory(prefix="campaign-v4-dry-1-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V4": "1",
                    "RSI_100X_V3": "1",
                    "RSI_100X_V2": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_v4_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v4.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v4")
            self.assertTrue(pre["mode_100x_v4"])
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            summary = json.loads((ws / "campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_dry_run")

        # Two-epoch offline dry-run with RSI_100X_V4=1
        with tempfile.TemporaryDirectory(prefix="campaign-v4-dry-2-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V4": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_v4_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "meta_epoch_v4_dry_b",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertTrue((ws / "epoch_a.json").is_file())
            self.assertTrue((ws / "epoch_b.json").is_file())
            self.assertTrue((ws / "mneme_b.json").is_file())

    def test_pre_commit_ast_undefined_name_gate_zero_fp_and_catches_name_error(self) -> None:
        pc = _export_nickel(WORKFLOWS_DIR / "pre-commit.ncl")
        cfgs = {c["node_id"]: c for c in pc["configs"]}
        node14_cmd = cfgs[14]["command"]
        checker_src = _extract_pre_commit_ast_checker(node14_cmd)

        real_py_files = sorted((REPO_ROOT / "tools" / "nemotron-rsi").glob("*.py"))
        self.assertGreaterEqual(len(real_py_files), 20, msg="expected >= 20 real nemotron-rsi python files")

        with tempfile.TemporaryDirectory(prefix="v4-ast-gate-") as td:
            tdir = Path(td)
            checker_path = tdir / "check_nemotron_py.py"
            checker_path.write_text(checker_src, encoding="utf-8")

            # 1) 0 false positives across EVERY real file in tools/nemotron-rsi/*.py
            cp_all = subprocess.run(
                [sys.executable, str(checker_path), *[str(p) for p in real_py_files]],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                cp_all.returncode,
                0,
                msg=f"AST undefined-name gate had false positives on real files:\n{cp_all.stderr}",
            )

            # 2) Single-file latency check (< 200ms target on a representative module)
            sample_py = REPO_ROOT / "tools" / "nemotron-rsi" / "shift_left_verifier.py"
            t0 = time.perf_counter()
            cp_one = subprocess.run(
                [sys.executable, str(checker_path), str(sample_py)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(cp_one.returncode, 0, msg=cp_one.stderr)
            self.assertLess(dt_ms, 500.0, msg=f"single-file AST gate unexpectedly slow: {dt_ms:.1f}ms")

            # 3) End-to-end execution of the real Node 14 pre-commit shell gate in a temp git repo
            repo = tdir / "repo"
            (repo / "tools" / "nemotron-rsi").mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)

            env = os.environ.copy()
            env["RSI_PYTHON_BIN"] = sys.executable

            # 3a) Valid complex Python (annotations, walrus, comprehensions, except-as, class methods, closures) -> PASS
            good_py = repo / "tools" / "nemotron-rsi" / "good_mod.py"
            good_py.write_text(
                (
                    "from __future__ import annotations\n"
                    "import os\n"
                    "CONST = 42\n"
                    "class Runner:\n"
                    "    base = CONST\n"
                    "    def run(self, items: list[ForwardType]) -> int:\n"
                    "        kept = [y for x in items if (y := x + 1) > 0]\n"
                    "        total = len(kept) + y if kept else 0\n"
                    "        try:\n"
                    "            total += len(os.getcwd())\n"
                    "        except OSError as exc:\n"
                    "            total += len(str(exc))\n"
                    "        return total\n"
                ),
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "tools/nemotron-rsi/good_mod.py"], cwd=str(repo), check=True)
            cp_good = subprocess.run(
                ["sh", "-c", node14_cmd],
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                cp_good.returncode,
                0,
                msg=f"valid staged file failed gate:\nSTDOUT:\n{cp_good.stdout}\nSTDERR:\n{cp_good.stderr}",
            )

            # 3b) Injected R1-style NameError (`data_path` instead of `pos_path`) -> FAIL with file:line: undefined name
            bad_py = repo / "tools" / "nemotron-rsi" / "routed_skill_trainer.py"
            bad_py.write_text(
                (
                    "def run_train(pos_path):\n"
                    "    with open(data_path, 'r', encoding='utf-8') as fh:\n"
                    "        return fh.read()\n"
                ),
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "tools/nemotron-rsi/routed_skill_trainer.py"], cwd=str(repo), check=True)
            cp_bad = subprocess.run(
                ["sh", "-c", node14_cmd],
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(cp_bad.returncode, 0, msg="expected NameError gate failure on undefined `data_path`")
            self.assertIn(
                "tools/nemotron-rsi/routed_skill_trainer.py:2: undefined name 'data_path'",
                cp_bad.stderr,
            )

            # 3c) Injected AugAssign undefined name + except-as leak -> both caught with exact file:line
            bad_py.write_text(
                (
                    "def leak_test():\n"
                    "    missing_total += 1\n"
                    "    try:\n"
                    "        x = 1\n"
                    "    except ValueError as err:\n"
                    "        x = len(str(err))\n"
                    "    return err\n"
                ),
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "tools/nemotron-rsi/routed_skill_trainer.py"], cwd=str(repo), check=True)
            cp_bad2 = subprocess.run(
                ["sh", "-c", node14_cmd],
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(cp_bad2.returncode, 0)
            self.assertIn(
                "tools/nemotron-rsi/routed_skill_trainer.py:2: undefined name 'missing_total'",
                cp_bad2.stderr,
            )
            self.assertIn(
                "tools/nemotron-rsi/routed_skill_trainer.py:7: undefined name 'err'",
                cp_bad2.stderr,
            )

    def test_stage0_v4_b1_b2_b3_w1_fixes(self) -> None:
        """Regression test for Stage-0 v4 B1 (symmetric M_3 on frozen_G0), B2 (single-counted S2 GPU secs),
        B3 (lock-free Turn-0 reuse sum), and W1 (standalone RSI_100X_V4=1 proposal cap)."""
        import inspect

        sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))
        import open_ended_lineage as oel
        import open_ended_rsi_stage as oers
        import shift_left_verifier as slv

        # W1: standalone RSI_100X_V4=1 resolves 3072 proposal cap
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V4": "1"}), 3072)

        # B1 & B3: frozen_g0 gets symmetric use_meta=_mode_100x_v4_s and no nonlocal counter race
        s_src = inspect.getsource(oers.cmd_search_frontier)
        self.assertIn('_search_arm("frozen_g0", None, use_meta=_mode_100x_v4_s)', s_src)
        self.assertNotIn("nonlocal triage_turn0_reuse_hits", s_src)

        # B2: STOP_DEV_DEAD_FRONTIER single-counts frontier_split_summary.json + includes Branch B meta_eval_receipt
        with tempfile.TemporaryDirectory(prefix="v4-dead-frontier-gpu-") as td:
            tdir = Path(td)
            r_path = tdir / "router.json"
            r_path.write_text('{"k": 2, "adapter_names": {"0": "g2_s0"}}\n', encoding="utf-8")
            st_path = tdir / "champion_state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="meta_epoch_052",
                parent_state_sha256=None,
                base_model_id="test-model",
                router_path=str(r_path),
                router_sha256=oel.sha256_file(r_path),
                router_k=2,
                adapter_registry=(),
                anchor_suites=(),
                exposed_spec_manifests=(),
                lockbox_epoch_next=5,
                policy_genome=oel.PolicyGenome(),
                history=(),
            ).save(st_path)
            ws = tdir / "meta_epoch_053"
            ws.mkdir()
            (ws / "epoch_plan.json").write_text(
                json.dumps(
                    {
                        "epoch_id": "meta_epoch_053",
                        "epoch_index": 53,
                        "router_k": 2,
                        "base_model_id": "test-model",
                        "parent_generation": 2,
                        "target_generation": 3,
                        "parent_champion_sha256": st.state_sha256,
                        "parent_policy_genome": st.policy_genome.to_dict(),
                        "lockbox_due": False,
                    }
                ),
                encoding="utf-8",
            )
            (ws / "propose_frontier_summary.json").write_text(json.dumps({"elapsed_secs": 100.0}), encoding="utf-8")
            (ws / "frontier_split_summary.json").write_text(
                json.dumps({"goldilocks_prefilter": {"elapsed_secs": 35.0}}), encoding="utf-8"
            )
            # Stale search & train receipts MUST be cleared by STOP_DEV_DEAD_FRONTIER
            (ws / "search_frontier_summary.json").write_text(json.dumps({"elapsed_secs": 999.0}), encoding="utf-8")
            (ws / "train_epoch_receipt.json").write_text(json.dumps({"elapsed_secs": 888.0}), encoding="utf-8")
            # Decoupled Branch B receipt MUST be counted in dev_gpu_secs_total!
            (ws / "meta_eval_receipt.json").write_text(json.dumps({"elapsed_secs": 50.0}), encoding="utf-8")

            self.assertEqual(
                oers.main(["skip-train-no-repair-gain", "--ws", str(ws), "--reason", "STOP_DEV_DEAD_FRONTIER"]),
                0,
            )
            self.assertFalse((ws / "search_frontier_summary.json").exists())
            self.assertFalse((ws / "train_epoch_receipt.json").exists())
            self.assertEqual(
                oers.main(["finalize-epoch", "--state-path", str(st_path), "--ws", str(ws)]),
                0,
            )
            reloaded = oel.ChampionState.load(st_path, verify_files=False)
            # Exact single-count: 100.0 (propose) + 35.0 (S2 triage ONCE, not 70!) + 50.0 (Branch B) = 185.0
            self.assertAlmostEqual(float(reloaded.history[-1].dev_gpu_secs), 185.0, places=1)


if __name__ == "__main__":
    unittest.main()
