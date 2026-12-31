"""Verification suite for 100x RSI v3 (Shift-Left Edition) Lattice workflows.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and store `lattice import --data-dir`
  - `sh -n` and `bash -n` syntax on every shell node in:
      * `workflows/open_ended_meta_rsi_3spark_v3.ncl`
      * `workflows/open_ended_meta_rsi_campaign.ncl`
      * `workflows/pre-commit.ncl`
  - `lattice sim --all-branches --json` (100% branch coverage, 0 deadlocks) +
    `lattice sim --fail-at train-epoch --json` (unconditional Merge(settled) restore)
  - Shift-left v3 structural invariants (4-capability Spark-2 trainer gate,
    min-fix-row >= 2 DEV gate, post-train logit-margin kill gate, v3>v2>v1 campaign
    precedence + preflight shift-left contracts, and pre-commit nemotron-rsi/*.py gate)
  - Live offline `RSI_CAMPAIGN_DRY_RUN=1 RSI_100X_V3=1` execution of
    `workflows/open_ended_meta_rsi_campaign.ncl` (single-epoch, two-epoch, and v3>v2 precedence).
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

SHIFT_LEFT_WORKFLOWS = (
    "open_ended_meta_rsi_3spark_v3.ncl",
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


class TestShiftLeftV3Workflows(unittest.TestCase):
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
        with tempfile.TemporaryDirectory(prefix=f"lattice-v3-{workflow_id}-") as td:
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

    def test_lint_strict_and_import_check_for_v3_campaign_and_pre_commit(self) -> None:
        assert self.lattice_bin is not None
        with tempfile.TemporaryDirectory(prefix="lattice-v3-imp-") as td:
            data_dir = Path(td) / "store"
            for wf_name in SHIFT_LEFT_WORKFLOWS:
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
        for wf_name in SHIFT_LEFT_WORKFLOWS:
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

    def test_lattice_sim_all_branches_and_failure_custody(self) -> None:
        assert self.lattice_bin is not None
        expected = {
            "open_ended_meta_rsi_3spark_v3.ncl": (4, 6),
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

            if wf_name == "open_ended_meta_rsi_3spark_v3.ncl":
                # Verify kill_eval scenario executes skip-eval-shift-left-kill, skips eval-epoch, and finishes cleanly
                kill_scenarios = [
                    sc
                    for sc in sim["scenarios"]
                    if any(
                        d["condition_node"] == "post-train-margin-gate" and d["selected_branch"] == "kill_eval"
                        for d in sc["decisions"]
                    )
                ]
                self.assertEqual(len(kill_scenarios), 1)
                ksc = kill_scenarios[0]
                self.assertIn("check-train-margin-gate", ksc["executed_nodes"])
                self.assertIn("skip-eval-shift-left-kill", ksc["executed_nodes"])
                self.assertIn("finalize-epoch", ksc["executed_nodes"])
                self.assertIn("restore-3spark-vllm-dsv41", ksc["executed_nodes"])
                self.assertIn("eval-epoch", ksc["skipped_nodes"])
                self.assertIn("seal-and-eval-t3-lockbox", ksc["skipped_nodes"])

        # Failure injection at train-epoch MUST still execute unconditional Merge("settled") custody restore
        fail_cp = subprocess.run(
            [
                self.lattice_bin,
                "sim",
                "--fail-at",
                "train-epoch",
                "--json",
                str(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v3.ncl"),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(fail_cp.returncode, 0, msg=fail_cp.stderr)
        fail_sim = json.loads(fail_cp.stdout)
        self.assertEqual(fail_sim["deadlocked_scenarios"], 0)
        for sc in fail_sim["scenarios"]:
            self.assertIn("merge-settled-restore", sc["executed_nodes"])
            self.assertIn("restore-3spark-vllm-dsv41", sc["executed_nodes"])

    def test_v3_dag_shift_left_invariants_and_gate_logic(self) -> None:
        v3 = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_3spark_v3.ncl")
        self.assertEqual(v3["meta"]["name"], "open-ended-meta-rsi-3spark-v3")
        cfgs = {c["node_id"]: c for c in v3["configs"]}

        # Node 0: all 4 trainer capabilities checked twice (EOF_TR1 + EOF_TR2) + rsync/tar fallback
        boot_cmd = cfgs[0]["command"]
        for cap in (
            '"logit_margin_probe_in_vram"',
            '"weight_surgery_margin_sweep"',
            '"orpo_exact_2pass_fast"',
            '"orpo_diff_masked"',
        ):
            self.assertGreaterEqual(boot_cmd.count(cap), 2, msg=f"missing trainer capability {cap}")
        self.assertIn("command -v rsync", boot_cmd)
        self.assertIn("tar czf -", boot_cmd)

        # Node 5 & 6: min fix rows default 2
        self.assertIn("RSI_MIN_FIX_ROWS_FOR_EVAL:-2", cfgs[5]["command"])
        self.assertEqual(
            cfgs[6]["condition_branches"],
            [
                {"label": "run_train", "predicate": "eq:RUN_TRAIN"},
                {"label": "stop_dev", "predicate": "ne:RUN_TRAIN"},
            ],
        )

        # Node 16 -> 17 -> 18 -> 19 / 24 -> 25 -> 27 -> 28 -> 29 -> 30
        self.assertEqual(cfgs[16]["merge_policy"], "all")
        self.assertEqual(cfgs[16]["merge_required_inputs"], ["train_done", "meta_done"])
        self.assertIn("pre_eval_gate_verdict", cfgs[17]["command"])
        self.assertIn("train_epoch_receipt.json", cfgs[17]["command"])
        self.assertEqual(
            cfgs[18]["condition_branches"],
            [
                {"label": "run_eval", "predicate": "eq:PROCEED_EVAL"},
                {"label": "kill_eval", "predicate": "ne:PROCEED_EVAL"},
            ],
        )
        self.assertIn("--reason STOP_DEV_POISONED_OR_WEAK", cfgs[24]["command"])
        self.assertEqual(cfgs[25]["merge_policy"], "first")
        self.assertEqual(cfgs[25]["merge_required_inputs"], ["eval_done", "kill_eval_done"])
        self.assertEqual(cfgs[29]["merge_policy"], "settled")

        # Live execution of Node 17 check-train-margin-gate shell command on synthetic workspaces
        with tempfile.TemporaryDirectory(prefix="v3-margin-gate-") as td:
            for name, payload, expected_out in (
                ("missing_file", None, "PROCEED_EVAL"),
                ("missing_key", {"status": "ok"}, "PROCEED_EVAL"),
                ("proceed", {"pre_eval_gate_verdict": "PROCEED_EVAL"}, "PROCEED_EVAL"),
                ("poisoned", {"pre_eval_gate_verdict": "STOP_DEV_POISONED_OR_WEAK"}, "STOP_DEV_POISONED_OR_WEAK"),
                ("other_stop", {"pre_eval_gate_verdict": "STOP_MARGIN_REGRESSION"}, "STOP_DEV_POISONED_OR_WEAK"),
            ):
                ws = Path(td) / name
                ws.mkdir()
                if payload is not None:
                    (ws / "train_epoch_receipt.json").write_text(json.dumps(payload), encoding="utf-8")
                env = os.environ.copy()
                env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
                env["RSI_LAB_ROOT"] = str(REPO_ROOT)
                env["RSI_OPEN_ENDED_WS_DIR"] = str(ws)
                cp = subprocess.run(
                    ["sh", "-c", cfgs[17]["command"]],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(cp.returncode, 0, msg=f"{name}: {cp.stderr}")
                self.assertEqual(cp.stdout, expected_out, msg=name)

            # Live execution of Node 5 min-fix-row >= 2 gate expression
            gate_snippet = cfgs[5]["command"].split('MIN_FIX="', 1)[1]
            gate_cmd = 'set -eu; W="${RSI_OPEN_ENDED_WS_DIR:?}"; MIN_FIX="' + gate_snippet
            for name, payload, extra_env, expected_out in (
                ("zero_fixes", {"g_next_fix_rows": 0, "g_next_sft_rows": 4}, {}, "STOP_DEV_NO_REPAIR_GAIN"),
                ("one_fix_ep50_killed", {"g_next_fix_rows": 1, "g_next_sft_rows": 4}, {}, "STOP_DEV_NO_REPAIR_GAIN"),
                ("two_fixes_runs", {"g_next_fix_rows": 2, "g_next_sft_rows": 4}, {}, "RUN_TRAIN"),
                (
                    "one_fix_override_min1",
                    {"g_next_fix_rows": 1, "g_next_sft_rows": 4},
                    {"RSI_MIN_FIX_ROWS_FOR_EVAL": "1"},
                    "RUN_TRAIN",
                ),
                (
                    "zero_fix_allow_override",
                    {"g_next_fix_rows": 0, "g_next_sft_rows": 0},
                    {"RSI_ALLOW_ZERO_REPAIR_TRAIN": "1"},
                    "RUN_TRAIN",
                ),
            ):
                ws = Path(td) / f"fix_{name}"
                ws.mkdir()
                (ws / "search_frontier_summary.json").write_text(json.dumps(payload), encoding="utf-8")
                env = os.environ.copy()
                env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
                env["RSI_OPEN_ENDED_WS_DIR"] = str(ws)
                env.update(extra_env)
                cp = subprocess.run(
                    ["sh", "-c", gate_cmd],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(cp.returncode, 0, msg=f"{name}: {cp.stderr}")
                self.assertEqual(cp.stdout, expected_out, msg=name)

    def test_pre_commit_nemotron_py_shift_left_route(self) -> None:
        pc = _export_nickel(WORKFLOWS_DIR / "pre-commit.ncl")
        cfgs = {c["node_id"]: c for c in pc["configs"]}
        self.assertIn("--rule nemotron_py=tools/nemotron-rsi/*.py", cfgs[1]["command"])
        self.assertEqual(
            cfgs[7]["condition_branches"],
            [{"label": "run_nemotron_py", "predicate": "json_eq:/has_nemotron_py=true"}],
        )
        self.assertIn("tools/nemotron-rsi/*.py", cfgs[14]["command"])
        self.assertIn("compile(", cfgs[14]["command"])
        self.assertEqual(
            cfgs[20]["merge_required_inputs"],
            ["hygiene", "rust", "nssa", "contracts", "vault_agents", "nemotron_py"],
        )

    def test_campaign_v3_contract_and_offline_dry_run(self) -> None:
        camp = _export_nickel(WORKFLOWS_DIR / "open_ended_meta_rsi_campaign.ncl")
        cfgs = {c["node_id"]: c for c in camp["configs"]}
        for nid in (0, 1, 4):
            cmd = cfgs[nid]["command"]
            v3_pos = cmd.find("RSI_100X_V3")
            v2_pos = cmd.find("RSI_100X_V2")
            self.assertGreater(v3_pos, 0, msg=f"node {nid} missing RSI_100X_V3")
            self.assertGreater(v2_pos, v3_pos, msg=f"node {nid} must check RSI_100X_V3 before RSI_100X_V2")
            self.assertIn("open_ended_meta_rsi_3spark_v3.ncl", cmd)
            self.assertIn("open-ended-meta-rsi-3spark-v3", cmd)
        self.assertIn("MNEME_CMD", cfgs[0]["command"])
        self.assertIn("docs/architecture.mneme", cfgs[0]["command"])
        self.assertIn("--strict", cfgs[0]["command"])
        self.assertIn("sim --all-branches", cfgs[0]["command"])

        # Single-epoch offline dry-run with RSI_100X_V3=1 (and RSI_100X_V2=1 to confirm v3 precedence!)
        with tempfile.TemporaryDirectory(prefix="campaign-v3-dry-1-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V3": "1",
                    "RSI_100X_V2": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_v3_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["workflow_ncl"], "open_ended_meta_rsi_3spark_v3.ncl")
            self.assertEqual(pre["workflow_name"], "open-ended-meta-rsi-3spark-v3")
            self.assertTrue(pre["mode_100x_v3"])
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            summary = json.loads((ws / "campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_dry_run")

        # Two-epoch offline dry-run with RSI_100X_V3=1
        with tempfile.TemporaryDirectory(prefix="campaign-v3-dry-2-") as td:
            ws = Path(td) / "ws"
            obs = self._run_lattice_local(
                "open_ended_meta_rsi_campaign.ncl",
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": self.lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_100X_V3": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_epoch_v3_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "meta_epoch_v3_dry_b",
                },
            )
            self.assertEqual(obs["status"], "succeeded")
            self.assertEqual(obs["failures"], 0)
            self.assertTrue((ws / "epoch_a.json").is_file())
            self.assertTrue((ws / "epoch_b.json").is_file())
            self.assertTrue((ws / "mneme_b.json").is_file())

    def test_stage0_b1_pre_expansion_triage_unwraps_row_and_poisoned_stop_counts_train_gpu(self) -> None:
        """Verify Stage-0 B1 (prow['row'] unwrap + dropped counters) and S1 STOP_DEV_POISONED_OR_WEAK accounting."""
        sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))
        import open_ended_lineage as oel
        import open_ended_rsi_stage as oers

        # B1: Verify pre-expansion triage unwraps prow["row"] and recomputes saturated_dropped / dead_dropped
        import inspect

        exp_src = inspect.getsource(oers.cmd_expand_router_and_split)
        self.assertIn('raw_row = prow.get("row") if isinstance(prow.get("row"), Mapping) else prow', exp_src)
        self.assertIn("saturated_dropped_final", exp_src)
        self.assertIn("dead_dropped_final", exp_src)

        # S1: skip-train-no-repair-gain --reason STOP_DEV_POISONED_OR_WEAK preserves train_epoch_receipt.json
        # and finalize-epoch includes train_epoch_receipt.json's dev_gpu_secs in dev_gpu_secs_total!
        with tempfile.TemporaryDirectory(prefix="v3-stop-poisoned-") as td:
            tdir = Path(td)
            r_path = tdir / "router.json"
            r_path.write_text('{"k": 2, "adapter_names": {"0": "g2_s0"}}\n', encoding="utf-8")
            st_path = tdir / "champion_state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="meta_epoch_050",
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
            )
            st = st.save(st_path)
            ws = tdir / "meta_epoch_051"
            ws.mkdir()
            (ws / "epoch_plan.json").write_text(
                json.dumps(
                    {
                        "epoch_id": "meta_epoch_051",
                        "epoch_index": 51,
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
            (ws / "propose_frontier_summary.json").write_text(json.dumps({"elapsed_secs": 10.0}), encoding="utf-8")
            (ws / "expand_router_summary.json").write_text(
                json.dumps({"goldilocks_prefilter": {"elapsed_secs": 12.0}}), encoding="utf-8"
            )
            (ws / "search_frontier_summary.json").write_text(json.dumps({"elapsed_secs": 20.0}), encoding="utf-8")
            (ws / "train_epoch_receipt.json").write_text(
                json.dumps({"elapsed_secs": 123.5, "pre_eval_gate_verdict": "STOP_DEV_POISONED_OR_WEAK"}),
                encoding="utf-8",
            )
            rc1 = oers.main(
                [
                    "skip-train-no-repair-gain",
                    "--ws",
                    str(ws),
                    "--reason",
                    "STOP_DEV_POISONED_OR_WEAK",
                ]
            )
            self.assertEqual(rc1, 0)
            # train_epoch_receipt.json MUST be preserved (not overwritten with 0.0!)
            tr = json.loads((ws / "train_epoch_receipt.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(tr["elapsed_secs"]), 123.5)
            ev = json.loads((ws / "epoch_eval_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(ev["early_stop_reason"], "STOP_DEV_POISONED_OR_WEAK")
            self.assertEqual(ev["pre_lockbox_hold_reason"], "STOP_DEV_POISONED_OR_WEAK")

            rc2 = oers.main(["finalize-epoch", "--state-path", str(st_path), "--ws", str(ws)])
            self.assertEqual(rc2, 0)
            fv = json.loads((ws / "epoch_final_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(fv["verdict"], "HOLD")
            self.assertEqual(fv["hold_reason"], "STOP_DEV_POISONED_OR_WEAK")
            reloaded = oel.ChampionState.load(st_path, verify_files=False)
            self.assertAlmostEqual(float(reloaded.history[-1].dev_gpu_secs), 165.5, places=1)


if __name__ == "__main__":
    unittest.main()
