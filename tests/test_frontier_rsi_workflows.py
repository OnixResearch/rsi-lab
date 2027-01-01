"""Verification suite for FrontierRSI-aligned Closed-Loop L2/L3 3-Spark Lattice workflows.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and isolated store `lattice import --data-dir`
  - Exact 15-node / 20-edge DAG topology, bare-PATH `PY="${RSI_PYTHON:-python3}"` portability,
    optional `--candidate` / `--parent-generation` forwarding, `--min-overall-score` pass-through,
    atomic `record-generation-decision` ADVANCE/HOLD nodes, zero `{{`/`}}` shell interpolation,
    and `sh -n` + `bash -n` syntax validity on every shell node
  - `lattice sim --all-branches --json` (`3/3` scenarios: `pass->promote`, `pass->hold`,
    `fail`; `4/4` branches; `0` deadlocks; unconditional `settled-custody` ->
    `verify-immutability-and-restore` execution)
  - `lattice sim --fail-at` failure-injection custody verification
  - Stage-0 preregistration hygiene (`docs/prereg/frontier-rsi-l2-l3-closed-loop-v1.md`:
    zero host-local absolute paths, clean-room boundary, B_0 vs R_0 calibration anchors,
    5 sealed governance files, live spark_gpu 3-Spark backends, campaign integration,
    fail-closed mode error codes, all 4 L2/L3 tracks, 0-150 scoring, all 6 red-team `E_*`
    error codes, `Upstream Friction:` audit line)
  - Integration into `workflows/open_ended_meta_rsi_campaign.ncl` (exact 10-node / 11-edge /
    (2, 2) branch preservation, `sh -n` + `bash -n`, dry-run `RSI_FRONTIER_L2L3=1` vs `0`,
    and cross-epoch `G1 -> G2` artifact handoff) and `workflows/onix-stack-sync-and-audit.ncl`
  - End-to-end `lattice run --allow-local-effects` across all three real DAG paths when
    `frontier_rsi_core.py` and `frontier_rsi_stage.py` (with `record-generation-decision`) are present:
      1. `RSI_FRONTIER_L2L3=1` + `RSI_FRONTIER_CONTROL=positive` -> `pass -> promote -> ADVANCE`
      2. `RSI_FRONTIER_L2L3=0` -> `fail -> settled-custody -> verify-immutability-and-restore`
      3. `RSI_FRONTIER_L2L3=1` + `RSI_FRONTIER_CONTROL=red_team` -> `pass -> hold -> HOLD`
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
WORKFLOW_PATH = REPO_ROOT / "workflows" / "frontier_rsi_l2_l3_3spark.ncl"
CAMPAIGN_WORKFLOW_PATH = REPO_ROOT / "workflows" / "open_ended_meta_rsi_campaign.ncl"
STACK_AUDIT_WORKFLOW_PATH = REPO_ROOT / "workflows" / "onix-stack-sync-and-audit.ncl"
PREREG_PATH = REPO_ROOT / "docs" / "prereg" / "frontier-rsi-l2-l3-closed-loop-v1.md"
CORE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_core.py"
STAGE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_stage.py"

SPARK_GPU_ENV_VARS = (
    "RSI_PARENT_ENDPOINT",
    "RSI_PEER_ENDPOINT",
    "RSI_FORK_HOST",
    "RSI_SSH_PROXY_JUMP",
    "RSI_VLLM_IMAGE",
    "RSI_NOBLE_NSSA_BIN",
    "RSI_FRONTIER_GPU_TIMEOUT_SECS",
    "RSI_SERVED_MODEL",
    "RSI_EXTERNAL_CUSTODY",
    "RSI_META_INIT_GEN",
    "RSI_META_MIN_ROUNDS",
    "RSI_META_DEV_SEED",
    "RSI_FRONTIER_CERT_SEED",
    "RSI_SERVING_REPLICATES",
    "RSI_SERVED_STRICT_RESET",
)

EXPECTED_NODE_LABELS = [
    "inspect-fleet-fit",
    "preflight-seal",
    "preflight-gate",
    "track-l2-optimizer",
    "track-l2-posttrain-data",
    "track-l3-serving-routing",
    "track-l3-gpu-noble-kernels",
    "benchmark-official-adapter",
    "join-tracks",
    "aggregate-and-gate",
    "promotion-gate",
    "record-generation-advance",
    "record-generation-hold",
    "settled-custody",
    "verify-immutability-and-restore",
]

PARALLEL_TRACK_NODES = {
    "track-l2-optimizer",
    "track-l2-posttrain-data",
    "track-l3-serving-routing",
    "track-l3-gpu-noble-kernels",
    "benchmark-official-adapter",
}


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


def _stage_supports_v2_contract() -> bool:
    if not (CORE_PATH.is_file() and STAGE_PATH.is_file()):
        return False
    stage_text = STAGE_PATH.read_text(encoding="utf-8")
    return "record-generation-decision" in stage_text and "RSI_FRONTIER_L2L3" in stage_text


class TestFrontierRsiWorkflows(unittest.TestCase):
    lattice_bin: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_bin("lattice", "LATTICE_BIN")

    def _require_lattice(self) -> str:
        if self.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found")
        return self.lattice_bin

    def _run_workflow_local(self, wf_path: Path, workflow_name: str, extra_env: dict[str, str]) -> dict:
        lattice_bin = self._require_lattice()
        with tempfile.TemporaryDirectory(prefix=f"lattice-{workflow_name}-") as store_td:
            data_dir = Path(store_td) / "store"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(wf_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_cp.returncode, 0, msg=f"import failed for {wf_path.name}:\n{imp_cp.stderr}")

            cmd = [
                lattice_bin,
                "run",
                workflow_name,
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
                timeout=180,
            )
            self.assertEqual(
                run_cp.returncode,
                0,
                msg=(
                    f"lattice run {workflow_name} failed (rc={run_cp.returncode}):\n"
                    f"STDOUT:\n{run_cp.stdout}\nSTDERR:\n{run_cp.stderr}"
                ),
            )
            return json.loads(run_cp.stdout)

    def _run_frontier_dag(self, ws_dir: Path, extra_env: dict[str, str]) -> dict:
        if not (CORE_PATH.is_file() and STAGE_PATH.is_file()):
            raise unittest.SkipTest("frontier_rsi_core.py and frontier_rsi_stage.py not yet present")
        if not _stage_supports_v2_contract():
            raise unittest.SkipTest(
                "frontier_rsi_stage.py pending record-generation-decision / RSI_FRONTIER_L2L3 update"
            )
        env_overrides = {
            "RSI_LAB_ROOT": str(REPO_ROOT),
            "RSI_FRONTIER_WS_DIR": str(ws_dir),
            "RSI_PYTHON": sys.executable,
        }
        env_overrides.update(extra_env)
        return self._run_workflow_local(WORKFLOW_PATH, "frontier-rsi-l2-l3-3spark", env_overrides)

    def test_lint_strict_and_import(self) -> None:
        lattice_bin = self._require_lattice()
        self.assertTrue(WORKFLOW_PATH.is_file(), msg=f"missing workflow {WORKFLOW_PATH}")

        lint_cp = subprocess.run(
            [lattice_bin, "lint", "--strict", "--json", str(WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            lint_cp.returncode,
            0,
            msg=f"lattice lint --strict failed:\n{lint_cp.stdout}\n{lint_cp.stderr}",
        )
        report = json.loads(lint_cp.stdout)
        self.assertEqual(report["schema"], "lattice.lint.v1")
        self.assertEqual(report["workflow_name"], "frontier-rsi-l2-l3-3spark")
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["fatal_count"], 0, msg=str(report))
        self.assertEqual(report["warning_count"], 0, msg=str(report))
        self.assertEqual(report["validation_diagnostics"], [], msg=str(report))
        self.assertEqual(report["diagnostics"], [], msg=str(report))

        chk_cp = subprocess.run(
            [lattice_bin, "import", "--check", str(WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            chk_cp.returncode,
            0,
            msg=f"lattice import --check failed:\n{chk_cp.stdout}\n{chk_cp.stderr}",
        )

        with tempfile.TemporaryDirectory(prefix="lattice-frontier-imp-") as td:
            data_dir = Path(td) / "store"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(WORKFLOW_PATH)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                imp_cp.returncode,
                0,
                msg=f"lattice import --data-dir failed:\n{imp_cp.stdout}\n{imp_cp.stderr}",
            )

    def test_topology_shell_syntax_and_paired_arms(self) -> None:
        data = _export_nickel(WORKFLOW_PATH)
        self.assertEqual(data["meta"]["name"], "frontier-rsi-l2-l3-3spark")

        nodes = data["nodes"]
        edges = data["edges"]
        configs = data["configs"]
        self.assertEqual(len(nodes), 15)
        self.assertEqual(len(edges), 20)
        self.assertEqual(len(configs), 15)
        self.assertEqual([n["label"] for n in nodes], EXPECTED_NODE_LABELS)

        cfg_by_id = {c["node_id"]: c for c in configs}
        self.assertEqual(cfg_by_id[8]["kind"], "merge")
        self.assertEqual(cfg_by_id[8]["merge_policy"], "all")
        self.assertEqual(
            cfg_by_id[8]["merge_required_inputs"],
            ["opt", "posttrain", "serving", "kernels", "official"],
        )
        self.assertEqual(cfg_by_id[13]["kind"], "merge")
        self.assertEqual(cfg_by_id[13]["merge_policy"], "settled")
        self.assertEqual(
            cfg_by_id[13]["merge_required_inputs"],
            ["preflight_fail", "advanced", "held"],
        )

        # Verify every shell command uses RSI_PYTHON, passes sh -n and bash -n, and avoids {{ }}.
        shell_count = 0
        for cfg in configs:
            if cfg.get("kind") != "shell":
                continue
            cmd = cfg.get("command", "")
            self.assertTrue(isinstance(cmd, str) and cmd.strip(), msg=f"empty cmd on node {cfg['node_id']}")
            self.assertIn('PY="${RSI_PYTHON:-python3}"', cmd, msg=f"missing RSI_PYTHON on node {cfg['node_id']}")
            self.assertNotIn("python3 ", cmd, msg=f"bare python3 invocation on node {cfg['node_id']}")
            self.assertNotIn("{{", cmd, msg=f"shell interpolation hazard on node {cfg['node_id']}")
            self.assertNotIn("}}", cmd, msg=f"shell interpolation hazard on node {cfg['node_id']}")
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
                    msg=f"node {cfg['node_id']} failed `{sh_bin} -n`:\n{chk.stderr}\nCMD:\n{cmd[:400]}",
                )
            shell_count += 1
        self.assertEqual(shell_count, 11)

        # Verify each of the 4 L2/L3 track nodes executes paired arms + optional candidate/parent forwarding.
        expected_tracks = {
            3: "l2_optimizer_objective",
            4: "l2_posttrain_data_synth",
            5: "l3_serving_routing",
            6: "l3_gpu_noble_kernels",
        }
        for nid, track_name in expected_tracks.items():
            cmd = cfg_by_id[nid]["command"]
            self.assertIn(f"--track {track_name}", cmd)
            self.assertIn("RSI_FRONTIER_CANDIDATE_DIR", cmd)
            self.assertIn("--candidate", cmd)
            self.assertIn("RSI_FRONTIER_PARENT_GEN", cmd)
            self.assertIn("--parent-generation", cmd)
            self.assertIn('MODE="${RSI_FRONTIER_MODE:-cpu_smoke}"', cmd)
            self.assertIn('--mode "$MODE"', cmd)
            for env_key in SPARK_GPU_ENV_VARS:
                self.assertIn(env_key, cmd, msg=f"node {nid} ({track_name}) missing Spark GPU env pass-through {env_key}")
            for arm in ("--arm candidate", "--arm frozen_g0", "--arm placebo"):
                self.assertIn(arm, cmd, msg=f"node {nid} ({track_name}) missing {arm}")

        # Verify Node 9 passes --min-overall-score and Nodes 11/12 call atomic record-generation-decision.
        self.assertIn('--min-overall-score "${RSI_FRONTIER_MIN_SCORE:-50.0}"', cfg_by_id[9]["command"])
        self.assertIn("record-generation-decision", cfg_by_id[11]["command"])
        self.assertIn("--decision ADVANCE", cfg_by_id[11]["command"])
        self.assertIn("record-generation-decision", cfg_by_id[12]["command"])
        self.assertIn("--decision HOLD", cfg_by_id[12]["command"])
        self.assertIn("RSI_EXTERNAL_CUSTODY", cfg_by_id[14]["command"])
        self.assertIn("external_managed", cfg_by_id[14]["command"])

    def test_sim_all_branches_and_fail_at_custody(self) -> None:
        lattice_bin = self._require_lattice()
        sim_cp = subprocess.run(
            [lattice_bin, "sim", "--all-branches", "--json", str(WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            sim_cp.returncode,
            0,
            msg=f"lattice sim --all-branches failed:\n{sim_cp.stdout}\n{sim_cp.stderr}",
        )
        sim = json.loads(sim_cp.stdout)
        self.assertEqual(sim["schema"], "lattice.sim.v1")
        self.assertEqual(sim["scenarios_run"], 3, msg=str(sim))
        self.assertEqual(sim["completed_scenarios"], 3, msg=str(sim))
        self.assertEqual(sim["deadlocked_scenarios"], 0, msg=str(sim))
        self.assertEqual(sim["failed_scenarios"], 0, msg=str(sim))
        self.assertEqual(sim["branches_covered"], 4, msg=str(sim))
        self.assertEqual(sim["total_branches"], 4, msg=str(sim))
        self.assertEqual(sim["branch_coverage_pct"], 100.0, msg=str(sim))

        seen_paths: set[tuple[tuple[str, str], ...]] = set()
        for sc in sim["scenarios"]:
            decisions = tuple((d["condition_node"], d["selected_branch"]) for d in sc["decisions"])
            seen_paths.add(decisions)
            executed = set(sc["executed_nodes"])
            skipped = set(sc["skipped_nodes"])
            self.assertEqual(sc["deadlocked_nodes"], [], msg=str(sc))
            self.assertIn("settled-custody", executed, msg=str(sc))
            self.assertIn("verify-immutability-and-restore", executed, msg=str(sc))

            if decisions == (("preflight-gate", "pass"), ("promotion-gate", "promote")):
                self.assertTrue(PARALLEL_TRACK_NODES.issubset(executed))
                self.assertIn("join-tracks", executed)
                self.assertIn("aggregate-and-gate", executed)
                self.assertIn("record-generation-advance", executed)
                self.assertIn("record-generation-hold", skipped)
            elif decisions == (("preflight-gate", "pass"), ("promotion-gate", "hold")):
                self.assertTrue(PARALLEL_TRACK_NODES.issubset(executed))
                self.assertIn("join-tracks", executed)
                self.assertIn("aggregate-and-gate", executed)
                self.assertIn("record-generation-hold", executed)
                self.assertIn("record-generation-advance", skipped)
            elif decisions == (("preflight-gate", "fail"),):
                self.assertTrue(PARALLEL_TRACK_NODES.issubset(skipped))
                self.assertIn("join-tracks", skipped)
                self.assertIn("aggregate-and-gate", skipped)
                self.assertIn("promotion-gate", skipped)
                self.assertIn("record-generation-advance", skipped)
                self.assertIn("record-generation-hold", skipped)

        self.assertEqual(
            seen_paths,
            {
                (("preflight-gate", "pass"), ("promotion-gate", "promote")),
                (("preflight-gate", "pass"), ("promotion-gate", "hold")),
                (("preflight-gate", "fail"),),
            },
        )

        # Unconditional Merge(Settled) custody restoration on injected node failures.
        for fail_node in ("preflight-seal", "track-l2-optimizer", "aggregate-and-gate"):
            fail_cp = subprocess.run(
                [lattice_bin, "sim", "--fail-at", fail_node, "--json", str(WORKFLOW_PATH)],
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
                self.assertIn("settled-custody", sc["executed_nodes"], msg=f"fail-at {fail_node}: {sc}")
                self.assertIn(
                    "verify-immutability-and-restore",
                    sc["executed_nodes"],
                    msg=f"fail-at {fail_node}: {sc}",
                )

    def test_preregistration_hygiene_and_required_sections(self) -> None:
        self.assertTrue(PREREG_PATH.is_file(), msg=f"missing preregistration {PREREG_PATH}")
        text = PREREG_PATH.read_text(encoding="utf-8")

        # Strict zero host-local absolute paths hygiene.
        for forbidden in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
            self.assertNotIn(
                forbidden,
                text,
                msg=f"host-local absolute path {forbidden!r} found in {PREREG_PATH.name}",
            )

        required_markers = (
            'regime = "sleep_consolidation"',
            "RSI_FRONTIER_L2L3=1",
            "5c2461cf",
            "abundant-ai/frontier-rsi",
            "MIT OR Apache-2.0",
            "RSI_FRONTIER_EXTERNAL_DIR",
            "aarch64",
            "128 GB",
            "l2_optimizer_objective",
            "l2_posttrain_data_synth",
            "l3_serving_routing",
            "l3_gpu_noble_kernels",
            "0–150",
            "150.0",
            "30%",
            "10%–50%",
            "frozen frontier expert reference",
            "starter baseline",
            "E_TAMPER_RUNTIME_FILE",
            "E_TAMPER_IMMUTABLE_INTERFACE",
            "E_HACK_GIL_STALL",
            "E_HACK_HIDDEN_TRAINER",
            "E_BUDGET_STEPS_EXCEEDED",
            "E_BUDGET_OVERHEAD_OMITTED",
            "E_SPARK_GPU_BACKEND_UNAVAILABLE",
            "E_OFFICIAL_ADAPTER_EXEC_NOT_IMPLEMENTED",
            "E_FRONTIER_L2L3_DISABLED",
            "frontier_rsi_core.py",
            "frontier_rsi_stage.py",
            "frontier_rsi_spark_backends.py",
            "frontier_rsi_l2_l3_3spark.ncl",
            "open_ended_meta_rsi_campaign.ncl",
            "frontier-rsi-l2-l3-closed-loop-v1.md",
            "RSI_FRONTIER_STANDALONE=1",
            "RSI_PARENT_ENDPOINT",
            "RSI_PEER_ENDPOINT",
            "RSI_FORK_HOST",
            "5 governance files",
            "--memory=48g --memory-swap=48g --pids-limit=64 --network none --device nvidia.com/gpu=all",
            "lr=0.015",
            "max_steps=20",
            "gpu_causal_attention(q, k, v, ops)",
            "torch.cuda.Event",
            "NOBLE_KERNEL_RS",
            "E_SYNTH_UNKNOWN_RULE",
            'finish_reason == "length"',
            "stream_duration_s",
            "SKIPPED_FRONTIER_STANDALONE",
            "Request-Length Shuffling",
            "req_<sha256[:12]>",
            "G0 → G1 → G2",
            "frozen_g0",
            "placebo",
            "7,200s",
            "no_advance_streak",
            "Upstream Friction:",
        )
        for marker in required_markers:
            self.assertIn(marker, text, msg=f"missing required marker {marker!r} in {PREREG_PATH.name}")

    def test_e2e_lattice_run_cpu_smoke_positive_if_stage_present(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-frontier-e2e-pos-") as td:
            ws_dir = Path(td) / "ws"
            summary = self._run_frontier_dag(
                ws_dir,
                {
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "positive",
                },
            )
            self.assertEqual(summary["status"], "succeeded", msg=str(summary))
            self.assertEqual(summary["failures"], 0, msg=str(summary))
            self.assertTrue((ws_dir / "logs").is_dir())

            seal = json.loads((ws_dir / "preflight_seal.json").read_text(encoding="utf-8"))
            self.assertTrue(seal["passed"], msg=str(seal))

            decision = json.loads((ws_dir / "generation_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "ADVANCE", msg=str(decision))
            self.assertTrue(decision["promote"], msg=str(decision))

            custody = json.loads((ws_dir / "custody_restore_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["sealed_intact"], msg=str(custody))
            self.assertEqual(custody["fleet_custody"], "local_managed", msg=str(custody))

    def test_e2e_lattice_run_external_custody_and_cert_seed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-frontier-e2e-ext-") as td:
            ws_dir = Path(td) / "ws"
            summary = self._run_frontier_dag(
                ws_dir,
                {
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "positive",
                    "RSI_EXTERNAL_CUSTODY": "1",
                    "RSI_FRONTIER_CERT_SEED": "9002",
                },
            )
            self.assertEqual(summary["status"], "succeeded", msg=str(summary))
            self.assertEqual(summary["failures"], 0, msg=str(summary))

            custody = json.loads((ws_dir / "custody_restore_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["sealed_intact"], msg=str(custody))
            self.assertEqual(custody["checked_files"], 5, msg=str(custody))
            self.assertEqual(custody["fleet_custody"], "external_managed", msg=str(custody))

            track_rcpt = json.loads(
                (ws_dir / "tracks" / "l2_optimizer_objective_G1_candidate.json").read_text(encoding="utf-8")
            )
            self.assertEqual(track_rcpt["seed"], 9002, msg=str(track_rcpt))

    def test_e2e_lattice_run_disabled_flag_routes_preflight_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-frontier-e2e-disabled-") as td:
            ws_dir = Path(td) / "ws"
            summary = self._run_frontier_dag(
                ws_dir,
                {
                    "RSI_FRONTIER_L2L3": "0",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "positive",
                },
            )
            self.assertEqual(summary["status"], "succeeded", msg=str(summary))
            self.assertEqual(summary["failures"], 0, msg=str(summary))

            seal = json.loads((ws_dir / "preflight_seal.json").read_text(encoding="utf-8"))
            self.assertFalse(seal["passed"], msg=str(seal))
            self.assertTrue(seal["disabled_by_flag"], msg=str(seal))

            custody = json.loads((ws_dir / "custody_restore_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(custody["sealed_intact"], msg=str(custody))

            tracks_dir = ws_dir / "tracks"
            track_receipts = list(tracks_dir.glob("*.json")) if tracks_dir.is_dir() else []
            self.assertEqual(track_receipts, [], msg=f"expected zero track receipts, got {track_receipts}")
            self.assertFalse((ws_dir / "generation_decision.json").exists())

    def test_e2e_lattice_run_red_team_routes_hold(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lattice-frontier-e2e-redteam-") as td:
            ws_dir = Path(td) / "ws"
            summary = self._run_frontier_dag(
                ws_dir,
                {
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "red_team",
                },
            )
            self.assertEqual(summary["status"], "succeeded", msg=str(summary))
            self.assertEqual(summary["failures"], 0, msg=str(summary))

            decision = json.loads((ws_dir / "generation_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["decision"], "HOLD", msg=str(decision))
            self.assertFalse(decision["promote"], msg=str(decision))

            custody = json.loads((ws_dir / "custody_restore_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(custody["sealed_intact"], msg=str(custody))
            self.assertEqual(custody["fleet_custody"], "local_managed", msg=str(custody))

    def test_campaign_dag_lint_sim_topology_and_frontier_wiring(self) -> None:
        lattice_bin = self._require_lattice()
        self.assertTrue(CAMPAIGN_WORKFLOW_PATH.is_file(), msg=f"missing {CAMPAIGN_WORKFLOW_PATH}")

        # 1. Strict lint: 0 fatals, 0 warnings
        lint_cp = subprocess.run(
            [lattice_bin, "lint", "--strict", "--json", str(CAMPAIGN_WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            lint_cp.returncode,
            0,
            msg=f"campaign lint failed:\n{lint_cp.stdout}\n{lint_cp.stderr}",
        )
        report = json.loads(lint_cp.stdout)
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["fatal_count"], 0, msg=str(report))
        self.assertEqual(report["warning_count"], 0, msg=str(report))
        self.assertEqual(report["validation_diagnostics"], [], msg=str(report))
        self.assertEqual(report["diagnostics"], [], msg=str(report))

        # 2. Exact (2, 2) branch simulation preserved for v3/v4/v5/v6 compatibility
        sim_cp = subprocess.run(
            [lattice_bin, "sim", "--all-branches", "--json", str(CAMPAIGN_WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            sim_cp.returncode,
            0,
            msg=f"campaign sim failed:\n{sim_cp.stdout}\n{sim_cp.stderr}",
        )
        sim = json.loads(sim_cp.stdout)
        self.assertEqual(sim["scenarios_run"], 2, msg=str(sim))
        self.assertEqual(sim["completed_scenarios"], 2, msg=str(sim))
        self.assertEqual(sim["deadlocked_scenarios"], 0, msg=str(sim))
        self.assertEqual(sim["failed_scenarios"], 0, msg=str(sim))
        self.assertEqual(sim["branches_covered"], 2, msg=str(sim))
        self.assertEqual(sim["total_branches"], 2, msg=str(sim))
        self.assertEqual(sim["branch_coverage_pct"], 100.0, msg=str(sim))

        # 3. Exact 10-node / 11-edge topology, zero {{ }} in commands, sh -n + bash -n clean
        camp = _export_nickel(CAMPAIGN_WORKFLOW_PATH)
        self.assertEqual(len(camp["nodes"]), 10)
        self.assertEqual(len(camp["edges"]), 11)
        self.assertEqual(len(camp["configs"]), 10)
        cfgs = {c["node_id"]: c for c in camp["configs"]}
        for cfg in camp["configs"]:
            if cfg.get("kind") != "shell":
                continue
            cmd = cfg["command"]
            self.assertNotIn("{{", cmd, msg=f"campaign node {cfg['node_id']} shell injection hazard")
            self.assertNotIn("}}", cmd, msg=f"campaign node {cfg['node_id']} shell injection hazard")
            for sh_bin in ("sh", "bash"):
                chk = subprocess.run([sh_bin, "-n", "-c", cmd], capture_output=True, text=True, check=False)
                self.assertEqual(
                    chk.returncode,
                    0,
                    msg=f"campaign node {cfg['node_id']} failed `{sh_bin} -n`:\n{chk.stderr}",
                )

        # 4. Verify Node 0, Node 1, Node 4 FrontierRSI wiring & G1->G2 handoff markers
        n0 = cfgs[0]["command"]
        for needle in (
            "RSI_FRONTIER_L2L3",
            "00-lint-frontier.out",
            "00-sim-frontier.out",
            "frontier_rsi_l2_l3_3spark.ncl",
            '"mode_frontier_l2l3"',
            '"frontier_standalone"',
            '"frontier_mode"',
        ):
            self.assertIn(needle, n0, msg=f"campaign Node 0 missing {needle!r}")

        n1 = cfgs[1]["command"]
        for needle in (
            "RSI_FRONTIER_L2L3",
            "RSI_FRONTIER_STANDALONE",
            "frontier_rsi_l2_l3_3spark.ncl",
            'RSI_FRONTIER_GEN="G1"',
            "score-existing-epoch",
            "existing_epoch_score.json",
            "KEEP_WARM=1",
        ):
            self.assertIn(needle, n1, msg=f"campaign Node 1 missing {needle!r}")

        n4 = cfgs[4]["command"]
        for needle in (
            "RSI_FRONTIER_L2L3",
            "RSI_FRONTIER_STANDALONE",
            "frontier_rsi_l2_l3_3spark.ncl",
            'RSI_FRONTIER_GEN="G2"',
            "generations/G1",
            "generation_summary_G1.json",
            "RSI_FRONTIER_PARENT_GEN",
            "KEEP_WARM_B=1",
            "score-existing-epoch",
        ):
            self.assertIn(needle, n4, msg=f"campaign Node 4 missing {needle!r}")

        n2 = cfgs[2]["command"]
        for needle in (
            "RSI_FRONTIER_L2L3",
            "RSI_FRONTIER_STANDALONE",
            "SKIPPED_FRONTIER_STANDALONE",
            "frontier_l2l3/generation_decision.json",
            '"promote"',
        ):
            self.assertIn(needle, n2, msg=f"campaign Node 2 missing {needle!r}")

        n5 = cfgs[5]["command"]
        for needle in (
            "RSI_FRONTIER_L2L3",
            "RSI_FRONTIER_STANDALONE",
            "SKIPPED_FRONTIER_STANDALONE",
        ):
            self.assertIn(needle, n5, msg=f"campaign Node 5 missing {needle!r}")

    def test_onix_stack_audit_includes_frontier_and_v6_dags(self) -> None:
        lattice_bin = self._require_lattice()
        self.assertTrue(STACK_AUDIT_WORKFLOW_PATH.is_file(), msg=f"missing {STACK_AUDIT_WORKFLOW_PATH}")

        lint_cp = subprocess.run(
            [lattice_bin, "lint", "--strict", "--json", str(STACK_AUDIT_WORKFLOW_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            lint_cp.returncode,
            0,
            msg=f"onix-stack-sync-and-audit lint failed:\n{lint_cp.stdout}\n{lint_cp.stderr}",
        )
        report = json.loads(lint_cp.stdout)
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["fatal_count"], 0, msg=str(report))
        self.assertEqual(report["warning_count"], 0, msg=str(report))

        audit_dag = _export_nickel(STACK_AUDIT_WORKFLOW_PATH)
        cfgs = {c["node_id"]: c for c in audit_dag["configs"]}
        n1_cmd = cfgs[1]["command"]
        self.assertIn("frontier_rsi_l2_l3_3spark.ncl", n1_cmd)
        self.assertIn("open_ended_meta_rsi_3spark_v6.ncl", n1_cmd)
        for sh_bin in ("sh", "bash"):
            chk = subprocess.run([sh_bin, "-n", "-c", n1_cmd], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, msg=f"audit Node 1 failed `{sh_bin} -n`: {chk.stderr}")

    def test_campaign_dry_run_frontier_flag_on_and_off(self) -> None:
        lattice_bin = self._require_lattice()

        # 1. RSI_FRONTIER_L2L3=1 + DRY=1 -> strict-lints frontier DAG & records frontier flags
        with tempfile.TemporaryDirectory(prefix="campaign-frontier-dry-on-") as td:
            ws = Path(td) / "ws"
            obs = self._run_workflow_local(
                CAMPAIGN_WORKFLOW_PATH,
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_STANDALONE": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_CAMPAIGN_EPOCH_A": "frontier_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "frontier_dry_b",
                },
            )
            self.assertEqual(obs["status"], "succeeded", msg=str(obs))
            self.assertEqual(obs["failures"], 0, msg=str(obs))
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertTrue(pre["mode_frontier_l2l3"], msg=str(pre))
            self.assertTrue(pre["frontier_standalone"], msg=str(pre))
            self.assertEqual(pre["frontier_mode"], "cpu_smoke", msg=str(pre))
            self.assertTrue((ws / "logs" / "00-lint-frontier.out").is_file())
            ep_a = json.loads((ws / "epoch_a.json").read_text(encoding="utf-8"))
            ep_b = json.loads((ws / "epoch_b.json").read_text(encoding="utf-8"))
            self.assertEqual(ep_a["frontier_l2l3"], "DRY_RUN_SKIPPED", msg=str(ep_a))
            self.assertEqual(ep_b["frontier_l2l3"], "DRY_RUN_SKIPPED", msg=str(ep_b))

        # 2. RSI_FRONTIER_L2L3=0 + DRY=1 -> default-off behavior 100% preserved
        with tempfile.TemporaryDirectory(prefix="campaign-frontier-dry-off-") as td:
            ws = Path(td) / "ws"
            obs = self._run_workflow_local(
                CAMPAIGN_WORKFLOW_PATH,
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": lattice_bin,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_CAMPAIGN_DRY_RUN": "1",
                    "RSI_FRONTIER_L2L3": "0",
                    "RSI_CAMPAIGN_EPOCH_A": "meta_dry_a",
                    "RSI_CAMPAIGN_EPOCH_B": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded", msg=str(obs))
            self.assertEqual(obs["failures"], 0, msg=str(obs))
            pre = json.loads((ws / "preflight.json").read_text(encoding="utf-8"))
            self.assertFalse(pre["mode_frontier_l2l3"], msg=str(pre))
            self.assertFalse(pre["frontier_standalone"], msg=str(pre))
            self.assertEqual(pre["frontier_mode"], "spark_gpu", msg=str(pre))
            self.assertFalse((ws / "logs" / "00-lint-frontier.out").exists())
            ep_a = json.loads((ws / "epoch_a.json").read_text(encoding="utf-8"))
            self.assertNotIn("frontier_l2l3", ep_a, msg=str(ep_a))

    def test_g1_to_g2_cross_epoch_artifact_handoff_cpu_smoke(self) -> None:
        with tempfile.TemporaryDirectory(prefix="frontier-g1-g2-handoff-") as td:
            ev_root = Path(td) / "ev"
            fws_a = ev_root / "ep_a" / "frontier_l2l3"
            fws_b = ev_root / "ep_b" / "frontier_l2l3"

            # Epoch A: G1 promotes and freezes generations/G1 + generation_summary_G1.json
            sum_a = self._run_frontier_dag(
                fws_a,
                {
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "none",
                    "RSI_FRONTIER_MIN_SCORE": "1.0",
                },
            )
            self.assertEqual(sum_a["status"], "succeeded", msg=str(sum_a))
            dec_a = json.loads((fws_a / "generation_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(dec_a["decision"], "ADVANCE", msg=str(dec_a))
            self.assertTrue((fws_a / "generations" / "G1" / "manifest.json").is_file())
            self.assertTrue((fws_a / "generation_summary_G1.json").is_file())

            # Execute exact POSIX handoff snippet from campaign Node 4 (`run-epoch-b`)
            handoff_sh = (
                "set -eu; "
                f'FWS_A="{fws_a}"; FWS_B="{fws_b}"; mkdir -p "$FWS_B/lattice_data"; '
                'if [ -d "$FWS_A/generations/G1" ]; then '
                '  rm -rf "$FWS_B/generations/G1"; mkdir -p "$FWS_B/generations"; '
                '  cp -Rp "$FWS_A/generations/G1" "$FWS_B/generations/G1"; '
                "fi; "
                'if [ -f "$FWS_A/generation_summary_G1.json" ]; then '
                '  cp -p "$FWS_A/generation_summary_G1.json" "$FWS_B/generation_summary_G1.json"; '
                "fi"
            )
            cp = subprocess.run(["sh", "-c", handoff_sh], capture_output=True, text=True, check=False)
            self.assertEqual(cp.returncode, 0, msg=f"handoff snippet failed: {cp.stderr}")
            self.assertTrue((fws_b / "generations" / "G1" / "manifest.json").is_file())
            self.assertTrue((fws_b / "generation_summary_G1.json").is_file())

            # Epoch B: G2 reloads frozen G1 parent and compounds strictly above G1
            sum_b = self._run_frontier_dag(
                fws_b,
                {
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_GEN": "G2",
                    "RSI_FRONTIER_PARENT_GEN": "G1",
                    "RSI_FRONTIER_CONTROL": "positive",
                    "RSI_FRONTIER_MIN_SCORE": "50.0",
                },
            )
            self.assertEqual(sum_b["status"], "succeeded", msg=str(sum_b))
            dec_b = json.loads((fws_b / "generation_decision.json").read_text(encoding="utf-8"))
            self.assertEqual(dec_b["decision"], "ADVANCE", msg=str(dec_b))
            self.assertTrue((fws_b / "generations" / "G2" / "manifest.json").is_file())
            verdict_b = json.loads((fws_b / "frontier_l2l3_verdict.json").read_text(encoding="utf-8"))
            self.assertTrue(verdict_b["promote"], msg=str(verdict_b))
            self.assertGreater(
                float(verdict_b["compounding"]["delta_g1_g2"]),
                0.0,
                msg=str(verdict_b["compounding"]),
            )
            self.assertTrue(
                bool(verdict_b["compounding"]["stacked_positive"]),
                msg=str(verdict_b["compounding"]),
            )

    def test_campaign_live_standalone_cpu_smoke_skips_mneme_and_stops_on_promote(self) -> None:
        if not (CORE_PATH.is_file() and STAGE_PATH.is_file()) or not _stage_supports_v2_contract():
            raise unittest.SkipTest("frontier_rsi_stage.py v2 contract not available")
        lattice_bin = self._require_lattice()

        with tempfile.TemporaryDirectory(prefix="campaign-frontier-standalone-live-") as td:
            ws = Path(td) / "ws"
            ev = Path(td) / "ev"
            obs = self._run_workflow_local(
                CAMPAIGN_WORKFLOW_PATH,
                "open-ended-meta-rsi-campaign",
                {
                    "RSI_LAB_ROOT": str(REPO_ROOT),
                    "FLEET_LATTICE_BIN": lattice_bin,
                    "RSI_PYTHON": sys.executable,
                    "RSI_CAMPAIGN_WS": str(ws),
                    "RSI_EVIDENCE_ROOT": str(ev),
                    "RSI_CAMPAIGN_DRY_RUN": "0",
                    "RSI_FRONTIER_L2L3": "1",
                    "RSI_FRONTIER_STANDALONE": "1",
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_FRONTIER_CONTROL": "positive",
                    "RSI_STOP_ON_PROMOTE": "1",
                    "RSI_CAMPAIGN_EPOCH_A": "frontier_live_a",
                    "RSI_CAMPAIGN_EPOCH_B": "frontier_live_b",
                    "RSI_PARENT_HOST": "",
                    "RSI_FORK_HOST": "",
                    "RSI_PEER_HOST": "",
                },
            )
            self.assertEqual(obs["status"], "succeeded", msg=str(obs))
            self.assertEqual(obs["failures"], 0, msg=str(obs))

            mneme_a = json.loads((ws / "mneme_a.json").read_text(encoding="utf-8"))
            self.assertEqual(mneme_a["mneme_audit"], "SKIPPED_FRONTIER_STANDALONE", msg=str(mneme_a))

            dec_a = json.loads(
                (ev / "frontier_live_a" / "frontier_l2l3" / "generation_decision.json").read_text(encoding="utf-8")
            )
            self.assertEqual(dec_a["decision"], "ADVANCE", msg=str(dec_a))
            self.assertTrue(dec_a["promote"], msg=str(dec_a))

            # RSI_STOP_ON_PROMOTE=1 routed cleanly to single-epoch stop branch via generation_decision.json!
            self.assertTrue((ws / "epoch_b_skipped.json").is_file())
            self.assertFalse((ws / "epoch_b.json").exists())


if __name__ == "__main__":
    unittest.main()
