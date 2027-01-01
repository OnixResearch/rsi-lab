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
    4 sealed governance files, fail-closed mode error codes, all 4 L2/L3 tracks, 0-150 scoring,
    all 6 red-team `E_*` error codes, `Upstream Friction:` audit line)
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
PREREG_PATH = REPO_ROOT / "docs" / "prereg" / "frontier-rsi-l2-l3-closed-loop-v1.md"
CORE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_core.py"
STAGE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_stage.py"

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

    def _run_frontier_dag(self, ws_dir: Path, extra_env: dict[str, str]) -> dict:
        if not (CORE_PATH.is_file() and STAGE_PATH.is_file()):
            raise unittest.SkipTest("frontier_rsi_core.py and frontier_rsi_stage.py not yet present")
        if not _stage_supports_v2_contract():
            raise unittest.SkipTest(
                "frontier_rsi_stage.py pending record-generation-decision / RSI_FRONTIER_L2L3 update"
            )
        lattice_bin = self._require_lattice()

        with tempfile.TemporaryDirectory(prefix="lattice-frontier-store-") as store_td:
            data_dir = Path(store_td) / "store"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(WORKFLOW_PATH)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_cp.returncode, 0, msg=f"import failed:\n{imp_cp.stderr}")

            env_overrides = {
                "RSI_LAB_ROOT": str(REPO_ROOT),
                "RSI_FRONTIER_WS_DIR": str(ws_dir),
                "RSI_PYTHON": sys.executable,
            }
            env_overrides.update(extra_env)

            cmd = [
                lattice_bin,
                "run",
                "frontier-rsi-l2-l3-3spark",
                "--data-dir",
                str(data_dir),
                "--allow-local-effects",
                "--output",
                "json",
            ]
            for key, value in sorted(env_overrides.items()):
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
                    f"lattice run failed (rc={run_cp.returncode}):\n"
                    f"STDOUT:\n{run_cp.stdout}\nSTDERR:\n{run_cp.stderr}"
                ),
            )
            return json.loads(run_cp.stdout)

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
            for arm in ("--arm candidate", "--arm frozen_g0", "--arm placebo"):
                self.assertIn(arm, cmd, msg=f"node {nid} ({track_name}) missing {arm}")

        # Verify Node 9 passes --min-overall-score and Nodes 11/12 call atomic record-generation-decision.
        self.assertIn('--min-overall-score "${RSI_FRONTIER_MIN_SCORE:-50.0}"', cfg_by_id[9]["command"])
        self.assertIn("record-generation-decision", cfg_by_id[11]["command"])
        self.assertIn("--decision ADVANCE", cfg_by_id[11]["command"])
        self.assertIn("record-generation-decision", cfg_by_id[12]["command"])
        self.assertIn("--decision HOLD", cfg_by_id[12]["command"])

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
            "frontier_rsi_l2_l3_3spark.ncl",
            "frontier-rsi-l2-l3-closed-loop-v1.md",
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


if __name__ == "__main__":
    unittest.main()
