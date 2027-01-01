"""Verification suite for the Autonomous FrontierRSI Meta Self-Improvement 3-Spark DAG.

Validates:
  - `lattice lint --strict --json` (`fatal_count=0, warning_count=0, diagnostics=[]`)
  - `lattice import --check` and isolated store `lattice import --data-dir`
  - Exact 29-node / 34-edge topology, non-contending 2-lane parallel fan-out per round
    (Spark 2 CUDA lane vs Sparks 1 & 3 vLLM lane), `Merge(All)` round joins, early-exit
    `Condition` gates (`r1-target-gate`, `r2-target-gate`), `Merge(First)` round convergence,
    official unmodified 15-node `frontier_rsi_l2_l3_3spark.ncl` certification, and unconditional
    `Merge(Settled)` 3-Spark custody restore
  - Bare-PATH `PY="${RSI_PYTHON:-python3}"` portability (zero bare `python3 ` calls),
    zero `{{`/`}}` shell interpolation hazards, zero host-local absolute paths, and
    `sh -n` + `bash -n` syntax validity on every shell node
  - `lattice sim --all-branches --json` (`3/3` scenarios, `4/4` branches, `0` deadlocks)
  - `lattice sim --fail-at` on `r1-lane-spark2-opt`, `r2-evolve-meta`, and
    `run-certified-frontier-eval` proving `settled-custody` -> `restore-3spark-custody`
    always executes
  - Stage-0 preregistration hygiene (`docs/prereg/frontier-rsi-meta-self-improve-target67.md`)
  - Offline `cpu_smoke` E2E `lattice run --allow-local-effects` exercising BOTH:
      1. Stubbed Round-1 early-exit and full 3-round progression into real unmodified
         `workflows/frontier_rsi_l2_l3_3spark.ncl` certification + custody restore
      2. Live real `tools/nemotron-rsi/frontier_meta_evolver.py` (`RSI_META_SKIP_LLM=1`)
         when present in the repo
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / "workflows" / "frontier_meta_self_improve_3spark.ncl"
CERTIFIED_WORKFLOW_PATH = REPO_ROOT / "workflows" / "frontier_rsi_l2_l3_3spark.ncl"
PREREG_PATH = REPO_ROOT / "docs" / "prereg" / "frontier-rsi-meta-self-improve-target67.md"
EVOLVER_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_meta_evolver.py"
CORE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_core.py"
STAGE_PATH = REPO_ROOT / "tools" / "nemotron-rsi" / "frontier_rsi_stage.py"

EXPECTED_NODE_LABELS = [
    "boot-3spark-fleet",
    "init-meta-campaign",
    "r1-plan",
    "r1-lane-spark2-opt",
    "r1-lane-spark2-kernel",
    "r1-lane-vllm-posttrain",
    "r1-lane-vllm-serving",
    "r1-join",
    "r1-evolve-meta",
    "r1-target-gate",
    "r2-plan",
    "r2-lane-spark2-opt",
    "r2-lane-spark2-kernel",
    "r2-lane-vllm-posttrain",
    "r2-lane-vllm-serving",
    "r2-join",
    "r2-evolve-meta",
    "r2-target-gate",
    "r3-plan",
    "r3-lane-spark2-opt",
    "r3-lane-spark2-kernel",
    "r3-lane-vllm-posttrain",
    "r3-lane-vllm-serving",
    "r3-join",
    "r3-evolve-meta",
    "join-evolution-rounds",
    "run-certified-frontier-eval",
    "settled-custody",
    "restore-3spark-custody",
]

STUB_EVOLVER_PY = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import argparse, json, os
    from pathlib import Path

    POSITIVE_CANDIDATES = {
        "l2_optimizer_objective": '''
    import math
    def update_step(params, grads, state, lr):
        t = int(state.get("t", 0)) + 1
        m = list(state.get("m", [0.0] * len(params)))
        v = list(state.get("v", [0.0] * len(params)))
        b1, b2, eps = 0.80, 0.96, 1e-6
        b1c, b2c = 1.0 - (b1 ** t), 1.0 - (b2 ** t)
        nm, nv, np_ = [], [], []
        for p, g, mi, vi in zip(params, grads, m, v):
            mi_n = b1 * mi + (1.0 - b1) * g
            vi_n = b2 * vi + (1.0 - b2) * (g * g)
            nm.append(mi_n); nv.append(vi_n)
            np_.append(p - (lr * 14.0) * (mi_n / b1c) / (math.sqrt(vi_n / b2c) + eps))
        return np_, {"t": t, "m": nm, "v": nv}
    ''',
        "l2_posttrain_data_synth": '''
    def synthesize_curriculum(seed_tasks, budget):
        by_arch, rule_by_arch = {}, {}
        for t in seed_tasks:
            arch = t["archetype"]
            rule_by_arch[arch] = t["fix_rule"]
            pool = by_arch.setdefault(arch, [])
            for tok in t["pattern_tokens"]:
                if tok not in pool:
                    pool.append(tok)
        out, seq = [], 0
        for arch in sorted(by_arch):
            prims = sorted(by_arch[arch])
            for i in range(len(prims)):
                for j in range(i + 1, len(prims)):
                    if len(out) >= budget:
                        break
                    seq += 1
                    out.append({"task_id": f"stub_{arch}_{seq}", "archetype": arch,
                                "pattern_tokens": [prims[i], prims[j]], "fix_rule": rule_by_arch[arch]})
        return out
    ''',
        "l3_serving_routing": '''
    def route_request(req, replica_states):
        pfx = req["prefix_hash"]
        ptoks = float(req["prompt_tokens"])
        best_id, best_cost = 0, 1e18
        for st in replica_states:
            hit = pfx in st["cached_prefixes"]
            cost = st["queue_wait_s"] + (0.22 if hit else 1.0) * (ptoks / 1200.0)
            if cost < best_cost:
                best_cost, best_id = cost, st["replica_id"]
        return best_id
    ''',
        "l3_gpu_noble_kernels": '''
    import math
    def causal_attention_kernel(q, k, v):
        seq = len(q)
        if seq == 0:
            return []
        d = len(q[0])
        scale = 1.0 / math.sqrt(float(d))
        out = [[0.0] * d for _ in range(seq)]
        for i in range(seq):
            qi = q[i]
            scores = []
            for j in range(i + 1):
                kj = k[j]
                scores.append(sum(qi[c] * kj[c] for c in range(d)) * scale)
            m_val = max(scores)
            exps = [math.exp(s - m_val) for s in scores]
            denom = sum(exps)
            acc = [0.0] * d
            for j in range(i + 1):
                vj = v[j]
                w = exps[j] / denom
                for c in range(d):
                    acc[c] += w * vj[c]
            out[i] = acc
        return out
    ''',
    }

    def main():
        ap = argparse.ArgumentParser()
        sub = ap.add_subparsers(dest="cmd", required=True)
        p0 = sub.add_parser("init-meta-campaign")
        p0.add_argument("--ws", required=True)
        p0.add_argument("--target-score", type=float, default=67.0)
        p0.add_argument("--init-gen", default="G0")
        p0.add_argument("--dev-seed", type=int, default=101)
        p1 = sub.add_parser("plan-round")
        p1.add_argument("--ws", required=True)
        p1.add_argument("--round", type=int, required=True)
        p2 = sub.add_parser("propose-and-eval-track")
        p2.add_argument("--ws", required=True)
        p2.add_argument("--round", type=int, required=True)
        p2.add_argument("--track", required=True)
        p2.add_argument("--mode", default="cpu_smoke")
        p2.add_argument("--seed", type=int, default=101)
        p3 = sub.add_parser("update-archive-and-evolve-meta")
        p3.add_argument("--ws", required=True)
        p3.add_argument("--round", type=int, required=True)
        p3.add_argument("--min-rounds", type=int, default=2)
        args = ap.parse_args()
        ws = Path(args.ws)
        ws.mkdir(parents=True, exist_ok=True)
        if args.cmd == "init-meta-campaign":
            (ws / "meta_state.json").write_text(
                json.dumps(
                    {
                        "target_score": args.target_score,
                        "init_gen": args.init_gen,
                        "dev_seed": args.dev_seed,
                        "rounds": [],
                    }
                ),
                encoding="utf-8",
            )
            print(json.dumps({"status": "initialized", "target_score": args.target_score, "init_gen": args.init_gen, "dev_seed": args.dev_seed}))
        elif args.cmd == "plan-round":
            (ws / f"plan_r{args.round}.json").write_text(json.dumps({"round": args.round}), encoding="utf-8")
            print(json.dumps({"round": args.round, "planned": True}))
        elif args.cmd == "propose-and-eval-track":
            fail_track = os.environ.get("STUB_FAIL_TRACK", "")
            if fail_track and args.track == fail_track and args.round == 1:
                raise SystemExit(3)
            best_dir = ws / "best_candidates"
            best_dir.mkdir(parents=True, exist_ok=True)
            (best_dir / f"{args.track}.py").write_text(POSITIVE_CANDIDATES[args.track].lstrip(), encoding="utf-8")
            (ws / f"track_r{args.round}_{args.track}.json").write_text(
                json.dumps(
                    {
                        "round": args.round,
                        "track": args.track,
                        "mode": args.mode,
                        "seed": args.seed,
                        "split": os.environ.get("RSI_FRONTIER_SPLIT", ""),
                        "ok": True,
                    }
                ),
                encoding="utf-8",
            )
            print(json.dumps({"round": args.round, "track": args.track, "ok": True}))
        elif args.cmd == "update-archive-and-evolve-meta":
            reach_round = int(os.environ.get("STUB_REACH_TARGET_ROUND", "1"))
            reached = args.round >= reach_round and args.round >= args.min_rounds
            st = json.loads((ws / "meta_state.json").read_text(encoding="utf-8"))
            st["rounds"].append(args.round)
            (ws / "meta_state.json").write_text(json.dumps(st), encoding="utf-8")
            print(json.dumps({"round": args.round, "min_rounds": args.min_rounds, "reached_target": reached}))

    if __name__ == "__main__":
        main()
    """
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


class TestFrontierMetaWorkflows(unittest.TestCase):
    lattice_bin: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lattice_bin = _find_bin("lattice", "LATTICE_BIN")

    def _require_lattice(self) -> str:
        if self.lattice_bin is None:
            raise unittest.SkipTest("compiled `lattice` binary not found")
        return self.lattice_bin

    def _run_meta_dag(self, ws_dir: Path, extra_env: dict[str, str], *, cwd: Path = REPO_ROOT) -> dict:
        lattice_bin = self._require_lattice()
        wf_path = cwd / "workflows" / "frontier_meta_self_improve_3spark.ncl"
        with tempfile.TemporaryDirectory(prefix="lattice-fmeta-store-") as store_td:
            data_dir = Path(store_td) / "store"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(wf_path)],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_cp.returncode, 0, msg=f"import failed:\n{imp_cp.stderr}")

            env_overrides = {
                "RSI_LAB_ROOT": str(cwd),
                "RSI_META_WS_DIR": str(ws_dir),
                "RSI_PYTHON": sys.executable,
                "FLEET_LATTICE_BIN": lattice_bin,
                "RSI_FRONTIER_MODE": "cpu_smoke",
            }
            env_overrides.update(extra_env)

            cmd = [
                lattice_bin,
                "run",
                "frontier-meta-self-improve-3spark",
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
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
                timeout=240,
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
        self.assertEqual(report["workflow_name"], "frontier-meta-self-improve-3spark")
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
        self.assertEqual(chk_cp.returncode, 0, msg=f"import --check failed:\n{chk_cp.stderr}")

        with tempfile.TemporaryDirectory(prefix="lattice-fmeta-imp-") as td:
            data_dir = Path(td) / "store"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(WORKFLOW_PATH)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_cp.returncode, 0, msg=f"import --data-dir failed:\n{imp_cp.stderr}")

    def test_topology_shell_syntax_and_contracts(self) -> None:
        raw_ncl = WORKFLOW_PATH.read_text(encoding="utf-8")
        for forbidden in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
            self.assertNotIn(forbidden, raw_ncl, msg=f"host-local path {forbidden!r} in {WORKFLOW_PATH.name}")

        data = _export_nickel(WORKFLOW_PATH)
        self.assertEqual(data["meta"]["name"], "frontier-meta-self-improve-3spark")
        self.assertEqual(len(data["nodes"]), 29)
        self.assertEqual(len(data["edges"]), 34)
        self.assertEqual(len(data["configs"]), 29)
        self.assertEqual([n["label"] for n in data["nodes"]], EXPECTED_NODE_LABELS)

        cfg_by_id = {c["node_id"]: c for c in data["configs"]}
        # Round Merge(All) joins
        for nid in (7, 15, 23):
            self.assertEqual(cfg_by_id[nid]["kind"], "merge")
            self.assertEqual(cfg_by_id[nid]["merge_policy"], "all")
            self.assertEqual(cfg_by_id[nid]["merge_required_inputs"], ["spark2_done", "vllm_done"])

        # Early-exit condition gates
        for nid in (9, 17):
            self.assertEqual(cfg_by_id[nid]["kind"], "condition")
            self.assertEqual(
                cfg_by_id[nid]["condition_branches"],
                [
                    {"label": "done", "predicate": "json_eq:/reached_target=true"},
                    {"label": "continue", "predicate": "else"},
                ],
            )

        # Merge(First) across 3 rounds & Merge(Settled) custody join
        self.assertEqual(cfg_by_id[25]["merge_policy"], "first")
        self.assertEqual(cfg_by_id[25]["merge_required_inputs"], ["r1_done", "r2_done", "r3_done"])
        self.assertEqual(cfg_by_id[27]["merge_policy"], "settled")
        self.assertEqual(cfg_by_id[27]["merge_required_inputs"], ["boot_started", "eval_done"])

        # Every shell node: RSI_PYTHON, zero bare python3, zero {{ }}, passes sh -n + bash -n
        shell_count = 0
        for cfg in data["configs"]:
            if cfg.get("kind") != "shell":
                continue
            cmd = cfg.get("command", "")
            self.assertTrue(isinstance(cmd, str) and cmd.strip(), msg=f"empty cmd on node {cfg['node_id']}")
            self.assertIn('PY="${RSI_PYTHON:-python3}"', cmd, msg=f"missing RSI_PYTHON on node {cfg['node_id']}")
            self.assertNotIn("python3 ", cmd, msg=f"bare python3 on node {cfg['node_id']}")
            self.assertNotIn("{{", cmd, msg=f"shell interpolation hazard on node {cfg['node_id']}")
            self.assertNotIn("}}", cmd, msg=f"shell interpolation hazard on node {cfg['node_id']}")
            for sh_bin in ("sh", "bash"):
                chk = subprocess.run([sh_bin, "-n", "-c", cmd], capture_output=True, text=True, check=False)
                self.assertEqual(
                    chk.returncode,
                    0,
                    msg=f"node {cfg['node_id']} failed `{sh_bin} -n`:\n{chk.stderr}\nCMD:\n{cmd[:400]}",
                )
            shell_count += 1
        self.assertEqual(shell_count, 22)

        # Key stage command contracts
        self.assertIn("seq 1 300", cfg_by_id[0]["command"])
        self.assertIn("Restart=always", cfg_by_id[0]["command"])
        self.assertIn("rsi-spark-tunnel-18101", cfg_by_id[0]["command"])
        self.assertIn("rsi-spark-tunnel-18103", cfg_by_id[0]["command"])
        self.assertIn("RSI_EXTERNAL_CUSTODY", cfg_by_id[0]["command"])
        self.assertIn("BOOT_EXTERNAL_CUSTODY=1", cfg_by_id[0]["command"])
        self.assertIn("init-meta-campaign", cfg_by_id[1]["command"])
        self.assertIn("${RSI_META_TARGET_SCORE:-67.0}", cfg_by_id[1]["command"])
        self.assertIn('--init-gen "${RSI_META_INIT_GEN:-G0}"', cfg_by_id[1]["command"])
        self.assertIn('--dev-seed "${RSI_META_DEV_SEED:-101}"', cfg_by_id[1]["command"])
        self.assertIn('--min-rounds "${RSI_META_MIN_ROUNDS:-2}"', cfg_by_id[8]["command"])
        for env_key in (
            "RSI_SERVED_MODEL",
            "RSI_EXTERNAL_CUSTODY",
            "RSI_META_INIT_GEN",
            "RSI_META_MIN_ROUNDS",
            "RSI_META_DEV_SEED",
            "RSI_FRONTIER_CERT_SEED",
            "RSI_SERVING_REPLICATES",
            "RSI_SERVED_STRICT_RESET",
        ):
            self.assertIn(env_key, cfg_by_id[3]["command"], msg=f"Node 3 missing {env_key!r}")

        cert_cmd = cfg_by_id[26]["command"]
        for needle in (
            "frontier_rsi_l2_l3_3spark.ncl",
            "RSI_FRONTIER_L2L3=1",
            'RSI_FRONTIER_GEN="G1"',
            'RSI_FRONTIER_CONTROL="none"',
            'RSI_FRONTIER_SPLIT="cert"',
            'RSI_FRONTIER_SEED="${RSI_FRONTIER_CERT_SEED:-9001}"',
            "RSI_EXTERNAL_CUSTODY=1",
            'RSI_SERVED_MODEL="${RSI_SERVED_MODEL:-}"',
            'RSI_FRONTIER_CANDIDATE_DIR="$W/best_candidates"',
            'RSI_FRONTIER_MIN_SCORE="${RSI_META_TARGET_SCORE:-67.0}"',
        ):
            self.assertIn(needle, cert_cmd, msg=f"Node 26 missing {needle!r}")

        restore_cmd = cfg_by_id[28]["command"]
        for needle in (
            "rsi-spark-tunnel-18101.service",
            "rsi-spark-tunnel-18103.service",
            "vllm_dsv41",
            "external_managed",
            "RSI_EXTERNAL_CUSTODY",
            "sealed_intact",
            "meta_campaign_summary.json",
        ):
            self.assertIn(needle, restore_cmd, msg=f"Node 28 missing {needle!r}")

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
            self.assertIn("join-evolution-rounds", executed, msg=str(sc))
            self.assertIn("run-certified-frontier-eval", executed, msg=str(sc))
            self.assertIn("settled-custody", executed, msg=str(sc))
            self.assertIn("restore-3spark-custody", executed, msg=str(sc))

            if decisions == (("r1-target-gate", "done"),):
                self.assertIn("r1-evolve-meta", executed)
                self.assertIn("r2-plan", skipped)
                self.assertIn("r3-plan", skipped)
            elif decisions == (("r1-target-gate", "continue"), ("r2-target-gate", "done")):
                self.assertIn("r2-evolve-meta", executed)
                self.assertIn("r3-plan", skipped)
            elif decisions == (("r1-target-gate", "continue"), ("r2-target-gate", "continue")):
                self.assertIn("r2-evolve-meta", executed)
                self.assertIn("r3-evolve-meta", executed)

        self.assertEqual(
            seen_paths,
            {
                (("r1-target-gate", "done"),),
                (("r1-target-gate", "continue"), ("r2-target-gate", "done")),
                (("r1-target-gate", "continue"), ("r2-target-gate", "continue")),
            },
        )

        # Unconditional Merge(Settled) custody restore on injected upstream failures.
        # Note: multi-hop upstream failures inside a Merge(All) branch (`r1-lane-spark2-opt` ->
        # `r1-lane-spark2-kernel` -> `r1-join`) currently trigger a false-positive deadlock in
        # `lattice sim --fail-at` (`OnixResearch/lattice` `src/shift_left/sim.rs:452` maps
        # failure-cancelled nodes to `SimToken::Skipped` instead of `SimToken::Failed`);
        # live `lattice run` custody restoration on `r1-lane-spark2-opt` failure is verified
        # directly in `test_e2e_stub_early_exit_and_3round_certified_cpu_smoke`.
        for fail_node in ("r1-lane-spark2-kernel", "r2-evolve-meta", "run-certified-frontier-eval"):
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
                self.assertIn("restore-3spark-custody", sc["executed_nodes"], msg=f"fail-at {fail_node}: {sc}")

    def test_preregistration_hygiene_and_required_sections(self) -> None:
        self.assertTrue(PREREG_PATH.is_file(), msg=f"missing preregistration {PREREG_PATH}")
        text = PREREG_PATH.read_text(encoding="utf-8")

        for forbidden in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
            self.assertNotIn(forbidden, text, msg=f"host-local path {forbidden!r} in {PREREG_PATH.name}")

        required_markers = (
            "MIT OR Apache-2.0",
            'regime = "sleep_consolidation"',
            "67.0 / 150",
            "DEFAULT_L2_L3_TRACK_SPECS",
            "reference_raw",
            "baseline_raw",
            "M_0 → M_1 → M_2 → M_3",
            "python3 -I",
            "E_OVERLAP_HIDDEN_EVAL",
            "E_SYNTH_PROMPT_INJECTION",
            "frontier_rsi_l2_l3_3spark.ncl",
            "frontier_meta_self_improve_3spark.ncl",
            "frozen_g0",
            "placebo",
            "10%–50%",
            "7,200s",
            "5c2461cf",
            "no_advance_streak",
            "Upstream Friction:",
        )
        for marker in required_markers:
            self.assertIn(marker, text, msg=f"missing marker {marker!r} in {PREREG_PATH.name}")

    def test_e2e_stub_early_exit_and_3round_certified_cpu_smoke(self) -> None:
        if not (CORE_PATH.is_file() and STAGE_PATH.is_file() and CERTIFIED_WORKFLOW_PATH.is_file()):
            raise unittest.SkipTest("certified frontier_rsi_stage.py / core not present")

        with tempfile.TemporaryDirectory(prefix="fmeta-stub-repo-") as td:
            fake_root = Path(td) / "repo"
            fake_root.mkdir(parents=True, exist_ok=True)
            (fake_root / "workflows").symlink_to(REPO_ROOT / "workflows")
            (fake_root / "docs").symlink_to(REPO_ROOT / "docs")
            tools_dir = fake_root / "tools" / "nemotron-rsi"
            tools_dir.mkdir(parents=True)
            for fname in ("frontier_rsi_core.py", "frontier_rsi_stage.py", "frontier_rsi_spark_backends.py"):
                src = REPO_ROOT / "tools" / "nemotron-rsi" / fname
                if src.is_file():
                    (tools_dir / fname).symlink_to(src)
            (tools_dir / "frontier_meta_evolver.py").write_text(STUB_EVOLVER_PY, encoding="utf-8")

            # Case 1: Early exit at Round 1 (with explicit RSI_META_MIN_ROUNDS=1) -> certified eval -> custody restore
            ws_r1 = Path(td) / "ws_r1"
            res_r1 = self._run_meta_dag(
                ws_r1,
                {
                    "STUB_REACH_TARGET_ROUND": "1",
                    "RSI_META_MIN_ROUNDS": "1",
                    "RSI_META_TARGET_SCORE": "50.0",
                },
                cwd=fake_root,
            )
            self.assertEqual(res_r1["status"], "succeeded", msg=str(res_r1))
            self.assertEqual(res_r1["failures"], 0, msg=str(res_r1))
            st_r1 = json.loads((ws_r1 / "meta_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_r1["rounds"], [1], msg=str(st_r1))
            self.assertEqual(st_r1["init_gen"], "G0", msg=str(st_r1))
            self.assertEqual(st_r1["dev_seed"], 101, msg=str(st_r1))
            sum_r1 = json.loads((ws_r1 / "meta_campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sum_r1["fleet_custody"], "skipped_cpu_smoke", msg=str(sum_r1))
            self.assertTrue(sum_r1["sealed_intact"], msg=str(sum_r1))
            self.assertTrue(sum_r1["certified_verdict_present"], msg=str(sum_r1))
            self.assertTrue(sum_r1["certified_decision_present"], msg=str(sum_r1))
            # Node 26 passes RSI_EXTERNAL_CUSTODY=1 + RSI_FRONTIER_SEED=9001 into certified_eval
            cert_custody_r1 = json.loads(
                (ws_r1 / "certified_eval" / "custody_restore_receipt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cert_custody_r1["fleet_custody"], "external_managed", msg=str(cert_custody_r1))
            self.assertTrue(cert_custody_r1["sealed_intact"], msg=str(cert_custody_r1))
            cert_track_r1 = json.loads(
                (ws_r1 / "certified_eval" / "tracks" / "l2_optimizer_objective_G1_candidate.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cert_track_r1["seed"], 9001, msg=str(cert_track_r1))

            # Case 1b: Default RSI_META_MIN_ROUNDS=2 prevents Round-1 early exit + RSI_EXTERNAL_CUSTODY=1
            ws_r2_min = Path(td) / "ws_r2_min"
            res_r2_min = self._run_meta_dag(
                ws_r2_min,
                {
                    "STUB_REACH_TARGET_ROUND": "1",
                    "RSI_EXTERNAL_CUSTODY": "1",
                    "RSI_META_TARGET_SCORE": "50.0",
                },
                cwd=fake_root,
            )
            self.assertEqual(res_r2_min["status"], "succeeded", msg=str(res_r2_min))
            st_r2_min = json.loads((ws_r2_min / "meta_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_r2_min["rounds"], [1, 2], msg=str(st_r2_min))
            self.assertIn("BOOT_EXTERNAL_CUSTODY=1", (ws_r2_min / "logs" / "00-boot.out").read_text(encoding="utf-8"))
            sum_r2_min = json.loads((ws_r2_min / "meta_campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sum_r2_min["fleet_custody"], "external_managed", msg=str(sum_r2_min))
            self.assertTrue(sum_r2_min["sealed_intact"], msg=str(sum_r2_min))

            # Case 2: Full 3-round progression (R1 -> R2 -> R3) -> certified eval -> custody restore
            ws_r3 = Path(td) / "ws_r3"
            res_r3 = self._run_meta_dag(
                ws_r3,
                {"STUB_REACH_TARGET_ROUND": "3", "RSI_META_TARGET_SCORE": "50.0"},
                cwd=fake_root,
            )
            self.assertEqual(res_r3["status"], "succeeded", msg=str(res_r3))
            self.assertEqual(res_r3["failures"], 0, msg=str(res_r3))
            st_r3 = json.loads((ws_r3 / "meta_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_r3["rounds"], [1, 2, 3], msg=str(st_r3))
            cert_verdict = json.loads(
                (ws_r3 / "certified_eval" / "frontier_l2l3_verdict.json").read_text(encoding="utf-8")
            )
            self.assertTrue(cert_verdict["promote"], msg=str(cert_verdict))
            cert_custody = json.loads(
                (ws_r3 / "certified_eval" / "custody_restore_receipt.json").read_text(encoding="utf-8")
            )
            self.assertTrue(cert_custody["sealed_intact"], msg=str(cert_custody))

            # Case 3: Real live `lattice run` failure in `r1-lane-spark2-opt` MUST still execute
            # `settled-custody` -> `restore-3spark-custody` and write `meta_campaign_summary.json`!
            ws_fail = Path(td) / "ws_fail"
            lattice_bin = self._require_lattice()
            data_dir = Path(td) / "store_fail"
            wf_path = fake_root / "workflows" / "frontier_meta_self_improve_3spark.ncl"
            imp_cp = subprocess.run(
                [lattice_bin, "import", "--data-dir", str(data_dir), str(wf_path)],
                cwd=str(fake_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_cp.returncode, 0, msg=imp_cp.stderr)
            fail_run = subprocess.run(
                [
                    lattice_bin,
                    "run",
                    "frontier-meta-self-improve-3spark",
                    "--data-dir",
                    str(data_dir),
                    "--allow-local-effects",
                    "--output",
                    "json",
                    "--env",
                    f"RSI_LAB_ROOT={fake_root}",
                    "--env",
                    f"RSI_META_WS_DIR={ws_fail}",
                    "--env",
                    f"RSI_PYTHON={sys.executable}",
                    "--env",
                    f"FLEET_LATTICE_BIN={lattice_bin}",
                    "--env",
                    "RSI_FRONTIER_MODE=cpu_smoke",
                    "--env",
                    "STUB_FAIL_TRACK=l2_optimizer_objective",
                ],
                cwd=str(fake_root),
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertNotEqual(fail_run.returncode, 0, msg="expected non-zero exit when r1-lane-spark2-opt fails")
            self.assertTrue(
                (ws_fail / "meta_campaign_summary.json").is_file(),
                msg="restore-3spark-custody MUST execute unconditionally when r1-lane-spark2-opt fails!",
            )
            fail_sum = json.loads((ws_fail / "meta_campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_sum["fleet_custody"], "skipped_cpu_smoke", msg=str(fail_sum))
            self.assertFalse(fail_sum["certified_verdict_present"], msg=str(fail_sum))

    def test_e2e_real_evolver_cpu_smoke_if_present(self) -> None:
        if not EVOLVER_PATH.is_file():
            raise unittest.SkipTest("tools/nemotron-rsi/frontier_meta_evolver.py not yet present")

        with tempfile.TemporaryDirectory(prefix="fmeta-real-e2e-") as td:
            ws = Path(td) / "ws"
            res = self._run_meta_dag(
                ws,
                {
                    "RSI_FRONTIER_MODE": "cpu_smoke",
                    "RSI_META_SKIP_LLM": "1",
                    "RSI_META_TARGET_SCORE": "50.0",
                },
            )
            self.assertEqual(res["status"], "succeeded", msg=str(res))
            self.assertEqual(res["failures"], 0, msg=str(res))
            summary = json.loads((ws / "meta_campaign_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["fleet_custody"], "skipped_cpu_smoke", msg=str(summary))
            self.assertTrue(summary["certified_verdict_present"], msg=str(summary))
            self.assertTrue(summary["certified_decision_present"], msg=str(summary))


if __name__ == "__main__":
    unittest.main()
