"""Unit and integration tests for Phase-3c untouched-base synthesis RSI (`AGENTS.md §7.2`)."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
for p in (str(TOOLS_DIR), str(TOOLS_DIR / "lab_bridges"), str(TOOLS_DIR / "weight_editor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import held_out_retention as hor  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import lora_trainer as lt  # noqa: E402
import phase3c_stage as p3cs  # noqa: E402
import phase3c_synthesis_tasks as p3c  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402


class TestPhase3cBaseRsi(unittest.TestCase):
    def test_240_tasks_unique_valid_and_rule_kill_zero(self) -> None:
        splits = {
            "g1": p3c.build_p3c_dev_rsi_g1(64),
            "g2": p3c.build_p3c_dev_rsi_g2(64),
            "grd": p3c.build_p3c_dev_guard(48),
            "evc": p3c.build_p3c_eval_confirm(64),
        }
        all_tasks = [t for lst in splits.values() for t in lst]
        self.assertEqual(len(all_tasks), 240)
        specs = set()
        alphas = set()
        for t in all_tasks:
            v = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(v.ok, f"{t.task_id}: {v.err_code} {v.detail}")
            specs.add((t.family, t.tier, t.spec_text))
            alphas.add(p3cs._alpha_ssa_sha(t.case.fixed_ssa))
        self.assertEqual(len(specs), 240)
        self.assertEqual(len(alphas), 240)
        for name, lst in splits.items():
            rk = p3c.run_rule_kill_control(lst)
            self.assertTrue(rk["rule_kill_ok"], name)
            self.assertEqual(rk["passed"], 0, name)

    def test_single_cap_invariant_and_stage_ast(self) -> None:
        self.assertEqual(p3c.P3C_UNIFIED_MAX_TOKENS, 768)
        self.assertFalse(p3c.P3C_UNIFIED_ENABLE_THINKING)
        # Verify stage module only calls `_complete_unified` (no divergent direct client.complete calls)
        src = (TOOLS_DIR / "phase3c_stage.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        direct_complete_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "complete"
        ]
        # Only 1 direct `client.complete(...)` allowed: inside `_complete_unified` itself!
        self.assertEqual(len(direct_complete_calls), 1, f"Direct client.complete calls at lines {direct_complete_calls}")
        # Verify all referenced lfr / elb / hor attributes AND keyword arguments match signatures!
        mod_map = {"lfr": lfr, "elb": elb, "hor": hor}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"{node.value.id} missing {node.attr}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in mod_map
            ):
                fn = getattr(mod_map[node.func.value.id], node.func.attr)
                sig = inspect.signature(fn)
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if not has_varkw:
                    for kw in node.keywords:
                        if kw.arg is not None:
                            self.assertIn(
                                kw.arg,
                                sig.parameters,
                                f"{node.func.value.id}.{node.func.attr} unexpected kwarg {kw.arg!r} at L{node.lineno}",
                            )

    def test_held_out_retention_24_disjoint_and_checkers(self) -> None:
        tasks = hor.build_held_out_retention_24()
        self.assertEqual(len(tasks), 24)
        self.assertEqual(len({t.task_id for t in tasks}), 24)
        self.assertTrue(tasks[0].checker("930"))
        self.assertFalse(tasks[0].checker("931"))
        self.assertTrue(tasks[16].checker('{"status": "ready", "count": 7}'))
        self.assertTrue(tasks[22].checker("tfilenarc"))

    def test_lora_trainer_exact_steps_and_truncation_config(self) -> None:
        cfg = lt.TrainConfig(exact_steps=42, forbid_train_truncation=True)
        self.assertEqual(cfg.exact_steps, 42)
        self.assertTrue(cfg.forbid_train_truncation)
        sig = inspect.signature(lfr.compile_fork_on_spark_a0a0)
        self.assertIn("exact_steps", sig.parameters)
        self.assertIn("forbid_train_truncation", sig.parameters)
        self.assertIn("max_seq_len", sig.parameters)

    def test_envlab_4arm_single_use_lockbox_and_replay_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "lb"
            minted = elb.mint_lockbox(root, lockbox_id="envlab-noble-ssa0-test-4arm")
            tasks = minted.public_tasks["tasks"]
            self.assertEqual(len(tasks), 48)
            stub = []
            for t in tasks:
                fn_name = str(t["fn_name"])
                pnames = [f"{p if str(p).startswith('%') else '%' + str(p)}: i64" for p in t["param_names"]]
                sig = f"fn {fn_name}({', '.join(pnames)}) -> i64"
                first_p = t["param_names"][0]
                first_p = first_p if str(first_p).startswith("%") else f"%{first_p}"
                stub.append({"task_id": t["task_id"], "ssa_source": f"{sig} {{\n  ret {first_p}\n}}", "claimed_pass": False})
            sha_a = "a" * 64
            sha_b = "b" * 64
            sha_c = "c" * 64
            payload = elb.build_submission_payload(
                lockbox_id=minted.lockbox_id,
                attempt_id="test-4arm",
                model_label="test",
                candidate_arm_id="g2",
                candidate_sha256=sha_b,
                root_arm_id="g0_raw",
                root_sha256=sha_a,
                arms={"g0_raw": stub, "g2": stub},
                extra_arms=[{"arm_id": "frozen_g0_fork", "model_sha256": sha_c, "responses": stub}],
            )
            self.assertIn("extra_arms", payload)
            graded = elb.grade_submissions(minted, payload, out_dir=root / "grade1")
            extra_cmps = graded.aggregate_verdict.get("extra_arm_comparisons", [])
            self.assertEqual(len(extra_cmps), 1)
            self.assertEqual(extra_cmps[0]["arm_id"], "frozen_g0_fork")
            self.assertIn("mcnemar_p_one_sided", extra_cmps[0])
            with self.assertRaises(elb.LockboxReplayRefusedError):
                elb.grade_submissions(minted, payload, out_dir=root / "grade2")


if __name__ == "__main__":
    unittest.main()
