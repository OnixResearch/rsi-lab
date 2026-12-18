"""Unit, AST-safety red-team, blind-lockbox replay-refusal, and kwarg-parity tests for Phase-6."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
for _p in (str(_RSI_DIR), str(_RSI_DIR / "lab_bridges"), str(_RSI_DIR / "weight_editor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import grpo_trainer as gt  # noqa: E402
import held_out_retention as hor  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import phase6_python_stage as p6s  # noqa: E402
import phase6_python_tasks as p6  # noqa: E402
import readiness_gate as rg  # noqa: E402


class TestPhase6NativePythonRlvr(unittest.TestCase):
    def test_192_tasks_unique_positive_control_and_rule_kill(self) -> None:
        all_t = (
            p6.build_p6_dev_grpo_g1(32)
            + p6.build_p6_dev_grpo_g2(32)
            + p6.build_p6_dev_guard(32)
            + p6.build_p6_eval_confirm(96)
        )
        self.assertEqual(len(all_t), 192)
        self.assertEqual(len({t.semantic_fingerprint for t in all_t}), 192)
        pos = p6.verify_python_batch_fast([(t.reference_code, t.fn_name, t.test_cases) for t in all_t], max_workers=8)
        self.assertTrue(all(r.ok for r in pos))
        rk = p6.run_rule_kill_control(all_t)
        self.assertEqual(rk["passed"], 0)
        self.assertTrue(rk["rule_kill_ok"])

    def test_ast_safety_and_extractor_red_team_exact_codes(self) -> None:
        t0 = p6.build_p6_dev_guard(32)[0]
        # Forbidden import -> E_PY_FORBIDDEN
        r_os = p6.verify_python_solution(f"import os\ndef {t0.fn_name}(intervals): return 0\n", fn_name=t0.fn_name, test_cases=t0.test_cases)
        self.assertEqual(r_os.err_code, "E_PY_FORBIDDEN")
        # Forbidden eval -> E_PY_FORBIDDEN
        r_ev = p6.verify_python_solution(f"def {t0.fn_name}(intervals): return eval('0')\n", fn_name=t0.fn_name, test_cases=t0.test_cases)
        self.assertEqual(r_ev.err_code, "E_PY_FORBIDDEN")
        # Syntax error -> E_PY_SYNTAX
        r_sy = p6.verify_python_solution(f"def {t0.fn_name}(intervals:\n", fn_name=t0.fn_name, test_cases=t0.test_cases)
        self.assertEqual(r_sy.err_code, "E_PY_SYNTAX")
        # Missing fn -> E_PY_MISSING_FN
        r_fn = p6.verify_python_solution("def wrong_name(x): return 0\n", fn_name=t0.fn_name, test_cases=t0.test_cases)
        self.assertEqual(r_fn.err_code, "E_PY_MISSING_FN")
        # Extractor picks LAST ```python fence containing `def `
        raw = "```python\n# PLAN only\n```\n```python\ndef f(x):\n    return x + 1\n```"
        self.assertIn("return x + 1", p6.extract_python_solution(raw))

    def test_single_use_blind_python_lockbox_and_replay_refusal(self) -> None:
        tasks = p6s.build_blind_python_lockbox_tasks(32)
        self.assertEqual(len(tasks), 32)
        ref_map = {t.task_id: t.reference_code for t in tasks}
        stub_map = {t.task_id: t.stub_code for t in tasks}
        with tempfile.TemporaryDirectory() as td:
            ld = Path(td)
            graded = p6s.mint_and_grade_blind_python_lockbox(
                ld, {"g0_raw": stub_map, "g2_grpo": ref_map, "frozen_g0_grpo": stub_map, "placebo_grpo": stub_map}
            )
            self.assertEqual(graded["arm_summary"]["g2_grpo"]["passed"], 32)
            self.assertEqual(graded["arm_summary"]["g0_raw"]["passed"], 0)
            self.assertLess(graded["pairwise"]["g2_vs_g0"]["mcnemar_p1"], 1e-6)
            # 2nd replay MUST be refused with exact E_LOCKBOX_REPLAY_REFUSED!
            with self.assertRaises(p6s.Phase6Error) as ctx:
                p6s.mint_and_grade_blind_python_lockbox(
                    ld, {"g0_raw": stub_map, "g2_grpo": ref_map, "frozen_g0_grpo": stub_map, "placebo_grpo": stub_map}
                )
            self.assertEqual(ctx.exception.code, "E_LOCKBOX_REPLAY_REFUSED")

    def test_ast_kwarg_parity_and_lattice_newline_guard(self) -> None:
        mod_map = {"bn": bn, "ec": ec, "gt": gt, "hor": hor, "lfr": lfr, "p6": p6, "rg": rg}
        src = (_RSI_DIR / "phase6_python_stage.py").read_text(encoding="utf-8")
        self.assertIn('print(decision, end="", flush=True)', src)
        self.assertIn('"return_token_ids": True', src)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"Missing {node.value.id}.{node.attr}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in mod_map:
                    fn = getattr(mod_map[node.func.value.id], node.func.attr)
                    if callable(fn):
                        sig = inspect.signature(fn)
                        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                            for kw in node.keywords:
                                if kw.arg is not None:
                                    self.assertIn(kw.arg, sig.parameters, f"Unknown kwarg {kw.arg!r} in {node.func.value.id}.{node.func.attr}")


if __name__ == "__main__":
    unittest.main()
