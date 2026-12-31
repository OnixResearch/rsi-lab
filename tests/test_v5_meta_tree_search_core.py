"""Unit tests for Meta-RSI v5 Closed-Loop Tree-Search Core & Structural Diversity Gate."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import meta_rsi_core as mrc  # noqa: E402


M3_STATIC_FLAT_SOURCE = (
    mrc.DEFAULT_META_PROGRAM_SOURCE
    + """

def plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):
    plan = []
    for idx in range(max(1, int(budget_calls))):
        plan.append({
            "mode": "rewrite_from_spec",
            "temperature": 0.95,
            "feedback": build_repair_feedback(task_prompt, prev_code, compiler_error, idx + 1),
        })
    return plan
"""
)


CLOSED_LOOP_TREE_SEARCH_HOOK = """

def select_next_repair_action(task_prompt, attempts_history, budget_left):
    if not attempts_history:
        return {
            "mode": "rewrite_from_spec",
            "temperature": 0.55,
            "anchor_idx": -1,
            "feedback": "Derive a clean Noble implementation directly from SPEC.",
        }
    best_idx = 0
    best_passed = -1
    for idx, att in enumerate(attempts_history):
        passed = int(att.get("cases_passed", 0))
        if passed > best_passed:
            best_passed = passed
            best_idx = idx
    last = attempts_history[-1]
    last_passed = int(last.get("cases_passed", 0))
    last_code = str(last.get("error_code", ""))
    if best_passed > last_passed and best_passed > 0:
        return {
            "mode": "patch_best",
            "temperature": 0.25 if budget_left <= 2 else 0.45,
            "anchor_idx": best_idx,
            "feedback": "Backtrack to best passing attempt and fix the residual error without syntax regressions.",
        }
    if last_code == "E_EVAL_WRONG_RETURN" and last_passed > 0:
        return {
            "mode": "verify_and_fix_case",
            "temperature": 0.20,
            "anchor_idx": len(attempts_history) - 1,
            "feedback": "Isolate the exact failing input/expected/actual case and patch the arithmetic/bit-order bug.",
        }
    if best_passed == 0 and len(attempts_history) >= 2:
        return {
            "mode": "rewrite_from_spec",
            "temperature": 0.70,
            "anchor_idx": -1,
            "feedback": "Repeated 0-pass drafts: rewrite cleanly from SPEC honoring all @pre/@ct contracts.",
        }
    return {
        "mode": "patch_last",
        "temperature": 0.40,
        "feedback": build_repair_feedback(
            task_prompt,
            str(last.get("code", "")),
            str(last.get("error", "")),
            len(attempts_history),
        ),
    }
"""


class TestV5MetaTreeSearchCore(unittest.TestCase):
    def test_optional_hooks_registry_and_has_hook_backward_compat(self) -> None:
        self.assertEqual(mrc.OPTIONAL_META_HOOKS["select_next_repair_action"], 3)
        self.assertTrue(
            frozenset({"patch_last", "patch_best", "rewrite_from_spec", "verify_and_fix_case"}).issubset(
                mrc.ALLOWED_REPAIR_ACTION_MODES
            ),
        )

        # Default M_0 / M_3 without 7th hook remains 100% backward-compatible
        sb_default = mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)
        self.assertTrue(sb_default.has_hook("build_repair_feedback"))
        self.assertFalse(sb_default.has_hook("select_next_repair_action"))
        self.assertFalse(sb_default.has_hook("plan_repair_schedule"))
        # Safe builtins / math helpers must NOT report as user hooks
        self.assertFalse(sb_default.has_hook("clamp"))
        self.assertFalse(sb_default.has_hook("len"))

        smoke = sb_default.run_self_test_battery()
        self.assertTrue(smoke["ok"])
        self.assertFalse(smoke["smoke_has_custom_action_selector"])
        self.assertIsNone(smoke["smoke_next_repair_action"])

        fallback_act = sb_default.select_next_repair_action(
            "Spec",
            [
                {
                    "turn": 0,
                    "code": "pub fn f() -> i64 { buf.len() as i64 }",
                    "error": "E_R2N_PARSE: .len() forbidden",
                    "error_code": "E_R2N_PARSE",
                    "cases_passed": 0,
                    "cases_total": 6,
                }
            ],
            budget_left=4,
            default_temp=0.55,
        )
        self.assertEqual(fallback_act["mode"], "patch_last")
        self.assertAlmostEqual(fallback_act["temperature"], 0.55)
        self.assertEqual(fallback_act["anchor_idx"], -1)
        self.assertFalse(fallback_act["custom_action"])
        self.assertTrue(fallback_act["feedback"].strip())

    def test_select_next_repair_action_valid_modes_anchor_and_sanitization(self) -> None:
        v5_src = M3_STATIC_FLAT_SOURCE + CLOSED_LOOP_TREE_SEARCH_HOOK
        audit = mrc.validate_meta_program_ast(v5_src)
        self.assertTrue(audit.ok, msg=audit.detail)
        sb = mrc.MetaProgramSandbox(v5_src)
        self.assertTrue(sb.has_hook("select_next_repair_action"))
        self.assertTrue(sb.has_hook("plan_repair_schedule"))

        smoke = sb.run_self_test_battery()
        self.assertTrue(smoke["ok"])
        self.assertTrue(smoke["smoke_has_custom_action_selector"])
        self.assertEqual(smoke["smoke_next_repair_action"]["mode"], "patch_best")
        self.assertEqual(smoke["smoke_next_repair_action"]["anchor_idx"], 0)

        # 1. Backtrack via `patch_best` to attempt 0 when attempt 1 regressed to E_R2N_PARSE
        hist_regress = [
            {
                "turn": 0,
                "code": "pub fn f(x: u64) -> i64 { x as i64 }",
                "error": "E_EVAL_WRONG_RETURN: expected 11 got 9",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 4,
                "cases_total": 6,
                "secret_extra_field": "MUST_BE_STRIPPED",
            },
            {
                "turn": 1,
                "code": "pub fn f(x: u64) -> i64 { broken",
                "error": "E_R2N_PARSE: unexpected EOF",
                "error_code": "E_R2N_PARSE",
                "cases_passed": 0,
                "cases_total": 6,
            },
        ]
        act_best = sb.select_next_repair_action("Spec", hist_regress, budget_left=2)
        self.assertEqual(act_best["mode"], "patch_best")
        self.assertEqual(act_best["anchor_idx"], 0)
        self.assertAlmostEqual(act_best["temperature"], 0.25)
        self.assertTrue(act_best["custom_action"])

        # 2. Near-miss `E_EVAL_WRONG_RETURN` selects `verify_and_fix_case` with explicit anchor_idx
        hist_nearmiss = [hist_regress[0]]
        act_verify = sb.select_next_repair_action("Spec", hist_nearmiss, budget_left=3)
        self.assertEqual(act_verify["mode"], "verify_and_fix_case")
        self.assertEqual(act_verify["anchor_idx"], 0)
        self.assertAlmostEqual(act_verify["temperature"], 0.20)

        # 3. Single 0-pass syntax error uses `patch_last` with omitted anchor_idx defaulting to -1
        act_last = sb.select_next_repair_action("Spec", [hist_regress[1]], budget_left=4)
        self.assertEqual(act_last["mode"], "patch_last")
        self.assertEqual(act_last["anchor_idx"], -1)

        # 4. Deep-copy sanitization: candidate mutation of attempts_history cannot leak to caller,
        #    and extra caller keys are stripped before reaching sandboxed code.
        mutating_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + """
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    has_secret = "secret_extra_field" in attempts_history[0]
    attempts_history[0]["cases_passed"] = 999
    attempts_history.append({"turn": 99})
    return {
        "mode": "patch_last",
        "temperature": 0.5,
        "anchor_idx": 0,
        "feedback": "secret_seen=" + str(has_secret),
    }
"""
        )
        sb_mut = mrc.MetaProgramSandbox(mutating_src)
        caller_hist = [dict(hist_regress[0])]
        res_mut = sb_mut.select_next_repair_action("Spec", caller_hist, budget_left=2)
        self.assertEqual(res_mut["feedback"], "secret_seen=False")
        self.assertEqual(len(caller_hist), 1)
        self.assertEqual(caller_hist[0]["cases_passed"], 4)

    def test_select_next_repair_action_fail_closed_rejections(self) -> None:
        sample_hist = [
            {
                "turn": 0,
                "code": "pub fn f() -> i64 { 0 }",
                "error": "E_EVAL_WRONG_RETURN",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 3,
                "cases_total": 6,
            }
        ]

        # Bad arity caught at AST validation time
        bad_arity_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history):\n    return {}\n"
        )
        audit = mrc.validate_meta_program_ast(bad_arity_src)
        self.assertFalse(audit.ok)
        self.assertEqual(audit.error_code, "E_META_HOOK_ARITY")

        # Bad mode -> E_META_INVALID_ACTION_MODE
        for bad_mode_expr in ("'cheat_oracle'", "''", "None", "123"):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + f"\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
                + f"    return {{'mode': {bad_mode_expr}, 'temperature': 0.3, 'anchor_idx': -1, 'feedback': 'fix'}}\n"
            )
            sb = mrc.MetaProgramSandbox(src)
            with self.assertRaises(mrc.MetaRsiError) as ctx:
                sb.select_next_repair_action("Spec", sample_hist, budget_left=3)
            self.assertEqual(ctx.exception.code, "E_META_INVALID_ACTION_MODE")

        # Out-of-bounds or wrong-type anchor_idx -> E_META_CONTRACT
        for bad_anchor_expr in ("1", "5", "-2", "True", "0.5", "'0'"):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
                + f"    return {{'mode': 'patch_best', 'temperature': 0.3, 'anchor_idx': {bad_anchor_expr}, 'feedback': 'fix'}}\n"
            )
            sb = mrc.MetaProgramSandbox(src)
            with self.assertRaises(mrc.MetaRsiError) as ctx:
                sb.select_next_repair_action("Spec", sample_hist, budget_left=3)
            self.assertEqual(ctx.exception.code, "E_META_CONTRACT")

        # anchor_idx=0 on empty attempts_history -> E_META_CONTRACT
        src_a0 = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
            + "    return {'mode': 'patch_best', 'temperature': 0.3, 'anchor_idx': 0, 'feedback': 'fix'}\n"
        )
        with self.assertRaises(mrc.MetaRsiError) as ctx_empty:
            mrc.MetaProgramSandbox(src_a0).select_next_repair_action("Spec", [], budget_left=3)
        self.assertEqual(ctx_empty.exception.code, "E_META_CONTRACT")

        # Bad temperature (negative, > 1.15, inf, nan, bool, str) -> E_META_CONTRACT
        for bad_temp_expr in ("-0.01", "1.16", "float('inf')", "float('nan')", "True", "'0.5'"):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
                + f"    return {{'mode': 'patch_last', 'temperature': {bad_temp_expr}, 'anchor_idx': -1, 'feedback': 'fix'}}\n"
            )
            sb = mrc.MetaProgramSandbox(src)
            with self.assertRaises(mrc.MetaRsiError) as ctx:
                sb.select_next_repair_action("Spec", sample_hist, budget_left=3)
            self.assertEqual(ctx.exception.code, "E_META_CONTRACT")

        # Empty / whitespace / non-str feedback -> E_META_CONTRACT
        for bad_fb_expr in ("''", "'   \\n  '", "None", "42"):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
                + f"    return {{'mode': 'patch_last', 'temperature': 0.3, 'anchor_idx': -1, 'feedback': {bad_fb_expr}}}\n"
            )
            sb = mrc.MetaProgramSandbox(src)
            with self.assertRaises(mrc.MetaRsiError) as ctx:
                sb.select_next_repair_action("Spec", sample_hist, budget_left=3)
            self.assertEqual(ctx.exception.code, "E_META_CONTRACT")

        # Runtime crash inside select_next_repair_action fails closed in both direct call and self-test battery
        crash_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
            + "    x = 1 / 0\n"
            + "    return {'mode': 'patch_last', 'temperature': 0.3, 'feedback': str(x)}\n"
        )
        sb_crash = mrc.MetaProgramSandbox(crash_src)
        with self.assertRaises(mrc.MetaRsiError) as ctx_rt:
            sb_crash.run_self_test_battery()
        self.assertEqual(ctx_rt.exception.code, "E_META_RUNTIME")

    def test_audit_meta_mutation_substantiveness_rejects_epsilon_accepts_tree_search(self) -> None:
        # 1. ep54-style `0.95 -> 0.97` epsilon tweak MUST be rejected fail-closed!
        ep54_tweak = M3_STATIC_FLAT_SOURCE.replace('"temperature": 0.95', '"temperature": 0.97')
        ok_ep54, code_ep54 = mrc.audit_meta_mutation_substantiveness(M3_STATIC_FLAT_SOURCE, ep54_tweak)
        self.assertFalse(ok_ep54)
        self.assertEqual(code_ep54, "E_META_TRIVIAL_EPSILON_TWEAK")

        # 2. Boundary delta exactly 0.08 + tiny string tweak (< 40 chars) + docstring fluff -> still rejected!
        ep54_boundary = M3_STATIC_FLAT_SOURCE.replace(
            'def plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n',
            'def plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n'
            '    """Long decorative docstring that must not bypass the structural diversity gate at all."""\n',
        ).replace('"temperature": 0.95', '"temperature": 1.03')
        ok_bnd, code_bnd = mrc.audit_meta_mutation_substantiveness(M3_STATIC_FLAT_SOURCE, ep54_boundary)
        self.assertFalse(ok_bnd)
        self.assertEqual(code_bnd, "E_META_TRIVIAL_EPSILON_TWEAK")

        # 3. Adding `select_next_repair_action` closed-loop tree-search hook -> immediately accepted!
        v5_tree = M3_STATIC_FLAT_SOURCE + CLOSED_LOOP_TREE_SEARCH_HOOK
        ok_hook, code_hook = mrc.audit_meta_mutation_substantiveness(M3_STATIC_FLAT_SOURCE, v5_tree)
        self.assertTrue(ok_hook)
        self.assertEqual(code_hook, "OK_NEW_HOOK_ADDED")

        # 4. Adding a real branch inside an existing repair hook -> accepted as substantive!
        branch_mut = M3_STATIC_FLAT_SOURCE.replace(
            '"temperature": 0.95,',
            '"temperature": 0.35 if "E_EVAL_WRONG_RETURN" in str(compiler_error) else 0.85,',
        )
        ok_br, code_br = mrc.audit_meta_mutation_substantiveness(M3_STATIC_FLAT_SOURCE, branch_mut)
        self.assertTrue(ok_br)
        self.assertEqual(code_br, "OK_SUBSTANTIVE_MUTATION")

        # 5. Once both parent & candidate have `select_next_repair_action`, an epsilon tweak inside it is rejected,
        #    while adding a new branch or substantial numeric shift (> 0.08) is accepted!
        v5_eps = v5_tree.replace('"temperature": 0.20', '"temperature": 0.24')
        ok_v5_eps, code_v5_eps = mrc.audit_meta_mutation_substantiveness(v5_tree, v5_eps)
        self.assertFalse(ok_v5_eps)
        self.assertEqual(code_v5_eps, "E_META_TRIVIAL_EPSILON_TWEAK")

        v5_big_temp = v5_tree.replace('"temperature": 0.20', '"temperature": 0.05')
        ok_v5_big, code_v5_big = mrc.audit_meta_mutation_substantiveness(v5_tree, v5_big_temp)
        self.assertTrue(ok_v5_big)
        self.assertEqual(code_v5_big, "OK_SUBSTANTIVE_MUTATION")

        # 6. Syntax error fails closed
        ok_syn, code_syn = mrc.audit_meta_mutation_substantiveness(M3_STATIC_FLAT_SOURCE, "def broken(:")
        self.assertFalse(ok_syn)
        self.assertEqual(code_syn, "E_META_SYNTAX")

    def test_build_meta_mutation_prompt_documents_v5_tree_search_and_diversity_gate(self) -> None:
        prompt = mrc.build_meta_mutation_prompt(
            parent_source=M3_STATIC_FLAT_SOURCE,
            dev_diagnostics={"ep54_tie_rate": "29/29", "dominant_error": "E_EVAL_WRONG_RETURN"},
        )
        for required_token in (
            "select_next_repair_action",
            "patch_best",
            "verify_and_fix_case",
            "rewrite_from_spec",
            "patch_last",
            "anchor_idx",
            "E_META_TRIVIAL_EPSILON_TWEAK",
            "temp=0.95",
            "cases_passed",
            "E_EVAL_WRONG_RETURN",
        ):
            self.assertIn(required_token, prompt, msg=f"missing `{required_token}` in meta mutation prompt")


if __name__ == "__main__":
    unittest.main()
