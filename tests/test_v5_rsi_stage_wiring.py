"""Unit tests for 100x RSI + Meta-RSI v5 coordinator wiring in `open_ended_rsi_stage.py`
and `shift_left_verifier.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import open_ended_rsi_stage as oers  # noqa: E402
import shift_left_verifier as slv  # noqa: E402


class TestV5RsiStageWiring(unittest.TestCase):
    def test_resolve_proposal_max_tokens_v5_precedence(self) -> None:
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V5": "1"}), 4096)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V5": "1", "RSI_100X_V4": "1"}), 4096)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V4": "1"}), 3072)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V3": "1"}), 3072)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={}), 8192)
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_100X_V5": "1", "RSI_PROPOSE_MAX_TOKENS": "5120"}),
            5120,
        )

    def test_eval_frontier_task_code_detailed_extracts_case_counts(self) -> None:
        task = {
            "modality": "noble_v3",
            "fn_name": "demo_fn",
            "require_ct": False,
            "require_pre_count": 1,
            "hidden_cases": [{"args": [1], "expected": 2}, {"args": [2], "expected": 4}, {"args": [3], "expected": 6}],
        }

        class _FakePool:
            def eval_one(self, source: str, fn_name: str, **kwargs: object):
                return (
                    False,
                    "E_EVAL_WRONG_RETURN:case 2 mismatch",
                    {"mode": "stream", "response": {"ok": False, "cases_passed": 2, "cases_total": 3}},
                )

        ok, err, cp, ct = oers._eval_frontier_task_code_detailed(
            task,
            "```rust\npub fn demo_fn(x: u64) -> u64 { x }\n```",
            noble_bin="/opt/sandbox/noble",
            use_hidden=True,
            verifier_pool=_FakePool(),
        )
        self.assertFalse(ok)
        self.assertIn("E_EVAL_WRONG_RETURN", err)
        self.assertEqual((cp, ct), (2, 3))

        ok2, err2 = oers._eval_frontier_task_code(
            task,
            "```rust\npub fn demo_fn(x: u64) -> u64 { x }\n```",
            noble_bin="/opt/sandbox/noble",
            use_hidden=True,
            verifier_pool=_FakePool(),
        )
        self.assertFalse(ok2)
        self.assertEqual(err2, err)

    def test_v5_train_epoch_manifest_defaults_and_v4_parity(self) -> None:
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        # Verify v5 defaults in cmd_train_epoch without breaking v4 parity
        self.assertIn('_mode_100x_v5_train = os.environ.get("RSI_100X_V5", "0").strip() == "1"', src)
        self.assertIn("0.15 if _mode_100x_v5_train else (0.18 if _mode_100x_v2_train else 0.25)", src)
        self.assertIn('"surgery_include_extrapolation":', src)
        self.assertIn('"1" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "1")', src)
        self.assertIn('"3" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "6")', src)
        self.assertIn("min_steps_default = 12 if _mode_100x_v5_train else 7", src)
        self.assertIn("NOBLE V3 COMPILER CHECKLIST", src)
        self.assertIn("lexical_tokens=lex_toks", src)

    def test_v5_eval_epoch_dev_preflight_parallel_and_eval_b1_untouched(self) -> None:
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        # Ensure B3 parallelizes ONLY _run_dev_slot_preflight under RSI_100X_V5=1 (or V6 cascade)
        self.assertIn("_mode_100x_v5_eval =", src)
        self.assertIn('"RSI_100X_V5"', src)
        self.assertIn("with ThreadPoolExecutor(max_workers=pf_workers) as pf_pool:", src)
        # Ensure held-out _memo_eval_greedy still resets prefix cache and runs on single ep
        memo_idx = src.index("def _memo_eval_greedy(")
        memo_body = src[memo_idx : memo_idx + 1800]
        self.assertIn("sss.reset_vllm_prefix_cache(ep)", memo_body)
        self.assertIn("endpoint=ep,", memo_body)
        self.assertNotIn("preflight_endpoints", memo_body)

    def test_v5_search_frontier_action_selector_symmetric(self) -> None:
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        self.assertIn('meta_sb.has_hook("select_next_repair_action")', src)
        self.assertIn("meta_sb.select_next_repair_action(", src)
        self.assertIn('mode_m == "verify_and_fix_case"', src)
        # Verify frozen_G0 keeps symmetric use_meta=_mode_100x_v4_s (which cascades from v5)
        self.assertIn('_search_arm("frozen_g0", None, use_meta=_mode_100x_v4_s)', src)

    def test_stage0_b1_turn0_real_cache_err_populates_exact_cases_passed(self) -> None:
        """B1 behavioral regression: real `.ca_meta_step_cache` `err0` lacks `cases_passed=k/n`;
        `_run_scheduled_repair` must evaluate `g0_text` locally so Turn 0 gets exact `4/6`."""
        import meta_rsi_core as mrc
        import open_ended_meta_stage as oems

        cand_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
            + "    best_i = 0\n"
            + "    for i, a in enumerate(attempts_history):\n"
            + "        if a['cases_passed'] > attempts_history[best_i]['cases_passed']:\n"
            + "            best_i = i\n"
            + "    mode = 'verify_and_fix_case' if attempts_history[best_i]['cases_passed'] >= 3 else 'patch_best'\n"
            + "    return {'mode': mode, 'temperature': 0.25, 'anchor_idx': best_i, 'feedback': f'best={best_i} cp={attempts_history[best_i][\"cases_passed\"]}'}\n"
        )
        sb = mrc.MetaProgramSandbox(cand_src)

        class _FakeSpec:
            fn_name = "demo_fn"
            require_ct = False
            require_pre_count = 1
            cases_json = tuple({"args": [i], "expected_ret": i} for i in range(6))

        class _FakeTask:
            task_id = "dev_b1_test"
            noble_spec = _FakeSpec()

        eval_calls = {"n": 0}
        seen_prompts: list[str] = []

        def _fake_eval(task, raw_text, *, noble_bin, stream_client=None):
            eval_calls["n"] += 1
            if eval_calls["n"] == 1:
                # Turn-0 local re-eval: 4/6 passed
                return False, "E_EVAL_WRONG_RETURN: case 4: expected ret 4, got 99", 4, 6
            if eval_calls["n"] == 2:
                # Turn-1 regression: only 1/6 passed
                return False, "E_EVAL_WRONG_RETURN: case 1: expected ret 1, got 0", 1, 6
            return True, "OK", 6, 6

        class _FakeGen:
            def __init__(self, text: str) -> None:
                self.text = text

        def _fake_vllm(endpoint, model_id, prompt, **kwargs):
            seen_prompts.append(prompt)
            return _FakeGen("```rust\npub fn demo_fn(x: u64) -> u64 { x }\n```")

        with mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval), mock.patch.object(
            oems.sss, "_vllm_generate", side_effect=_fake_vllm
        ):
            solved = oems._run_scheduled_repair(
                sb=sb,
                task=_FakeTask(),
                prompt="SPEC: demo",
                g0_text="```rust\npub fn demo_fn(x: u64) -> u64 { x.wrapping_add(1u64) }\n```",
                err0="E_EVAL_WRONG_RETURN: case 4: expected ret 4, got 99",
                endpoint="http://127.0.0.1:18101",
                model_id="demo",
                noble_bin="/opt/sandbox/noble",
                base_seed=42,
                budget_calls=2,
                turn1_temp=0.25,
                turn2_temp=0.5,
            )
        self.assertTrue(solved)
        self.assertEqual(len(seen_prompts), 2)
        # Turn 1 must see 4/6 cases passed and select verify_and_fix_case on anchor 0!
        self.assertIn("4/6 cases passed", seen_prompts[0])
        self.assertIn("REQUIRED ARITHMETIC TRACE", seen_prompts[0])
        # Turn 2 must STILL anchor on Turn 0 (4/6) after Turn 1 regressed to 1/6!
        self.assertIn("best=0 cp=4", seen_prompts[1])
        self.assertIn("turn 0, 4/6 cases passed", seen_prompts[1])

    def test_stage0_b2_triage_cache_preserves_cases_passed_without_key_drift(self) -> None:
        rec_no_counts = {
            "task_id": "dev_task_01",
            "model_name": "base",
            "prompt": "SPEC: demo",
            "seed": 123,
            "temperature": 0.0,
            "ok0": False,
            "err0": "E_EVAL_WRONG_RETURN: case 2",
            "raw_text": "```rust\npub fn f() -> u64 { 0 }\n```",
            "split": "dev",
        }
        rec_with_counts = dict(rec_no_counts, cases_passed=3, cases_total=6)
        c1 = slv.build_triage_turn0_cache([rec_no_counts])
        c2 = slv.build_triage_turn0_cache([rec_with_counts])
        self.assertEqual(list(c1.keys()), list(c2.keys()))
        hit = slv.lookup_triage_turn0_hit(
            c2,
            task_id="dev_task_01",
            model_name="base",
            prompt_text="SPEC: demo",
            seed=123,
            temperature=0.0,
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit["cases_passed"], 3)
        self.assertEqual(hit["cases_total"], 6)

    def test_stage0_b3_self_test_catches_zero_cases_div_and_w1_ast_headroom(self) -> None:
        import meta_rsi_core as mrc

        self.assertGreaterEqual(mrc.MAX_META_AST_NODES, 2400)
        self.assertGreaterEqual(mrc.MAX_META_SOURCE_BYTES, 24576)

        buggy_div0 = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
            + "    ratio = attempts_history[-1]['cases_passed'] / attempts_history[-1]['cases_total']\n"
            + "    return {'mode': 'patch_last', 'temperature': 0.5, 'anchor_idx': -1, 'feedback': f'r={ratio}'}\n"
        )
        sb = mrc.MetaProgramSandbox(buggy_div0)
        with self.assertRaises(mrc.MetaRsiError) as ctx:
            sb.run_self_test_battery()
        self.assertEqual(ctx.exception.code, "E_META_RUNTIME")

    def test_stage0_b4_verify_noble_proposal_uses_verifier_pool(self) -> None:
        import open_ended_frontier as oef

        prop = oef.ProposedNobleKernel(
            domain="bitvec_pack",
            fn_name="demo_pool_fn",
            signature="pub fn demo_pool_fn(x: u64) -> u64",
            spec="Return x * 3 + 1.",
            ref_code="/// @pre x <= 1000\npub fn demo_pool_fn(x: u64) -> u64 { x.wrapping_mul(3u64).wrapping_add(1u64) }",
            require_ct=False,
            require_pre_count=1,
            test_arg_lists=((1,), (2,), (3,), (4,)),
        )
        pool_calls = {"n": 0}

        class _FakePool:
            def eval_one(self, source: str, fn_name: str, *, cases=(), **kwargs):
                pool_calls["n"] += 1
                if len(cases) == 1 and cases[0]["expected_ret"] == oef._PROBE_SENTINEL_RET:
                    x = cases[0]["args"][0]
                    return (
                        False,
                        f"E_EVAL_WRONG_RETURN: got ret {x * 3 + 1}",
                        {
                            "mode": "stream",
                            "response": {
                                "ok": False,
                                "error_code": "E_EVAL_WRONG_RETURN",
                                "first_failure": f"case 0: expected ret -918273645, got {x * 3 + 1}",
                            },
                        },
                    )
                if "wrapping_mul" not in source:
                    return False, "E_EVAL_WRONG_RETURN", {"mode": "stream", "response": {"ok": False}}
                return True, "OK", {"mode": "stream", "response": {"ok": True, "cases_passed": len(cases)}}

        with mock.patch.object(oef, "_run_noble_eval_json", side_effect=AssertionError("must not spawn subprocess")):
            vt, err = oef.verify_noble_proposal_with_compiler(
                prop,
                task_id="sp_pool_test",
                epoch_index=55,
                noble_bin="/opt/sandbox/noble",
                verifier_pool=_FakePool(),
            )
        self.assertIsNotNone(vt, f"unexpected err: {err}")
        self.assertGreaterEqual(pool_calls["n"], 8)  # 4 probes + 1 selfcheck + 3 stubs

    def test_v51_stratified_discriminative_screen_balances_solved_and_compiled_misses(self) -> None:
        import meta_tournament_bench as mtb

        tasks = [{"task_id": f"t_{i:02d}"} for i in range(12)]
        solved = ["t_01", "t_03", "t_05", "t_07"]
        compiled_unsolved = ["t_04", "t_08", "t_10"]
        unsolved = ["t_00", "t_02", "t_04", "t_06", "t_08", "t_10"]

        # Legacy default unchanged: picks only unsolved
        legacy = mtb.select_failure_targeted_screen_tasks(tasks, unsolved_task_ids=unsolved, max_tasks=6)
        self.assertEqual([t["task_id"] for t in legacy], ["t_00", "t_02", "t_04", "t_06", "t_08", "t_10"])

        # v5.1/v6 stratified discriminative: reserves >=50% of M_parent-solved for N=24 gating
        # (2 of 4 solved in screen) + 3 compiled E_EVAL unsolved + 1 other unsolved = 6 tasks!
        strat = mtb.select_failure_targeted_screen_tasks(
            tasks,
            unsolved_task_ids=unsolved,
            solved_task_ids=solved,
            compiled_unsolved_task_ids=compiled_unsolved,
            stratified_discriminative=True,
            max_tasks=6,
        )
        self.assertEqual([t["task_id"] for t in strat], ["t_01", "t_03", "t_04", "t_08", "t_10", "t_00"])

    def test_v51_probe_tasks_and_sparse_slot_step_uncapping(self) -> None:
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        self.assertIn('_default_probe_tasks = "4" if _mode_100x_v5_exp else "2"', src)
        self.assertIn('eff_epochs = max(float(meta_recipe["max_epochs"]), 4.0 if _mode_100x_v5_train else 3.0)', src)
        self.assertIn("if (_mode_100x_v5_train and 0 < max_g_slot_n <= 6)", src)


if __name__ == "__main__":
    unittest.main()
