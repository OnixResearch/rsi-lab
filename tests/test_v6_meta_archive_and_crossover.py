"""Unit tests for Meta-RSI v6 Pillars F4 (MAP-Elites Archive + Crossover Drafts) & F5 (NSSA IR Visibility)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import meta_rsi_core as mrc  # noqa: E402
import v6_meta_archive as v6a  # noqa: E402


CROSSOVER_META_PROGRAM_SOURCE = (
    mrc.DEFAULT_META_PROGRAM_SOURCE
    + '''

def select_next_repair_action(task_prompt, attempts_history, budget_left):
    """Closed-loop tree search with complementary partial-pass draft crossover."""
    if not attempts_history:
        return {
            "mode": "rewrite_from_spec",
            "temperature": 0.55,
            "anchor_idx": -1,
            "second_anchor_idx": -1,
            "feedback": "Start cleanly from SPEC.",
        }
    best_idx = 0
    best_passed = -1
    for idx, att in enumerate(attempts_history):
        cp = int(att.get("cases_passed", 0))
        if cp > best_passed:
            best_passed = cp
            best_idx = idx

    # Detect complementary partial-pass drafts via per-case bitmask (`case_results`)
    if len(attempts_history) >= 2:
        best_pair = (-1, -1)
        best_union = best_passed
        for i in range(len(attempts_history)):
            cr_i = list(attempts_history[i].get("case_results", []))
            if not cr_i:
                continue
            for j in range(i + 1, len(attempts_history)):
                cr_j = list(attempts_history[j].get("case_results", []))
                if len(cr_j) != len(cr_i):
                    continue
                union_cov = 0
                i_only = 0
                j_only = 0
                for a_ok, b_ok in zip(cr_i, cr_j):
                    if a_ok or b_ok:
                        union_cov = union_cov + 1
                    if a_ok and not b_ok:
                        i_only = i_only + 1
                    if b_ok and not a_ok:
                        j_only = j_only + 1
                if i_only > 0 and j_only > 0 and union_cov > best_union:
                    best_union = union_cov
                    best_pair = (i, j)
        if best_pair[0] >= 0:
            return {
                "mode": "crossover_drafts",
                "temperature": 0.25,
                "anchor_idx": best_pair[0],
                "second_anchor_idx": best_pair[1],
                "feedback": "Combine complementary passing cases from both drafts into one unified Noble kernel.",
            }

    last = attempts_history[-1]
    if best_passed > int(last.get("cases_passed", 0)) and best_passed > 0:
        return {
            "mode": "patch_best",
            "temperature": 0.30,
            "anchor_idx": best_idx,
            "second_anchor_idx": -1,
            "feedback": "Backtrack to highest-cases_passed draft.",
        }
    fcs = list(last.get("failing_cases", []))
    if best_passed > 0 and fcs:
        return {
            "mode": "verify_and_fix_case",
            "temperature": 0.20,
            "anchor_idx": best_idx,
            "second_anchor_idx": -1,
            "feedback": "Fix failing case " + str(fcs[0].get("case_idx", 0)) + ": " + str(fcs[0].get("detail", "")),
        }
    return {
        "mode": "patch_last",
        "temperature": 0.40,
        "anchor_idx": -1,
        "feedback": build_repair_feedback(
            task_prompt,
            str(last.get("code", "")),
            str(last.get("error", "")),
            len(attempts_history),
        ),
    }
'''
)


def _make_entry(
    *,
    epoch_id: str,
    sha: str,
    parent_meta_gen: int = 3,
    has_select_next: bool = True,
    meta_wins: int = 0,
    meta_losses: int = 0,
    cand_recovered: int = 0,
    parent_recovered: int = 0,
    turn0_misses: int = 12,
    verdict: str = "HOLD_META",
    runtime_errors: int = 0,
    hook_summary: str = "def select_next_repair_action(p, h, b): return {'mode': 'patch_best'}",
) -> v6a.MetaArchiveEntry:
    return v6a.MetaArchiveEntry(
        epoch_id=epoch_id,
        candidate_sha256=sha,
        parent_meta_gen=parent_meta_gen,
        has_select_next=has_select_next,
        meta_wins=meta_wins,
        meta_losses=meta_losses,
        cand_recovered=cand_recovered,
        parent_recovered=parent_recovered,
        turn0_misses=turn0_misses,
        verdict=verdict,
        runtime_errors=runtime_errors,
        hook_summary=hook_summary,
    )


class TestV6MetaArchive(unittest.TestCase):
    def test_archive_persistence_roundtrip_missing_and_corrupt_fail_soft(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6_arch_") as td:
            arch_path = Path(td) / "meta_archive.json"
            self.assertEqual(v6a.load_meta_archive(arch_path), [])

            # Corrupt JSON -> []
            arch_path.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(v6a.load_meta_archive(arch_path), [])

            # Wrong schema -> []
            arch_path.write_text(json.dumps({"schema": "wrong.v0", "entries": []}), encoding="utf-8")
            self.assertEqual(v6a.load_meta_archive(arch_path), [])

            # Roundtrip valid entries + verify hook_summary cap <= 600 chars
            long_summary = "x" * 1200
            ep55 = _make_entry(
                epoch_id="ep55",
                sha="a" * 64,
                meta_wins=1,
                meta_losses=1,
                cand_recovered=5,
                parent_recovered=5,
                verdict="HOLD_META",
                hook_summary=long_summary,
            )
            self.assertLessEqual(len(ep55.hook_summary), 600)
            ep56 = _make_entry(
                epoch_id="ep56",
                sha="b" * 64,
                meta_wins=0,
                meta_losses=2,
                cand_recovered=3,
                parent_recovered=5,
                verdict="HOLD_META",
                hook_summary="def select_next_repair_action(p, h, b): return {'mode': 'rewrite_from_spec', 'temperature': 1.1}",
            )
            v6a.save_meta_archive(arch_path, [ep55, ep56])
            raw_payload = json.loads(arch_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_payload["schema"], "rsi-lab.meta-archive.v1")
            self.assertEqual(raw_payload["entry_count"], 2)
            # Atomic write leaves zero temp files behind
            self.assertEqual([p.name for p in Path(td).iterdir()], ["meta_archive.json"])

            reloaded = v6a.load_meta_archive(arch_path)
            self.assertEqual(reloaded, [ep55, ep56])

    def test_archive_deduplication_and_cap_32_preserves_elites_and_worst(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6_arch_cap_") as td:
            arch_path = Path(td) / "meta_archive.json"
            # Seed an early top elite and an early worst regression
            elite = _make_entry(
                epoch_id="ep01_elite",
                sha="e" * 64,
                meta_wins=4,
                meta_losses=0,
                cand_recovered=9,
                parent_recovered=5,
                verdict="PROMOTE_META",
            )
            worst = _make_entry(
                epoch_id="ep02_worst",
                sha="f" * 64,
                meta_wins=0,
                meta_losses=5,
                cand_recovered=0,
                parent_recovered=5,
                verdict="HOLD_META",
            )
            v6a.record_meta_archive_entry(arch_path, elite)
            v6a.record_meta_archive_entry(arch_path, worst)

            # Duplicate (epoch_id, candidate_sha256) updates in place rather than duplicating
            elite_updated = _make_entry(
                epoch_id="ep01_elite",
                sha="e" * 64,
                meta_wins=5,
                meta_losses=0,
                cand_recovered=10,
                parent_recovered=5,
                verdict="PROMOTE_META",
            )
            after_dup = v6a.record_meta_archive_entry(arch_path, elite_updated)
            self.assertEqual(len(after_dup), 2)
            self.assertEqual(after_dup[0].meta_wins, 5)

            # Add 40 neutral epochs -> archive stays strictly bounded <= 32,
            # while retaining elite, worst, and most recent entries
            for idx in range(40):
                neutral = _make_entry(
                    epoch_id=f"ep_neutral_{idx:02d}",
                    sha=f"{idx:064x}",
                    meta_wins=0,
                    meta_losses=0,
                    cand_recovered=4,
                    parent_recovered=4,
                )
                v6a.record_meta_archive_entry(arch_path, neutral)

            loaded = v6a.load_meta_archive(arch_path)
            self.assertEqual(len(loaded), 32)
            loaded_ids = {e.epoch_id for e in loaded}
            self.assertIn("ep01_elite", loaded_ids)
            self.assertIn("ep02_worst", loaded_ids)
            self.assertIn("ep_neutral_39", loaded_ids)

    def test_extract_hook_summary_and_map_elites_prompt_formatting(self) -> None:
        summary = v6a.extract_hook_summary(CROSSOVER_META_PROGRAM_SOURCE, max_chars=600)
        self.assertTrue(summary.startswith("def select_next_repair_action("))
        self.assertLessEqual(len(summary), 600)
        self.assertNotIn('"""Closed-loop tree search', summary)
        self.assertIn("attempts_history", summary)

        # Fallback for legacy M_0..M_3 without select_next_repair_action
        legacy_summary = v6a.extract_hook_summary(mrc.DEFAULT_META_PROGRAM_SOURCE, max_chars=240)
        self.assertTrue(legacy_summary.startswith("def build_repair_feedback("))
        self.assertLessEqual(len(legacy_summary), 240)
        self.assertEqual(v6a.extract_hook_summary("def broken(:", max_chars=200), "")
        self.assertEqual(v6a.extract_hook_summary(mrc.DEFAULT_META_PROGRAM_SOURCE, hook_name="nonexistent"), "")

        # Empty entries -> ""
        self.assertEqual(v6a.format_meta_archive_prompt_block([]), "")

        # Ranking check:
        #   - runtime_errors > 0 MUST be excluded from top best even with high wins
        #   - ep55 (1W:1L, net 0, wins=1) outranks 0W:0L (net 0, wins=0)
        #   - ep57 (2W:0L, net +2) outranks ep55 (1W:1L, net 0)
        #   - ep56 (0W:2L) appears under DO NOT REPEAT THIS REGRESSION and NOT in top best
        crashed = _make_entry(
            epoch_id="ep_crash",
            sha="0" * 64,
            meta_wins=9,
            meta_losses=0,
            cand_recovered=11,
            runtime_errors=2,
            hook_summary="CRASHED_HOOK_SHOULD_NOT_BE_TOP",
        )
        ep55 = _make_entry(
            epoch_id="ep55",
            sha="1" * 64,
            meta_wins=1,
            meta_losses=1,
            cand_recovered=6,
            parent_recovered=6,
            hook_summary="EP55_TREE_SEARCH_EXCERPT",
        )
        ep56 = _make_entry(
            epoch_id="ep56",
            sha="2" * 64,
            meta_wins=0,
            meta_losses=2,
            cand_recovered=2,
            parent_recovered=4,
            hook_summary="EP56_BAD_REGRESSION_EXCERPT",
        )
        ep54_tie = _make_entry(
            epoch_id="ep54",
            sha="3" * 64,
            meta_wins=0,
            meta_losses=0,
            cand_recovered=4,
            parent_recovered=4,
            hook_summary="EP54_NEUTRAL_TIE_EXCERPT",
        )
        ep57 = _make_entry(
            epoch_id="ep57",
            sha="4" * 64,
            meta_wins=2,
            meta_losses=0,
            cand_recovered=8,
            parent_recovered=6,
            verdict="PROMOTE_META",
            hook_summary="EP57_CROSSOVER_EXCERPT",
        )

        block = v6a.format_meta_archive_prompt_block(
            [crashed, ep54_tie, ep56, ep55, ep57],
            max_best=2,
            max_worst=1,
        )
        self.assertIn("EP57_CROSSOVER_EXCERPT", block)
        self.assertIn("EP55_TREE_SEARCH_EXCERPT", block)
        self.assertNotIn("EP54_NEUTRAL_TIE_EXCERPT", block)
        self.assertNotIn("CRASHED_HOOK_SHOULD_NOT_BE_TOP", block)
        self.assertLess(block.index("EP57_CROSSOVER_EXCERPT"), block.index("EP55_TREE_SEARCH_EXCERPT"))
        self.assertIn("DO NOT REPEAT THIS REGRESSION", block)
        self.assertIn("EP56_BAD_REGRESSION_EXCERPT", block)
        self.assertIn("ep56", block)
        self.assertIn("0W:2L", block)


class TestV6CrossoverAndNssaVisibility(unittest.TestCase):
    def test_crossover_drafts_mode_second_anchor_and_case_bitmask_sanitization(self) -> None:
        self.assertEqual(
            mrc.ALLOWED_REPAIR_ACTION_MODES,
            frozenset(
                {
                    "patch_last",
                    "patch_best",
                    "rewrite_from_spec",
                    "verify_and_fix_case",
                    "crossover_drafts",
                }
            ),
        )

        # Fallback path (no 7th hook) returns second_anchor_idx == -1
        sb_def = mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)
        fb = sb_def.select_next_repair_action("Spec", [], budget_left=3)
        self.assertEqual(fb["anchor_idx"], -1)
        self.assertEqual(fb["second_anchor_idx"], -1)
        self.assertFalse(fb["custom_action"])

        # Real crossover hook passes AST, self-test battery, and selects complementary drafts!
        audit = mrc.validate_meta_program_ast(CROSSOVER_META_PROGRAM_SOURCE)
        self.assertTrue(audit.ok, msg=audit.detail)
        sb = mrc.MetaProgramSandbox(CROSSOVER_META_PROGRAM_SOURCE)
        smoke = sb.run_self_test_battery()
        self.assertTrue(smoke["ok"])
        self.assertTrue(smoke["smoke_has_custom_action_selector"])
        self.assertIn("second_anchor_idx", smoke["smoke_next_repair_action"])

        complementary_hist = [
            {
                "turn": 0,
                "code": "pub fn f(x: u64) -> i64 { /* passes cases 0,1,4,5 */ 1 }",
                "error": "E_EVAL_WRONG_RETURN: case 2 expected 19 got 17",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 4,
                "cases_total": 6,
                "case_results": [True, True, False, False, True, True],
                "failing_cases": [
                    {"case_idx": 2, "detail": "expected 19 got 17", "hidden_secret": "STRIP_ME"},
                    {"case_idx": 3, "detail": "expected 41 got 39"},
                ],
                "extra_secret": "MUST_STRIP",
            },
            {
                "turn": 1,
                "code": "pub fn f(x: u64) -> i64 { /* passes cases 2,3 */ 2 }",
                "error": "E_EVAL_WRONG_RETURN: case 0 expected 7 got 0",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 2,
                "cases_total": 6,
                "case_results": [False, False, True, True, False, False],
                "failing_cases": [
                    {"case_idx": 0, "detail": "expected 7 got 0"},
                    {"case_idx": 1, "detail": "expected 9 got 0"},
                ],
            },
        ]
        act = sb.select_next_repair_action("Spec", complementary_hist, budget_left=3)
        self.assertEqual(act["mode"], "crossover_drafts")
        self.assertEqual(act["anchor_idx"], 0)
        self.assertEqual(act["second_anchor_idx"], 1)
        self.assertAlmostEqual(act["temperature"], 0.25)
        self.assertTrue(act["custom_action"])

    def test_second_anchor_idx_fail_closed_validation(self) -> None:
        hist = [
            {
                "turn": 0,
                "code": "pub fn f() -> i64 { 0 }",
                "error": "E_EVAL_WRONG_RETURN",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 2,
                "cases_total": 6,
                "case_results": [True, True, False, False, False, False],
                "failing_cases": [{"case_idx": 2, "detail": "mismatch"}],
            }
        ]

        # Valid: omitted -> -1, None -> -1, -1 -> -1, 0 -> 0
        for expr, expected in (
            ("{'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': 0, 'feedback': 'ok'}", -1),
            ("{'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': 0, 'second_anchor_idx': None, 'feedback': 'ok'}", -1),
            ("{'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': 0, 'second_anchor_idx': -1, 'feedback': 'ok'}", -1),
            ("{'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': 0, 'second_anchor_idx': 0, 'feedback': 'ok'}", 0),
        ):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + f"\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n    return {expr}\n"
            )
            res = mrc.MetaProgramSandbox(src).select_next_repair_action("Spec", hist, budget_left=2)
            self.assertEqual(res["second_anchor_idx"], expected)

        # Invalid: out-of-range, < -1, bool, float, str -> E_META_CONTRACT
        for bad_expr in ("1", "4", "-2", "True", "False", "0.5", "'0'"):
            src = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
                + f"    return {{'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': 0, 'second_anchor_idx': {bad_expr}, 'feedback': 'fix'}}\n"
            )
            with self.assertRaises(mrc.MetaRsiError) as ctx:
                mrc.MetaProgramSandbox(src).select_next_repair_action("Spec", hist, budget_left=2)
            self.assertEqual(ctx.exception.code, "E_META_CONTRACT")

        # second_anchor_idx=0 on empty history -> E_META_CONTRACT
        src_empty = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef select_next_repair_action(task_prompt, attempts_history, budget_left):\n"
            + "    return {'mode': 'crossover_drafts', 'temperature': 0.2, 'anchor_idx': -1, 'second_anchor_idx': 0, 'feedback': 'fix'}\n"
        )
        with self.assertRaises(mrc.MetaRsiError) as ctx_e:
            mrc.MetaProgramSandbox(src_empty).select_next_repair_action("Spec", [], budget_left=2)
        self.assertEqual(ctx_e.exception.code, "E_META_CONTRACT")

    def test_case_results_and_failing_cases_deep_copy_and_bounds(self) -> None:
        inspector_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + '''
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    att = attempts_history[0]
    cr = att["case_results"]
    fc = att["failing_cases"]
    secret_in_att = "extra_secret" in att
    secret_in_fc = "hidden_secret" in fc[0] if fc else False
    # Mutate nested lists/dicts to verify caller isolation
    cr.append(False)
    cr[0] = False
    if fc:
        fc[0]["detail"] = "MUTATED"
        fc.append({"case_idx": 99, "detail": "EXTRA"})
    return {
        "mode": "patch_last",
        "temperature": 0.3,
        "anchor_idx": 0,
        "second_anchor_idx": -1,
        "feedback": (
            "cr_len=" + str(len(cr) - 1)
            + ";fc_len=" + str(len(fc) - 1)
            + ";fc0_len=" + str(len(str(attempts_history[0]["failing_cases"][0]["detail"])))
            + ";s_att=" + str(secret_in_att)
            + ";s_fc=" + str(secret_in_fc)
        ),
    }
'''
        )
        # Also verify detail truncation <= 160 before mutation using a clean reader
        reader_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + '''
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    att = attempts_history[0]
    cr = att["case_results"]
    fc = att["failing_cases"]
    return {
        "mode": "patch_last",
        "temperature": 0.3,
        "anchor_idx": 0,
        "feedback": (
            "cr_len=" + str(len(cr))
            + ";all_bool=" + str(all(isinstance(x, bool) for x in cr))
            + ";fc_len=" + str(len(fc))
            + ";d0_len=" + str(len(fc[0]["detail"]))
            + ";s_att=" + str("extra_secret" in att)
            + ";s_fc=" + str("hidden_secret" in fc[0])
        ),
    }
'''
        )
        caller_cr = [1, 0] * 25  # 50 items -> capped to 32 bools
        caller_fc = [
            {"case_idx": i, "detail": "D" * 300, "hidden_secret": "NOPE"}
            for i in range(6)
        ]  # 6 items -> capped to 4, detail capped to 160
        caller_hist = [
            {
                "turn": 0,
                "code": "pub fn f() -> i64 { 0 }",
                "error": "E_EVAL_WRONG_RETURN",
                "error_code": "E_EVAL_WRONG_RETURN",
                "cases_passed": 2,
                "cases_total": 6,
                "case_results": caller_cr,
                "failing_cases": caller_fc,
                "extra_secret": "SECRET",
            }
        ]
        res_r = mrc.MetaProgramSandbox(reader_src).select_next_repair_action("Spec", caller_hist, budget_left=2)
        self.assertEqual(
            res_r["feedback"],
            "cr_len=32;all_bool=True;fc_len=4;d0_len=160;s_att=False;s_fc=False",
        )
        mrc.MetaProgramSandbox(inspector_src).select_next_repair_action("Spec", caller_hist, budget_left=2)
        # Caller data must remain completely untouched
        self.assertEqual(len(caller_cr), 50)
        self.assertEqual(caller_cr[0], 1)
        self.assertEqual(len(caller_fc), 6)
        self.assertEqual(len(caller_fc[0]["detail"]), 300)

    def test_self_test_battery_supplies_realistic_case_results_and_failing_cases(self) -> None:
        # Hook that explicitly asserts smoke_hist_multi[0] carries `[True, True, False, False, True, True]`
        # and non-empty `failing_cases`!
        verifying_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + '''
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    if len(attempts_history) == 2 and attempts_history[0]["cases_passed"] == 4:
        cr = attempts_history[0]["case_results"]
        fc = attempts_history[0]["failing_cases"]
        if cr == [True, True, False, False, True, True] and len(fc) >= 1:
            return {
                "mode": "patch_best",
                "temperature": 0.25,
                "anchor_idx": 0,
                "second_anchor_idx": -1,
                "feedback": "VERIFIED_SMOKE_BITMASK",
            }
        return {
            "mode": "patch_last",
            "temperature": 0.5,
            "anchor_idx": -1,
            "feedback": "MISSING_SMOKE_BITMASK",
        }
    return {
        "mode": "patch_last",
        "temperature": 0.35,
        "anchor_idx": -1,
        "feedback": "ok",
    }
'''
        )
        smoke = mrc.MetaProgramSandbox(verifying_src).run_self_test_battery()
        self.assertTrue(smoke["ok"])
        self.assertEqual(smoke["smoke_next_repair_action"]["feedback"], "VERIFIED_SMOKE_BITMASK")

    def test_build_meta_mutation_prompt_archive_injection_and_crossover_docs(self) -> None:
        arch_entries = [
            _make_entry(
                epoch_id="ep55",
                sha="a" * 64,
                meta_wins=1,
                meta_losses=1,
                cand_recovered=5,
                parent_recovered=5,
                hook_summary="EP55_ARCHIVE_MARKER",
            ),
            _make_entry(
                epoch_id="ep56",
                sha="b" * 64,
                meta_wins=0,
                meta_losses=2,
                cand_recovered=2,
                parent_recovered=4,
                hook_summary="EP56_REGRESSION_MARKER",
            ),
        ]
        arch_block = v6a.format_meta_archive_prompt_block(arch_entries)

        prompt_no_arch = mrc.build_meta_mutation_prompt(
            parent_source=mrc.DEFAULT_META_PROGRAM_SOURCE,
            dev_diagnostics={"dominant_error": "E_EVAL_WRONG_RETURN"},
        )
        for tok in ("crossover_drafts", "second_anchor_idx", "case_results", "failing_cases"):
            self.assertIn(tok, prompt_no_arch)
        self.assertNotIn("EP55_ARCHIVE_MARKER", prompt_no_arch)

        prompt_with_arch = mrc.build_meta_mutation_prompt(
            parent_source=mrc.DEFAULT_META_PROGRAM_SOURCE,
            dev_diagnostics={"dominant_error": "E_EVAL_WRONG_RETURN"},
            meta_archive_block=arch_block,
        )
        self.assertIn("EP55_ARCHIVE_MARKER", prompt_with_arch)
        self.assertIn("DO NOT REPEAT THIS REGRESSION", prompt_with_arch)
        self.assertLess(
            prompt_with_arch.index("EP55_ARCHIVE_MARKER"),
            prompt_with_arch.index("Current Parent `MetaImproverProgram` (`M_t`):"),
        )

    def test_build_kernel_repair_prompt_nssa_ir_visibility_and_caps(self) -> None:
        # Backward-compatible default (no NSSA kwargs)
        base_prompt = mrc.build_kernel_repair_prompt(
            target_kernel_name="skill_router_dot",
            baseline_source="pub fn rsi_skill_router_dot() -> i64 { 0 }",
            prev_candidate_source="pub fn rsi_skill_router_dot() -> i64 { 1 }",
            evolve_verdict="RetainEquivalent: nssa_stmt_count=39 == 39",
            turn_idx=1,
        )
        self.assertNotIn("```nssa", base_prompt)

        inc_ir = "\n".join(f"  %t{i} = copy %v{i} ; stmt {i}" for i in range(200))
        cand_ir = "\n".join(f"  %c{i} = copy %u{i} ; cand stmt {i}" for i in range(200))
        ir_prompt = mrc.build_kernel_repair_prompt(
            target_kernel_name="skill_router_dot",
            baseline_source="pub fn rsi_skill_router_dot() -> i64 { 0 }",
            prev_candidate_source="pub fn rsi_skill_router_dot() -> i64 { 1 }",
            evolve_verdict="RetainEquivalent: nssa_stmt_count=39 == 39",
            turn_idx=2,
            incumbent_nssa_ir=inc_ir,
            candidate_nssa_ir=cand_ir,
            nssa_ir_stats={"stmt_count": 39, "copy_count": 11, "branch_count": 3},
        )
        self.assertIn("stmt_count=39", ir_prompt)
        self.assertIn("copy_count=11", ir_prompt)
        self.assertIn("%tmp = copy", ir_prompt)

        nssa_blocks = re.findall(r"```nssa\n.*?```", ir_prompt, flags=re.S)
        self.assertEqual(len(nssa_blocks), 2)
        self.assertLessEqual(len(nssa_blocks[0]), 2400)
        self.assertLessEqual(len(nssa_blocks[1]), 1800)
        self.assertIn("%t0 = copy %v0", nssa_blocks[0])
        self.assertIn("%c0 = copy %u0", nssa_blocks[1])


if __name__ == "__main__":
    unittest.main()
