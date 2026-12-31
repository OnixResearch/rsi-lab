"""Unit & live integration tests for 100x RSI + Meta-RSI v6 (Pillar F4 & Pillar F5).

Covers:
  1. Live `nca.transpile_rust_to_nssa_text` on a real Noble Rust-subset kernel confirming
     non-empty `.nssa` IR + exact `nssa_lines` / `copy_count` / `const_count` / `branch_count`,
     plus fail-graceful handling of missing binary / invalid syntax.
  2. `_probe_per_case_results` returning exact `[True, False, True, False]` bitmask and
     failing case details (capped at 4).
  3. `_run_scheduled_repair` `"crossover_drafts"` mode combining complementary Draft A
     `[T, T, F, F]` and Draft B `[F, F, T, T]` (both explicit `second_anchor_idx` and
     auto-complementary union selection) using the real `MetaProgramSandbox`.
  4. F5 NSSA IR visibility in `cmd_evolve_single_kernel` (transpiling incumbent once and
     candidate on `RejectComplexityRegression` / `RetainEquivalent`, strictly gated behind
     `RSI_100X_V6=1` or `RSI_KERNEL_IR_VISIBILITY=1`).
  5. Cross-Epoch MAP-Elites Meta Archive (`meta_archive.json`) write in `cmd_eval_and_gate_meta`
     (`meta_archive_entries_count` in `meta_eval_receipt.json`) and prompt injection in
     `cmd_propose_meta_mutation`.
  6. `RSI_100X_V6=0` strict preservation of `v5` behavior, zero per-case probing, zero archive
     reads/writes, and 100% bit-identical `M_3` `.ca_meta_step_cache` keys.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ca_step_cache as csc  # noqa: E402
import meta_rsi_core as mrc  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_meta_stage as oems  # noqa: E402
import v6_meta_archive as v6ma  # noqa: E402


def _make_task(task_id: str = "dev_v6_t0", fn_name: str = "noble_v6_fn", n_cases: int = 4) -> oems._DevFrontierMetaTask:
    return oems._DevFrontierMetaTask(
        {
            "task_id": task_id,
            "fn_name": fn_name,
            "require_ct": False,
            "require_pre_count": 1,
            "prompt": f"SPEC: Implement `{fn_name}(x: u64) -> i64` accurately.",
            "hidden_cases": [{"args": [i], "expected": i * 10 + 1} for i in range(n_cases)],
        }
    )


def _make_champion_state(tdir: Path, *, meta_generation: int = 3) -> Path:
    rpath = tdir / "router.json"
    rpath.write_text('{"k": 2}\n', encoding="utf-8")
    st_path = tdir / "champion_state.json"
    oel.ChampionState(
        generation=2,
        epoch_id="epoch_test_v6",
        parent_state_sha256=None,
        base_model_id="test-model",
        router_path=str(rpath),
        router_sha256=oel.sha256_file(rpath),
        router_k=2,
        adapter_registry=(),
        anchor_suites=(),
        exposed_spec_manifests=(),
        lockbox_epoch_next=0,
        policy_genome=oel.PolicyGenome(),
        history=(),
        meta_generation=meta_generation,
        meta_program_blake3=None,
    ).save(st_path)
    return st_path


class TestV6MetaStageAndIrKernels(unittest.TestCase):
    def test_transpile_rust_to_nssa_text_live_and_graceful_errors(self) -> None:
        live_nb = shutil.which("noble-rust-to-nssa")
        if not live_nb:
            local_nb = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"
            if local_nb.is_file():
                live_nb = str(local_nb)
        if not live_nb:
            self.skipTest("noble-rust-to-nssa binary not installed")

        kernel_src = oems.load_canonical_kernel_source("skill_router_dot")
        assert kernel_src is not None
        nssa_text, stats = nca.transpile_rust_to_nssa_text(kernel_src, noble_bin=live_nb)
        self.assertIsNotNone(nssa_text, msg=stats)
        assert nssa_text is not None
        self.assertTrue(stats.get("ok"), msg=stats)
        self.assertIn("fn rsi_skill_router_dot", nssa_text)
        lines = nssa_text.splitlines()
        self.assertEqual(stats["nssa_lines"], len(lines))
        expected_copies = sum(1 for ln in lines if " = copy " in ln)
        expected_consts = sum(1 for ln in lines if " = const " in ln)
        self.assertGreater(expected_copies, 0)
        self.assertGreater(expected_consts, 0)
        self.assertEqual(stats["copy_count"], expected_copies)
        self.assertEqual(stats["const_count"], expected_consts)
        self.assertEqual(stats["branch_count"], 3)
        self.assertIn("rsi_skill_router_dot", stats["stderr_summary"])

        # Missing binary fails gracefully (never raises)
        bad_txt, bad_stats = nca.transpile_rust_to_nssa_text(kernel_src, noble_bin="/nonexistent/noble-rust-to-nssa")
        self.assertIsNone(bad_txt)
        self.assertFalse(bad_stats.get("ok"))
        self.assertIn("error", bad_stats)

        # Invalid Rust syntax fails gracefully (never raises)
        err_txt, err_stats = nca.transpile_rust_to_nssa_text("pub fn broken( {", noble_bin=live_nb)
        self.assertIsNone(err_txt)
        self.assertFalse(err_stats.get("ok"))
        self.assertIn("error", err_stats)

    def test_probe_per_case_results_returns_exact_bitmask_and_capped_failures(self) -> None:
        task = _make_task(n_cases=6)

        class _PerCaseStream:
            def __init__(self) -> None:
                self.seen_arg0: list[int] = []

            def eval_one(self, req: dict[str, object]) -> dict[str, object]:
                cases = req.get("cases")
                assert isinstance(cases, list) and len(cases) == 1
                arg0 = int(cases[0]["args"][0])
                self.seen_arg0.append(arg0)
                if arg0 in (0, 2):
                    return {"ok": True, "cases_passed": 1, "cases_total": 1}
                return {
                    "ok": False,
                    "cases_passed": 0,
                    "cases_total": 1,
                    "error_code": "E_EVAL_WRONG_RETURN",
                    "first_failure": f"case {arg0}: expected {arg0 * 10 + 1}, got 0",
                }

        stream = _PerCaseStream()
        mask4, fails4 = oems._probe_per_case_results(
            task,
            "```rust\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```",
            noble_bin="/nonexistent",
            stream_client=stream,
            max_cases=4,
        )
        self.assertEqual(mask4, [True, False, True, False])
        self.assertEqual(stream.seen_arg0, [0, 1, 2, 3])
        self.assertEqual([f["case_idx"] for f in fails4], [1, 3])
        self.assertIn("E_EVAL_WRONG_RETURN", fails4[0]["detail"])
        self.assertIn("case 1", fails4[0]["detail"])
        self.assertIn("case 3", fails4[1]["detail"])

        # Verify failing_cases is capped at 4 even when 5 cases fail
        task8 = _make_task(n_cases=7)

        class _AllFailStream:
            def eval_one(self, req: dict[str, object]) -> dict[str, object]:
                arg0 = int(req["cases"][0]["args"][0])
                return {
                    "ok": False,
                    "cases_passed": 0,
                    "cases_total": 1,
                    "error_code": "E_EVAL_WRONG_RETURN",
                    "first_failure": f"fail_{arg0}",
                }

        mask7, fails7 = oems._probe_per_case_results(
            task8,
            "```rust\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```",
            noble_bin="/nonexistent",
            stream_client=_AllFailStream(),
            max_cases=7,
        )
        self.assertEqual(mask7, [False] * 7)
        self.assertEqual(len(fails7), 4)
        self.assertEqual([f["case_idx"] for f in fails7], [0, 1, 2, 3])

    def test_crossover_drafts_combines_complementary_bitmasks_with_real_sandbox(self) -> None:
        task = _make_task(n_cases=4)
        prompt = task.format_prompt()
        v6_prog = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + """
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    if len(attempts_history) == 1:
        return {
            "mode": "verify_and_fix_case",
            "temperature": 0.25,
            "anchor_idx": 0,
            "feedback": "TURN1_EXPLORE_COMPLEMENTARY_DRAFT",
        }
    a_idx = 0
    b_idx = -1
    cr0 = attempts_history[0].get("case_results", [])
    for idx in range(1, len(attempts_history)):
        cri = attempts_history[idx].get("case_results", [])
        if cr0 and cri:
            for k in range(min(len(cr0), len(cri))):
                if cri[k] and not cr0[k]:
                    b_idx = idx
    return {
        "mode": "crossover_drafts",
        "temperature": 0.2,
        "anchor_idx": a_idx,
        "second_anchor_idx": b_idx,
        "feedback": "COMBINE_DRAFT_A_AND_DRAFT_B",
    }
"""
        )
        sb = mrc.MetaProgramSandbox(v6_prog)
        seen_prompts: list[str] = []

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            if len(seen_prompts) == 1:
                return SimpleNamespace(text="```rust\n// DRAFT_B_FFPP\npub fn noble_v6_fn(x: u64) -> i64 { 2 }\n```")
            return SimpleNamespace(text="```rust\n// UNIFIED_PPPP\npub fn noble_v6_fn(x: u64) -> i64 { 4 }\n```")

        def _fake_eval_detailed(t_obj: object, raw_text: str, **_kw: object) -> tuple[bool, str, int, int]:
            cases = list(t_obj.noble_spec.cases_json)
            if "UNIFIED_PPPP" in raw_text:
                return True, "OK", len(cases), len(cases)
            if len(cases) == 1:
                arg0 = int(cases[0]["args"][0])
                if "DRAFT_A_PPFF" in raw_text:
                    ok = arg0 in (0, 1)
                elif "DRAFT_B_FFPP" in raw_text:
                    ok = arg0 in (2, 3)
                else:
                    ok = False
                return (
                    (True, "OK", 1, 1)
                    if ok
                    else (False, f"E_EVAL_WRONG_RETURN: case {arg0} mismatch", 0, 1)
                )
            if "DRAFT_A_PPFF" in raw_text:
                return False, "E_EVAL_WRONG_RETURN: case 2 mismatch", 2, 4
            if "DRAFT_B_FFPP" in raw_text:
                return False, "E_EVAL_WRONG_RETURN: case 0 mismatch", 2, 4
            return False, "E_FAIL", 0, 4

        with (
            mock.patch.dict(os.environ, {"RSI_100X_V6": "1"}, clear=False),
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval_detailed),
        ):
            solved = oems._run_scheduled_repair(
                sb=sb,
                task=task,
                prompt=prompt,
                g0_text="```rust\n// DRAFT_A_PPFF\npub fn noble_v6_fn(x: u64) -> i64 { 1 }\n```",
                err0="E_EVAL_WRONG_RETURN: cases_passed=2/4 case 2 mismatch",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=500,
                budget_calls=3,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )

        self.assertTrue(solved)
        self.assertEqual(len(seen_prompts), 2)
        # Turn 2 prompt must be a crossover combining Draft A [PPFF] and Draft B [FFPP]
        crossover_p = seen_prompts[1]
        self.assertIn("CROSSOVER SYNTHESIS", crossover_p)
        self.assertIn("DRAFT_A_PPFF", crossover_p)
        self.assertIn("DRAFT_B_FFPP", crossover_p)
        self.assertIn("[PPFF]", crossover_p)
        self.assertIn("[FFPP]", crossover_p)
        self.assertIn("COMBINE_DRAFT_A_AND_DRAFT_B", crossover_p)

    def test_crossover_drafts_auto_selects_complementary_anchor_b_when_second_anchor_unset(self) -> None:
        task = _make_task(n_cases=4)
        prompt = task.format_prompt()
        seen_prompts: list[str] = []

        class _AutoSecondSandbox:
            def has_hook(self, name: str) -> bool:
                return name == "select_next_repair_action"

            def select_next_repair_action(
                self,
                _task_prompt: str,
                attempts_history: list[dict[str, object]],
                _remaining: int,
                *,
                default_temp: float = 0.0,
            ) -> dict[str, object]:
                if len(attempts_history) == 1:
                    return {"mode": "patch_last", "temperature": 0.1, "anchor_idx": 0, "feedback": "TRY_SAME"}
                if len(attempts_history) == 2:
                    return {"mode": "patch_last", "temperature": 0.2, "anchor_idx": 0, "feedback": "TRY_COMP"}
                # Omit explicit second_anchor_idx (-1) so harness picks highest union_cnt!
                return {
                    "mode": "crossover_drafts",
                    "temperature": 0.2,
                    "anchor_idx": 0,
                    "second_anchor_idx": -1,
                    "feedback": "AUTO_COMPLEMENTARY_FB",
                }

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            if len(seen_prompts) == 1:
                # Same bitmask as Turn 0 ([T, T, F, F]) -> union=2
                return SimpleNamespace(text="```rust\n// DRAFT_DUP_PPFF\npub fn noble_v6_fn(x: u64) -> i64 { 1 }\n```")
            if len(seen_prompts) == 2:
                # Complementary bitmask ([F, F, T, T]) -> union=4!
                return SimpleNamespace(text="```rust\n// DRAFT_COMP_FFPP\npub fn noble_v6_fn(x: u64) -> i64 { 2 }\n```")
            return SimpleNamespace(text="```rust\n// SOLVED_ALL\npub fn noble_v6_fn(x: u64) -> i64 { 4 }\n```")

        def _fake_eval_detailed(t_obj: object, raw_text: str, **_kw: object) -> tuple[bool, str, int, int]:
            cases = list(t_obj.noble_spec.cases_json)
            if "SOLVED_ALL" in raw_text:
                return True, "OK", len(cases), len(cases)
            if len(cases) == 1:
                arg0 = int(cases[0]["args"][0])
                if "DRAFT_COMP_FFPP" in raw_text:
                    ok = arg0 in (2, 3)
                else:
                    ok = arg0 in (0, 1)
                return (True, "OK", 1, 1) if ok else (False, f"E_EVAL_WRONG_RETURN: case {arg0}", 0, 1)
            return False, "E_EVAL_WRONG_RETURN: partial", 2, 4

        with (
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval_detailed),
        ):
            solved = oems._run_scheduled_repair(
                sb=_AutoSecondSandbox(),  # type: ignore[arg-type]
                task=task,
                prompt=prompt,
                g0_text="```rust\n// DRAFT_0_PPFF\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```",
                err0="E_EVAL_WRONG_RETURN: cases_passed=2/4 partial",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=600,
                budget_calls=3,
                turn1_temp=0.0,
                turn2_temp=0.35,
                enable_per_case_probe=True,
            )

        self.assertTrue(solved)
        self.assertEqual(len(seen_prompts), 3)
        self.assertIn("DRAFT_0_PPFF", seen_prompts[2])
        self.assertIn("DRAFT_COMP_FFPP", seen_prompts[2])
        self.assertNotIn("DRAFT_DUP_PPFF", seen_prompts[2])
        self.assertIn("[PPFF]", seen_prompts[2])
        self.assertIn("[FFPP]", seen_prompts[2])

    def test_evolve_single_kernel_f5_nssa_ir_visibility_and_v6_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6-kernel-ir-") as td:
            tdir = Path(td)
            st_path = _make_champion_state(tdir)
            ws_v6 = tdir / "ws_v6"
            ws_v6.mkdir()
            ca_sd = tdir / "ca_store"

            seen_prompts_v6: list[str] = []
            transpile_calls: list[str] = []

            def _fake_transpile(src: str, **_kw: object) -> tuple[str, dict[str, object]]:
                transpile_calls.append(src)
                if "CAND_TURN1" in src:
                    return (
                        "fn rsi_skill_router_dot() {\n  %x = copy %y\n}\n",
                        {"ok": True, "nssa_lines": 3, "copy_count": 1, "const_count": 0, "branch_count": 0, "stderr_summary": "ok"},
                    )
                return (
                    "fn rsi_skill_router_dot() {\n  %a = const 1\n  %b = copy %a\n  %c = copy %b\n}\n",
                    {"ok": True, "nssa_lines": 5, "copy_count": 2, "const_count": 1, "branch_count": 0, "stderr_summary": "ok"},
                )

            def _fake_vllm(_ep: str, _mid: str, p: str, **_kw: object) -> object:
                seen_prompts_v6.append(p)
                if len(seen_prompts_v6) == 1:
                    return SimpleNamespace(text="```rust\n// CAND_TURN1\npub fn rsi_skill_router_dot() -> i64 { 1 }\n```")
                return SimpleNamespace(text="```rust\n// CAND_TURN2_ADMITTED\npub fn rsi_skill_router_dot() -> i64 { 2 }\n```")

            def _fake_dry(_kid: str, rs: str, **_kw: object) -> dict[str, object]:
                if "CAND_TURN1" in rs:
                    return {
                        "admitted": False,
                        "status": "rejected",
                        "verdict": "RejectComplexityRegression: stmts 40 > 39",
                        "candidate_stmts": 40,
                        "candidate_text_len": 120,
                    }
                return {"admitted": True, "status": "admitted", "verdict": "ADMITTED"}

            with (
                mock.patch.dict(os.environ, {"RSI_100X_V6": "1"}, clear=False),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value="/fake/rsi-noble-ca"),
                mock.patch.object(oems.nca, "transpile_rust_to_nssa_text", side_effect=_fake_transpile),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
                mock.patch.object(oems, "_dry_check_kernel_evolution", side_effect=_fake_dry),
            ):
                os.environ.pop("RSI_KERNEL_IR_VISIBILITY", None)
                rc = oems.main(
                    [
                        "evolve-single-kernel",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws_v6),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--target-kernel",
                        "skill_router_dot",
                        "--kernel-repair-turns",
                        "3",
                        "--ca-state-dir",
                        str(ca_sd),
                    ]
                )
            self.assertEqual(rc, 0)
            # Incumbent transpiled ONCE before loop + Turn 1 candidate transpiled on RejectComplexityRegression!
            self.assertEqual(len(transpile_calls), 2)
            self.assertEqual(len(seen_prompts_v6), 2)
            self.assertIn("%b = copy %a", seen_prompts_v6[0])
            self.assertNotIn("%x = copy %y", seen_prompts_v6[0])
            self.assertIn("%b = copy %a", seen_prompts_v6[1])
            self.assertIn("%x = copy %y", seen_prompts_v6[1])
            self.assertIn("candidate_copies=1", seen_prompts_v6[1])
            self.assertIn("incumbent_copies=2", seen_prompts_v6[1])

            # Under RSI_100X_V6=0, transpile_rust_to_nssa_text MUST NOT be called!
            ws_v5 = tdir / "ws_v5"
            ws_v5.mkdir()
            seen_prompts_v5: list[str] = []

            def _fake_vllm_v5(_ep: str, _mid: str, p: str, **_kw: object) -> object:
                seen_prompts_v5.append(p)
                return SimpleNamespace(text="```rust\n// CAND_V5_ADMITTED\npub fn rsi_skill_router_dot() -> i64 { 2 }\n```")

            with (
                mock.patch.dict(os.environ, {"RSI_100X_V6": "0", "RSI_100X_V5": "1"}, clear=False),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value="/fake/rsi-noble-ca"),
                mock.patch.object(
                    oems.nca,
                    "transpile_rust_to_nssa_text",
                    side_effect=AssertionError("Must not transpile NSSA IR when RSI_100X_V6=0"),
                ),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm_v5),
                mock.patch.object(
                    oems,
                    "_dry_check_kernel_evolution",
                    return_value={"admitted": True, "status": "admitted", "verdict": "ADMITTED"},
                ),
            ):
                os.environ.pop("RSI_KERNEL_IR_VISIBILITY", None)
                rc5 = oems.main(
                    [
                        "evolve-single-kernel",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws_v5),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--target-kernel",
                        "skill_router_dot",
                        "--kernel-repair-turns",
                        "2",
                        "--ca-state-dir",
                        str(ca_sd),
                    ]
                )
            self.assertEqual(rc5, 0)
            self.assertEqual(len(seen_prompts_v5), 1)
            self.assertNotIn("```nssa", seen_prompts_v5[0])

    def test_cross_epoch_meta_archive_roundtrip_under_v6_and_off_under_v5(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6-meta-archive-") as td:
            tdir = Path(td)
            st_path = _make_champion_state(tdir, meta_generation=3)
            ca_sd = tdir / "ca_store"

            ws1 = tdir / "meta_epoch_060"
            ws1.mkdir()
            parent_src = mrc.DEFAULT_META_PROGRAM_SOURCE.strip() + "\n"
            cand_src = (
                parent_src
                + """
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    return {
        "mode": "patch_best",
        "temperature": 0.15,
        "anchor_idx": 0,
        "feedback": "ARCHIVE_MARKER_HOOK_V6",
    }
"""
            )
            (ws1 / "meta_parent.py").write_text(parent_src, encoding="utf-8")
            (ws1 / "meta_candidate.py").write_text(cand_src, encoding="utf-8")
            (ws1 / "meta_mutation_proposal.json").write_text(
                json.dumps({"candidate_valid": True, "target_kernel": None}),
                encoding="utf-8",
            )

            t_list = [_make_task(f"dev_arch_{i}") for i in range(2)]

            def _fake_vllm_t0(_ep: str, _mid: str, _p: str, **_kw: object) -> object:
                return SimpleNamespace(text="```rust\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```")

            def _fake_repair(*, sb: mrc.MetaProgramSandbox, **_kw: object) -> bool:
                return sb.has_hook("select_next_repair_action")

            with (
                mock.patch.dict(
                    os.environ,
                    {"RSI_100X_V6": "1", "RSI_META_CA_CACHE": "0", "RSI_META_HARD_MISS_BENCH": "1"},
                    clear=False,
                ),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value=None),
                mock.patch.object(oems, "_build_dev_hard_miss_meta_tasks", return_value=(t_list, {"source": "mock"})),
                mock.patch.object(oems.sss, "reset_vllm_prefix_cache", return_value=None),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm_t0),
                mock.patch.object(
                    oems,
                    "_eval_noble_task_code_detailed",
                    return_value=(False, "E_EVAL_WRONG_RETURN: miss", 0, 4),
                ),
                mock.patch.object(oems, "_run_scheduled_repair", side_effect=_fake_repair),
            ):
                rc_eval = oems.main(
                    [
                        "eval-and-gate-meta",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws1),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--meta-val-tasks",
                        "2",
                        "--min-net-gain",
                        "2",
                    ]
                )
            self.assertEqual(rc_eval, 0)
            rcpt = json.loads((ws1 / "meta_eval_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(rcpt.get("meta_wins"), 2)
            self.assertEqual(rcpt.get("meta_losses"), 0)
            self.assertEqual(rcpt.get("meta_archive_entries_count"), 1)

            archive_path = tdir / "meta_archive.json"
            self.assertTrue(archive_path.is_file())
            loaded = v6ma.load_meta_archive(archive_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].epoch_id, "meta_epoch_060")
            self.assertEqual(loaded[0].meta_wins, 2)
            self.assertEqual(loaded[0].meta_losses, 0)
            self.assertTrue(loaded[0].has_select_next)
            self.assertIn("ARCHIVE_MARKER_HOOK_V6", loaded[0].hook_summary)

            # Next epoch's `propose-meta-mutation` under RSI_100X_V6=1 injects the archive block into prompt!
            ws2 = tdir / "meta_epoch_061"
            ws2.mkdir()
            seen_prop_prompts: list[str] = []

            def _fake_prop_vllm(_ep: str, _mid: str, p: str, **_kw: object) -> object:
                seen_prop_prompts.append(p)
                return SimpleNamespace(text=f"```python\n{cand_src}\n```")

            with (
                mock.patch.dict(os.environ, {"RSI_100X_V6": "1", "RSI_100X_V5": "0"}, clear=False),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value=None),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_prop_vllm),
            ):
                os.environ.pop("RSI_PEER_ENDPOINT", None)
                rc_prop = oems.main(
                    [
                        "propose-meta-mutation",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws2),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--attempts",
                        "1",
                        "--meta-candidates",
                        "1",
                        "--target-kernel",
                        "",
                    ]
                )
            self.assertEqual(rc_prop, 0)
            self.assertEqual(len(seen_prop_prompts), 1)
            self.assertIn("MAP-Elites Meta Archive", seen_prop_prompts[0])
            self.assertIn("ARCHIVE_MARKER_HOOK_V6", seen_prop_prompts[0])

            # Under RSI_100X_V6=0, `propose-meta-mutation` MUST NOT inject `meta_archive.json`!
            ws3 = tdir / "meta_epoch_062"
            ws3.mkdir()
            seen_prop_v5: list[str] = []

            def _fake_prop_v5(_ep: str, _mid: str, p: str, **_kw: object) -> object:
                seen_prop_v5.append(p)
                return SimpleNamespace(text=f"```python\n{cand_src}\n```")

            with (
                mock.patch.dict(os.environ, {"RSI_100X_V6": "0", "RSI_100X_V5": "1"}, clear=False),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value=None),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_prop_v5),
            ):
                os.environ.pop("RSI_PEER_ENDPOINT", None)
                rc_prop_v5 = oems.main(
                    [
                        "propose-meta-mutation",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws3),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--attempts",
                        "1",
                        "--meta-candidates",
                        "1",
                        "--target-kernel",
                        "",
                    ]
                )
            self.assertEqual(rc_prop_v5, 0)
            self.assertEqual(len(seen_prop_v5), 1)
            self.assertNotIn("MAP-Elites Meta Archive", seen_prop_v5[0])
            self.assertNotIn("ARCHIVE_MARKER_HOOK_V6", seen_prop_v5[0])

    def test_v6_zero_preserves_v5_behavior_and_m3_ca_step_cache_bit_identity(self) -> None:
        # 1. RSI_100X_V6=1 cascades into `_is_meta_failure_targeted_enabled()`
        with mock.patch.dict(
            os.environ,
            {"RSI_100X_V3": "0", "RSI_100X_V4": "0", "RSI_100X_V5": "0", "RSI_100X_V6": "1"},
            clear=False,
        ):
            os.environ.pop("RSI_META_FAILURE_TARGETED", None)
            os.environ.pop("RSI_META_UNSOLVED_SCREEN", None)
            self.assertTrue(oems._is_meta_failure_targeted_enabled())

        # 2. RSI_100X_V6=0 does NOT run per-case probing even when select_next_repair_action is defined + E_EVAL_*
        task = _make_task(n_cases=4)
        prompt = task.format_prompt()
        seen_hist_keys: list[set[str]] = []

        class _V5OnlySandbox:
            def has_hook(self, name: str) -> bool:
                return name == "select_next_repair_action"

            def select_next_repair_action(
                self,
                _task_prompt: str,
                attempts_history: list[dict[str, object]],
                _remaining: int,
                *,
                default_temp: float = 0.0,
            ) -> dict[str, object]:
                seen_hist_keys.append(set(attempts_history[-1].keys()))
                return {"mode": "patch_best", "temperature": 0.0, "anchor_idx": 0, "feedback": "V5_FB"}

        with (
            mock.patch.dict(os.environ, {"RSI_100X_V6": "0", "RSI_100X_V5": "1"}, clear=False),
            mock.patch.object(
                oems,
                "_probe_per_case_results",
                side_effect=AssertionError("Per-case probe must NOT run when RSI_100X_V6=0"),
            ),
            mock.patch.object(
                oems.sss,
                "_vllm_generate",
                return_value=SimpleNamespace(text="```rust\npub fn noble_v6_fn(x: u64) -> i64 { 1 }\n```"),
            ),
            mock.patch.object(
                oems,
                "_eval_noble_task_code_detailed",
                return_value=(True, "OK", 4, 4),
            ),
        ):
            ok = oems._run_scheduled_repair(
                sb=_V5OnlySandbox(),  # type: ignore[arg-type]
                task=task,
                prompt=prompt,
                g0_text="```rust\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```",
                err0="E_EVAL_WRONG_RETURN: cases_passed=2/4 case 2 mismatch",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=700,
                budget_calls=2,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )
        self.assertTrue(ok)
        self.assertEqual(len(seen_hist_keys), 1)
        self.assertNotIn("case_results", seen_hist_keys[0])
        self.assertNotIn("failing_cases", seen_hist_keys[0])

        # 3. Legacy M_3 `.ca_meta_step_cache` keys (`t0_cache_key`, `t0_state_sha`, `p_cache_key`) are 100% bit-identical!
        with tempfile.TemporaryDirectory(prefix="v6-m3-cache-") as td:
            tdir = Path(td)
            st_path = _make_champion_state(tdir, meta_generation=3)
            ws = tdir / "meta_epoch_063"
            ws.mkdir()
            m3_src = mrc.DEFAULT_META_PROGRAM_SOURCE.strip() + "\n"
            cand_src = (
                m3_src
                + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
                + "    return [{'mode': 'patch', 'temperature': 0.1, 'feedback': 'CAND_FB'}]\n"
            )
            (ws / "meta_parent.py").write_text(m3_src, encoding="utf-8")
            (ws / "meta_candidate.py").write_text(cand_src, encoding="utf-8")
            (ws / "meta_mutation_proposal.json").write_text(
                json.dumps({"candidate_valid": True, "target_kernel": None}),
                encoding="utf-8",
            )
            cached_tasks = [_make_task("dev_m3_cache_0"), _make_task("dev_m3_cache_1")]
            verifier_digest = oems._noble_verifier_digest("/nonexistent")
            parent_digest = hashlib.sha256(m3_src.encode("utf-8")).hexdigest()
            g0_code_fenced = "```rust\npub fn noble_v6_fn(x: u64) -> i64 { 0 }\n```"
            err0 = "E_EVAL_WRONG_RETURN: miss"
            t0_state_sha = hashlib.sha256(f"{g0_code_fenced}\x00{err0}".encode("utf-8")).hexdigest()[:16]

            cache = csc.VerifiedCaStepCache(tdir / ".ca_meta_step_cache")
            for c_task in cached_tasks:
                t_prompt = c_task.format_prompt()
                t_seed = oems._stable_task_seed(c_task.task_id)
                rep_seed = t_seed + 1000
                expected_t0_key = csc.canonical_eval_cache_key(
                    model_id="test-model",
                    adapter_id="meta_turn0_base",
                    adapter_sha256="test-model",
                    task_id=c_task.task_id,
                    prompt_text=t_prompt,
                    decode_cap=oems.resolve_meta_max_tokens(),
                    temperature=0.0,
                    seed=t_seed,
                    verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                    extra_salt="turn0",
                    split="dev",
                )
                expected_p_key = csc.canonical_eval_cache_key(
                    model_id="test-model",
                    adapter_id=f"meta_parent:{parent_digest[:16]}",
                    adapter_sha256=parent_digest,
                    task_id=c_task.task_id,
                    prompt_text=t_prompt,
                    decode_cap=oems.resolve_meta_max_tokens(),
                    temperature=0.0,
                    seed=rep_seed,
                    verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                    extra_salt=f"b=3:t2=0.350:t0={t0_state_sha}",
                    split="dev",
                )
                cache.put(
                    expected_t0_key,
                    {
                        "ok0": False,
                        "g0_code_fenced": g0_code_fenced,
                        "err0": err0,
                        "cases_passed0": 1,
                        "cases_total0": 4,
                        "adapter_id": "meta_turn0_base",
                        "task_id": c_task.task_id,
                        "split": "dev",
                    },
                )
                cache.put(
                    expected_p_key,
                    {
                        "solved": True,
                        "adapter_id": f"meta_parent:{parent_digest[:16]}",
                        "adapter_sha256": parent_digest,
                        "task_id": c_task.task_id,
                        "split": "dev",
                        "err0": err0,
                    },
                )

            # Even under RSI_100X_V6=1, BOTH Turn-0 and M_parent MUST hit the exact pre-seeded v5 cache keys!
            ran_arms: list[bool] = []

            def _only_cand_runs(*, sb: mrc.MetaProgramSandbox, **_kw: object) -> bool:
                ran_arms.append(sb.source == cand_src)
                return False

            with (
                mock.patch.dict(os.environ, {"RSI_100X_V6": "1", "RSI_META_CA_CACHE": "1"}, clear=False),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value=None),
                mock.patch.object(oems, "_build_dev_hard_miss_meta_tasks", return_value=(cached_tasks, {"source": "mock"})),
                mock.patch.object(oems.sss, "reset_vllm_prefix_cache", return_value=None),
                mock.patch.object(
                    oems.sss,
                    "_vllm_generate",
                    side_effect=AssertionError("Turn-0 MUST hit pre-seeded v5 cache key without calling vLLM"),
                ),
                mock.patch.object(oems, "_run_scheduled_repair", side_effect=_only_cand_runs),
            ):
                rc_hit = oems.main(
                    [
                        "eval-and-gate-meta",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--noble-bin",
                        "/nonexistent",
                        "--ca-state-dir",
                        str(tdir / "ca_store"),
                        "--meta-val-tasks",
                        "2",
                    ]
                )
            self.assertEqual(rc_hit, 0)
            # BOTH tasks hit Turn-0 AND M_parent cache (4 hits, 0 misses), so ONLY cand arm ran!
            self.assertEqual(ran_arms, [True, True])
            rcpt_hit = json.loads((ws / "meta_eval_receipt.json").read_text(encoding="utf-8"))
            cache_stats = rcpt_hit.get("ca_step_cache") or {}
            self.assertEqual(int(cache_stats.get("hits", 0)), 4, msg=cache_stats)
            self.assertEqual(int(cache_stats.get("misses", 0)), 0, msg=cache_stats)


if __name__ == "__main__":
    unittest.main()
