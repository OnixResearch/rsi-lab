"""Unit & live integration tests for 100x RSI + Meta-RSI v5 (Breakthrough Edition).

Covers:
  1. Live `_dry_check_kernel_evolution` fix for `store-backend-mismatch` when `live_ca`
     already contains a promoted `rsi_noble_meta_kernels.json` manifest (tested live against
     real `rsi-noble-ca` on `skill_router_dot` without mutating `live_ca`).
  2. `_eval_noble_task_code_detailed` returning `(ok, err_str, cases_passed, cases_total)`
     across stream client, `ThreadSafeNobleVerifierPool`, and subprocess paths, plus 100%
     backward compatibility of `_eval_noble_task_code`.
  3. `_run_scheduled_repair` closed-loop tree-search via optional `select_next_repair_action`:
     - `patch_best` backtracking to Turn 0's 4/6 code after Turn 1 breaks syntax (0/6),
     - `E_EVAL_*` compiled-code tie-breaking over static/parse errors at equal `cases_passed`,
     - `verify_and_fix_case`, `patch_last`, explicit `anchor_idx`, and `rewrite_from_spec` modes,
     - Exact legacy `plan_repair_schedule` + `build_repair_feedback` path for `M_3` (no hook).
  4. `RSI_100X_V5=1` flag cascade + `E_META_TRIVIAL_EPSILON_TWEAK` structural diversity gate
     feeding rejection feedback directly into the candidate retry loop.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import meta_rsi_core as mrc  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_meta_stage as oems  # noqa: E402


_OPT_SKILL_ROUTER_DOT_RS = """/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            dot = dot.wrapping_add((query[d & 15u64] as u64).wrapping_mul(centroids[(((c & 3u64) << 4u64).wrapping_add(d)) & 63u64] as u64));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}
"""


def _make_task(task_id: str = "dev_v5_t0", fn_name: str = "noble_v5_fn", n_cases: int = 6) -> oems._DevFrontierMetaTask:
    return oems._DevFrontierMetaTask(
        {
            "task_id": task_id,
            "fn_name": fn_name,
            "require_ct": False,
            "require_pre_count": 1,
            "prompt": f"SPEC: Implement `{fn_name}(buf: &[u8], len: u64) -> i64` accurately.",
            "hidden_cases": [{"args": [i], "expected": i + 1} for i in range(n_cases)],
        }
    )


class TestV5MetaStageBreakthrough(unittest.TestCase):
    def test_dry_check_kernel_evolution_live_with_existing_manifest_has_zero_store_backend_mismatch(self) -> None:
        if not nca.discover_rsi_noble_ca_bin():
            self.skipTest("rsi-noble-ca binary not installed")

        with tempfile.TemporaryDirectory(prefix="v5-kernel-dry-live-") as td:
            tdir = Path(td)
            live_ca = tdir / "live_ca"
            live_ca.mkdir()
            opt_path = tdir / "opt_skill_router.rs"
            opt_path.write_text(_OPT_SKILL_ROUTER_DOT_RS, encoding="utf-8")

            # Promote Gen-1 `skill_router_dot` into `live_ca` so `rsi_noble_meta_kernels.json` exists!
            # Previously, copying this manifest into an uninitialized scratch_ca triggered `store-backend-mismatch`.
            promo = nca.evolve_kernel(
                kernel_id="skill_router_dot",
                candidate_rs_path=opt_path,
                state_dir=live_ca,
            )
            self.assertTrue(promo.get("admitted"), msg=promo)
            live_manifest = live_ca / "rsi_noble_meta_kernels.json"
            self.assertTrue(live_manifest.is_file())
            manifest_before = live_manifest.read_bytes()
            live_entries_before = sorted(p.name for p in live_ca.iterdir())

            # 1. Dry-check same Gen-1 candidate against live Gen-1 manifest -> retained_incumbent, ZERO mismatch!
            rcpt_inc = oems._dry_check_kernel_evolution(
                "skill_router_dot",
                _OPT_SKILL_ROUTER_DOT_RS,
                ca_state_dir=live_ca,
            )
            self.assertNotIn("store-backend-mismatch", str(rcpt_inc))
            self.assertNotEqual(rcpt_inc.get("status"), "bridge_error", msg=rcpt_inc)
            self.assertFalse(rcpt_inc.get("admitted"), msg=rcpt_inc)
            self.assertEqual(rcpt_inc.get("status"), "retained_incumbent", msg=rcpt_inc)
            self.assertEqual(rcpt_inc.get("incumbent_generation"), 1, msg=rcpt_inc)

            # 2. Dry-check Gen-0 canonical crate source against live Gen-1 manifest -> ZERO mismatch!
            base_src = oems.load_canonical_kernel_source("skill_router_dot")
            assert base_src is not None
            rcpt_base = oems._dry_check_kernel_evolution(
                "skill_router_dot",
                base_src,
                ca_state_dir=live_ca,
            )
            self.assertNotIn("store-backend-mismatch", str(rcpt_base))
            self.assertNotEqual(rcpt_base.get("status"), "bridge_error", msg=rcpt_base)
            self.assertFalse(rcpt_base.get("admitted"), msg=rcpt_base)

            # Live CA store must be 100% untouched!
            self.assertEqual(live_manifest.read_bytes(), manifest_before)
            self.assertEqual(sorted(p.name for p in live_ca.iterdir()), live_entries_before)

    def test_eval_noble_task_code_detailed_returns_accurate_case_counts_and_compat(self) -> None:
        task = _make_task(n_cases=6)

        class _PartialStream:
            def __init__(self, resp: dict[str, object]) -> None:
                self._resp = resp

            def eval_one(self, _req: dict[str, object]) -> dict[str, object]:
                return dict(self._resp)

        # 1. Full pass via stream client
        ok, err, passed, total = oems._eval_noble_task_code_detailed(
            task,
            "```rust\npub fn noble_v5_fn() -> i64 { 1 }\n```",
            noble_bin="/nonexistent",
            stream_client=_PartialStream({"ok": True, "cases_passed": 6, "cases_total": 6}),
        )
        self.assertEqual((ok, err, passed, total), (True, "OK", 6, 6))

        # 2. Partial runtime pass (4/6 cases passed)
        ok2, err2, passed2, total2 = oems._eval_noble_task_code_detailed(
            task,
            "```rust\npub fn noble_v5_fn() -> i64 { 0 }\n```",
            noble_bin="/nonexistent",
            stream_client=_PartialStream(
                {
                    "ok": False,
                    "cases_passed": 4,
                    "cases_total": 6,
                    "error_code": "E_EVAL_WRONG_RETURN",
                    "first_failure": "case 4: expected 5, got 0",
                }
            ),
        )
        self.assertFalse(ok2)
        self.assertIn("E_EVAL_WRONG_RETURN", err2)
        self.assertEqual((passed2, total2), (4, 6))

        # Backward-compatible wrapper returns 2-tuple `(bool, str)`
        ok_compat, err_compat = oems._eval_noble_task_code(
            task,
            "```rust\npub fn noble_v5_fn() -> i64 { 0 }\n```",
            noble_bin="/nonexistent",
            stream_client=_PartialStream(
                {
                    "ok": False,
                    "cases_passed": 4,
                    "cases_total": 6,
                    "error_code": "E_EVAL_WRONG_RETURN",
                    "first_failure": "case 4: expected 5, got 0",
                }
            ),
        )
        self.assertEqual((ok_compat, err_compat), (ok2, err2))

        # 3. Subprocess static syntax error missing cases_passed/cases_total -> defaults to (0, len(cases_json))
        fake_cp = SimpleNamespace(
            stdout=json.dumps({"ok": False, "error_code": "E_STATIC_SYNTAX", "error_message": "bad token"}),
            stderr="",
        )
        with mock.patch("subprocess.run", return_value=fake_cp):
            ok3, err3, passed3, total3 = oems._eval_noble_task_code_detailed(
                task,
                "```rust\npub fn broken( {\n```",
                noble_bin="/fake/noble",
                stream_client=None,
            )
        self.assertFalse(ok3)
        self.assertIn("E_STATIC_SYNTAX", err3)
        self.assertEqual((passed3, total3), (0, 6))

        # 4. ThreadSafeNobleVerifierPool shape with `response=None` (e.g. fastvc reject)
        class _FastVcRejectPool:
            stats = {"calls": 1}
            max_workers = 2

            def eval_one(self, *_a: object, **_kw: object) -> tuple[bool, str, dict[str, object]]:
                return False, "E_FASTVC_REJECT:bad_vc", {"response": None}

        ok4, err4, passed4, total4 = oems._eval_noble_task_code_detailed(
            task,
            "```rust\npub fn noble_v5_fn() -> i64 { 0 }\n```",
            noble_bin="/nonexistent",
            stream_client=_FastVcRejectPool(),
        )
        self.assertEqual((ok4, err4, passed4, total4), (False, "E_FASTVC_REJECT:bad_vc", 0, 6))

    def test_run_scheduled_repair_tree_search_patch_best_backtracks_after_syntax_regression(self) -> None:
        task = _make_task(n_cases=6)
        prompt = task.format_prompt()
        seen_histories: list[list[dict[str, object]]] = []
        seen_remaining: list[int] = []
        seen_prompts: list[str] = []
        seen_temps: list[float] = []

        class _TreeSearchSandbox:
            def has_hook(self, name: str) -> bool:
                return name == "select_next_repair_action"

            def select_next_repair_action(
                self,
                task_prompt: str,
                attempts_history: list[dict[str, object]],
                remaining_budget: int,
                *,
                default_temp: float = 0.0,
            ) -> dict[str, object]:
                seen_histories.append([dict(a) for a in attempts_history])
                seen_remaining.append(int(remaining_budget))
                if len(attempts_history) == 1:
                    return {
                        "mode": "patch_best",
                        "temperature": 0.0,
                        "feedback": "TURN1_PATCH_FB",
                        "anchor_idx": -1,
                    }
                return {
                    "mode": "patch_best",
                    "temperature": 0.25,
                    "feedback": "TURN2_BACKTRACK_FB",
                    "anchor_idx": -1,
                }

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, *, temperature: float, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            seen_temps.append(temperature)
            if len(seen_prompts) == 1:
                # Turn 1 introduces a syntax regression (0/6)
                return SimpleNamespace(text="```rust\n// TURN1_BROKEN_SYNTAX\npub fn broken( {\n```")
            # Turn 2 must anchor back to Turn 0's 4/6 code, not Turn 1's broken syntax!
            return SimpleNamespace(text="```rust\n// TURN2_FIXED_6OF6\npub fn noble_v5_fn() -> i64 { 6 }\n```")

        def _fake_eval_detailed(_task: object, raw_text: str, **_kw: object) -> tuple[bool, str, int, int]:
            if "TURN1_BROKEN_SYNTAX" in raw_text:
                return False, "E_STATIC_SYNTAX: unexpected `{`", 0, 6
            if "TURN2_FIXED_6OF6" in raw_text:
                return True, "OK", 6, 6
            return False, "E_FAIL", 0, 6

        with (
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval_detailed),
        ):
            solved = oems._run_scheduled_repair(
                sb=_TreeSearchSandbox(),  # type: ignore[arg-type]
                task=task,
                prompt=prompt,
                g0_text="```rust\n// TURN0_4OF6_CODE\npub fn noble_v5_fn() -> i64 { 4 }\n```",
                err0="E_EVAL_WRONG_RETURN: cases_passed=4/6 case 4 expected 5 got 4",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=100,
                budget_calls=3,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )

        self.assertTrue(solved)
        self.assertEqual(seen_remaining, [3, 2])
        self.assertEqual(seen_temps, [0.0, 0.25])
        # Turn 0 was parsed accurately as 4/6 E_EVAL_WRONG_RETURN
        self.assertEqual(len(seen_histories[0]), 1)
        self.assertEqual(seen_histories[0][0]["cases_passed"], 4)
        self.assertEqual(seen_histories[0][0]["cases_total"], 6)
        self.assertEqual(seen_histories[0][0]["error_code"], "E_EVAL_WRONG_RETURN")
        # Turn 2 received BOTH turn 0 (4/6) and turn 1 (0/6 syntax error)
        self.assertEqual(len(seen_histories[1]), 2)
        self.assertEqual(seen_histories[1][1]["cases_passed"], 0)
        self.assertEqual(seen_histories[1][1]["error_code"], "E_STATIC_SYNTAX")
        # Crucially: Turn 2 prompt anchored BACK to Turn 0's 4/6 code (NOT Turn 1's broken syntax!)
        self.assertIn("TURN0_4OF6_CODE", seen_prompts[1])
        self.assertIn("4/6 cases passed", seen_prompts[1])
        self.assertNotIn("TURN1_BROKEN_SYNTAX", seen_prompts[1])
        self.assertIn("TURN2_BACKTRACK_FB", seen_prompts[1])

    def test_run_scheduled_repair_verify_and_fix_case_tie_break_and_other_modes(self) -> None:
        task = _make_task(n_cases=6)
        prompt = task.format_prompt()
        seen_prompts: list[str] = []

        # Sequence of modes:
        #   Turn 0: E_STATIC_SYNTAX (0/6)
        #   Turn 1 (rewrite_from_spec): produces compiled code failing case 0 -> E_EVAL_WRONG_RETURN (0/6) -> becomes best_idx=1!
        #   Turn 2 (patch_last): breaks syntax again -> E_STATIC_SYNTAX (0/6) -> best_idx stays 1!
        #   Turn 3 (verify_and_fix_case): must anchor to Turn 1 (compiled E_EVAL_* code!) with trace instructions -> solves!
        modes = [
            {"mode": "rewrite_from_spec", "temperature": 0.1, "feedback": "REWRITE_FB"},
            {"mode": "patch_last", "temperature": 0.2, "feedback": "PATCH_LAST_FB"},
            {"mode": "verify_and_fix_case", "temperature": 0.0, "feedback": "TRACE_CASE_FB"},
        ]

        class _MultiModeSandbox:
            def has_hook(self, name: str) -> bool:
                return name == "select_next_repair_action"

            def select_next_repair_action(
                self,
                task_prompt: str,
                attempts_history: list[dict[str, object]],
                remaining_budget: int,
                *,
                default_temp: float = 0.0,
            ) -> dict[str, object]:
                return dict(modes[len(attempts_history) - 1])

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            n = len(seen_prompts)
            if n == 1:
                return SimpleNamespace(text="```rust\n// TURN1_COMPILED_EVAL_FAIL\npub fn noble_v5_fn() -> i64 { 0 }\n```")
            if n == 2:
                return SimpleNamespace(text="```rust\n// TURN2_SYNTAX_REGRESSION\npub fn bad( {\n```")
            return SimpleNamespace(text="```rust\n// TURN3_SOLVED\npub fn noble_v5_fn() -> i64 { 6 }\n```")

        def _fake_eval_detailed(_task: object, raw_text: str, **_kw: object) -> tuple[bool, str, int, int]:
            if "TURN1_COMPILED_EVAL_FAIL" in raw_text:
                return False, "E_EVAL_WRONG_RETURN: case 0: expected 1, got 0", 0, 6
            if "TURN2_SYNTAX_REGRESSION" in raw_text:
                return False, "E_STATIC_SYNTAX: missing paren", 0, 6
            return True, "OK", 6, 6

        with (
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval_detailed),
        ):
            solved = oems._run_scheduled_repair(
                sb=_MultiModeSandbox(),  # type: ignore[arg-type]
                task=task,
                prompt=prompt,
                g0_text="```rust\n// TURN0_SYNTAX_ERR\npub fn broken0( {\n```",
                err0="E_STATIC_SYNTAX: expected `)`",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=200,
                budget_calls=3,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )

        self.assertTrue(solved)
        self.assertEqual(len(seen_prompts), 3)
        # Turn 1: rewrite_from_spec discards broken code and includes summary + REWRITE_FB
        self.assertNotIn("TURN0_SYNTAX_ERR", seen_prompts[0])
        self.assertIn("re-derive cleanly from the SPEC", seen_prompts[0])
        self.assertIn("REWRITE_FB", seen_prompts[0])
        # Turn 2: patch_last uses attempts_history[-1] (Turn 1)
        self.assertIn("TURN1_COMPILED_EVAL_FAIL", seen_prompts[1])
        self.assertIn("PATCH_LAST_FB", seen_prompts[1])
        # Turn 3: verify_and_fix_case anchors to best_idx=1 (E_EVAL_* tie-breaks over E_STATIC_SYNTAX!)
        self.assertIn("TURN1_COMPILED_EVAL_FAIL", seen_prompts[2])
        self.assertNotIn("TURN2_SYNTAX_REGRESSION", seen_prompts[2])
        self.assertIn("0/6 cases passed", seen_prompts[2])
        self.assertIn("E_EVAL_WRONG_RETURN: case 0: expected 1, got 0", seen_prompts[2])
        self.assertIn("step-by-step", seen_prompts[2].lower())
        self.assertIn("TRACE_CASE_FB", seen_prompts[2])

    def test_run_scheduled_repair_legacy_m3_path_is_untouched(self) -> None:
        task = _make_task(n_cases=4)
        prompt = task.format_prompt()
        m3_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
            + "    return [\n"
            + "        {'mode': 'patch', 'temperature': 0.0, 'feedback': 'M3_STEP1_FB'},\n"
            + "        {'mode': 'rewrite_from_spec', 'temperature': 0.35, 'feedback': 'M3_STEP2_FB'},\n"
            + "    ]\n"
        )
        m3_sb = mrc.MetaProgramSandbox(m3_src)
        seen_prompts: list[str] = []

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            if len(seen_prompts) == 1:
                return SimpleNamespace(text="```rust\n// M3_TRY1\npub fn noble_v5_fn() -> i64 { 0 }\n```")
            return SimpleNamespace(text="```rust\n// M3_TRY2_OK\npub fn noble_v5_fn() -> i64 { 4 }\n```")

        def _fake_eval_legacy(_task: object, raw_text: str, **_kw: object) -> tuple[bool, str]:
            if "M3_TRY2_OK" in raw_text:
                return True, "OK"
            return False, "E_EVAL_WRONG_RETURN: still wrong"

        with (
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code", side_effect=_fake_eval_legacy) as m_eval,
            mock.patch.object(
                oems,
                "_eval_noble_task_code_detailed",
                side_effect=AssertionError("Legacy M_3 path must call _eval_noble_task_code directly"),
            ),
        ):
            solved = oems._run_scheduled_repair(
                sb=m3_sb,
                task=task,
                prompt=prompt,
                g0_text="```rust\n// G0_CODE\npub fn noble_v5_fn() -> i64 { 0 }\n```",
                err0="E_EVAL_WRONG_RETURN: expected 4 got 0",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=300,
                budget_calls=2,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )

        self.assertTrue(solved)
        self.assertEqual(m_eval.call_count, 2)
        # Exact legacy prompt format preserved bit-for-bit!
        self.assertIn("Previous code:\n```rust\n// G0_CODE", seen_prompts[0])
        self.assertIn("M3_STEP1_FB", seen_prompts[0])
        self.assertIn("NOTE: Discard your earlier failing attempt (error: E_EVAL_WRONG_RETURN: still wrong)", seen_prompts[1])
        self.assertIn("Latest verifier error (turn 1): E_EVAL_WRONG_RETURN: still wrong", seen_prompts[1])

    def test_v5_cascade_and_substantiveness_gate_feeds_rejection_into_retry_loop(self) -> None:
        # 1. RSI_100X_V5=1 cascades into `_is_meta_failure_targeted_enabled()` even when V3=0 & V4=0
        with mock.patch.dict(os.environ, {"RSI_100X_V3": "0", "RSI_100X_V4": "0", "RSI_100X_V5": "1"}, clear=False):
            os.environ.pop("RSI_META_FAILURE_TARGETED", None)
            os.environ.pop("RSI_META_UNSOLVED_SCREEN", None)
            self.assertTrue(oems._is_meta_failure_targeted_enabled())

        # 2. Structural diversity gate rejects trivial epsilon tweak with E_META_TRIVIAL_EPSILON_TWEAK
        #    and feeds that exact code into the next attempt's prompt!
        with tempfile.TemporaryDirectory(prefix="v5-substantive-gate-") as td:
            tdir = Path(td)
            ws = tdir / "meta_epoch_055"
            ws.mkdir()
            ca_sd = tdir / "ca_store"
            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st_path = tdir / "champion_state.json"
            oel.ChampionState(
                generation=2,
                epoch_id="epoch_test_v5",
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
                meta_generation=3,
                meta_program_blake3=None,
            ).save(st_path)

            trivial_cand = mrc.DEFAULT_META_PROGRAM_SOURCE.replace("0.04", "0.05")
            substantive_cand = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
                + "    return [{'mode': 'rewrite_from_spec', 'temperature': 0.1, 'feedback': 'STRUCTURAL_V5'}]\n"
            )

            seen_meta_prompts: list[str] = []

            def _fake_meta_vllm(_ep: str, _mid: str, p: str, **_kw: object) -> object:
                seen_meta_prompts.append(p)
                if len(seen_meta_prompts) == 1:
                    return SimpleNamespace(text=f"```python\n{trivial_cand}\n```")
                return SimpleNamespace(text=f"```python\n{substantive_cand}\n```")

            # Use the REAL `mrc.audit_meta_mutation_substantiveness` (no mock!) to verify end-to-end gating!
            with (
                mock.patch.dict(
                    os.environ,
                    {"RSI_100X_V5": "1", "RSI_100X_V4": "0", "RSI_100X_V3": "0", "RSI_100X_V2": "0"},
                    clear=False,
                ),
                mock.patch.object(oems.nca, "discover_rsi_noble_ca_bin", return_value=None),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_meta_vllm),
            ):
                os.environ.pop("RSI_META_REQUIRE_SUBSTANTIVE", None)
                os.environ.pop("RSI_PEER_ENDPOINT", None)
                rc = oems.main(
                    [
                        "propose-meta-mutation",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--attempts",
                        "2",
                        "--meta-candidates",
                        "1",
                        "--target-kernel",
                        "",
                    ]
                )
            self.assertEqual(rc, 0)
            prop = json.loads((ws / "meta_mutation_proposal.json").read_text(encoding="utf-8"))
            self.assertTrue(prop["candidate_valid"])
            self.assertEqual(prop["candidates_generated"], 1)
            self.assertTrue(
                any("E_META_TRIVIAL_EPSILON_TWEAK" in r for r in prop["reject_reasons"]),
                msg=prop["reject_reasons"],
            )
            # Retry prompt (attempt 2) received the exact `E_META_TRIVIAL_EPSILON_TWEAK` rejection feedback!
            self.assertEqual(len(seen_meta_prompts), 2)
            self.assertNotIn("PRIOR CANDIDATE REJECTION FEEDBACK", seen_meta_prompts[0])
            self.assertIn("PRIOR CANDIDATE REJECTION FEEDBACK", seen_meta_prompts[1])
            retry_section = seen_meta_prompts[1].split("PRIOR CANDIDATE REJECTION FEEDBACK", 1)[1]
            self.assertIn("E_META_TRIVIAL_EPSILON_TWEAK", retry_section)
            self.assertIn("STRUCTURAL_V5", (ws / "meta_candidate.py").read_text(encoding="utf-8"))

    def test_run_scheduled_repair_real_meta_program_sandbox_with_select_next_repair_action(self) -> None:
        """End-to-end check wiring real `mrc.MetaProgramSandbox` 7th hook into `_run_scheduled_repair`."""
        task = _make_task(n_cases=6)
        prompt = task.format_prompt()
        v5_prog = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + """
def select_next_repair_action(task_prompt, attempts_history, budget_left):
    best_i = 0
    best_p = -1
    for i, att in enumerate(attempts_history):
        p = int(att.get("cases_passed", 0))
        if p > best_p:
            best_p = p
            best_i = i
    last = attempts_history[-1]
    if best_p > 0 and int(last.get("cases_passed", 0)) < best_p:
        return {
            "mode": "patch_best",
            "temperature": 0.15,
            "anchor_idx": best_i,
            "feedback": "REAL_SANDBOX_BACKTRACK_TO_BEST",
        }
    return {
        "mode": "verify_and_fix_case",
        "temperature": 0.0,
        "anchor_idx": best_i,
        "feedback": "REAL_SANDBOX_VERIFY_CASE",
    }
"""
        )
        sb = mrc.MetaProgramSandbox(v5_prog)
        self.assertTrue(sb.has_hook("select_next_repair_action"))
        seen_prompts: list[str] = []

        def _fake_vllm(_ep: str, _mid: str, rep_prompt: str, **_kw: object) -> object:
            seen_prompts.append(rep_prompt)
            if len(seen_prompts) == 1:
                return SimpleNamespace(text="```rust\n// SYNTAX_BREAK\npub fn oops( {\n```")
            return SimpleNamespace(text="```rust\n// FIXED_ALL_6\npub fn noble_v5_fn() -> i64 { 6 }\n```")

        def _fake_eval_detailed(_task: object, raw_text: str, **_kw: object) -> tuple[bool, str, int, int]:
            if "SYNTAX_BREAK" in raw_text:
                return False, "E_STATIC_SYNTAX: bad syntax", 0, 6
            return True, "OK", 6, 6

        with (
            mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm),
            mock.patch.object(oems, "_eval_noble_task_code_detailed", side_effect=_fake_eval_detailed),
        ):
            ok = oems._run_scheduled_repair(
                sb=sb,
                task=task,
                prompt=prompt,
                g0_text="```rust\n// G0_4OF6_DRAFT\npub fn noble_v5_fn() -> i64 { 4 }\n```",
                err0="E_EVAL_WRONG_RETURN: cases_passed=4/6 case 4 expected 5 got 4",
                endpoint="http://127.0.0.1:1/v1",
                model_id="test-model",
                noble_bin="/nonexistent",
                base_seed=400,
                budget_calls=3,
                turn1_temp=0.0,
                turn2_temp=0.35,
            )

        self.assertTrue(ok)
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("REAL_SANDBOX_VERIFY_CASE", seen_prompts[0])
        self.assertIn("REAL_SANDBOX_BACKTRACK_TO_BEST", seen_prompts[1])
        self.assertIn("G0_4OF6_DRAFT", seen_prompts[1])
        self.assertNotIn("SYNTAX_BREAK", seen_prompts[1])

    def test_unpack_substantiveness_audit_supports_all_return_shapes(self) -> None:
        self.assertEqual(
            oems._unpack_substantiveness_audit((False, "E_META_TRIVIAL_EPSILON_TWEAK", "eps only")),
            (False, "E_META_TRIVIAL_EPSILON_TWEAK", "eps only"),
        )
        self.assertEqual(
            oems._unpack_substantiveness_audit((False, "only changed 1 number")),
            (False, "E_META_TRIVIAL_EPSILON_TWEAK", "only changed 1 number"),
        )
        self.assertEqual(
            oems._unpack_substantiveness_audit(
                SimpleNamespace(ok=False, error_code="E_META_TRIVIAL_EPSILON_TWEAK", detail="no AST diff")
            ),
            (False, "E_META_TRIVIAL_EPSILON_TWEAK", "no AST diff"),
        )
        self.assertEqual(
            oems._unpack_substantiveness_audit({"ok": True, "detail": "new hook"}),
            (True, "OK", "new hook"),
        )
        self.assertEqual(
            oems._unpack_substantiveness_audit(False),
            (False, "E_META_TRIVIAL_EPSILON_TWEAK", "trivial epsilon tweak"),
        )


if __name__ == "__main__":
    unittest.main()
