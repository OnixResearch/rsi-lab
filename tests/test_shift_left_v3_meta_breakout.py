"""Unit & integration tests for 100x RSI v3 (Shift-Left Edition) Meta-RSI Failure-Targeted Breakout.

Covers:
  - Pure-FCIS `extract_parent_unsolved_diagnostics`: solved vs unsolved split, error histogram &
    anonymized top error samples, legacy key-reconstruction, SHA-256 tamper rejection, and
    fail-closed guards against forbidden `lockbox`/`eval`/`val` paths, splits, and task_ids.
  - Pure-FCIS `select_failure_targeted_screen_tasks`: deterministic prioritization of known
    parent-unsolved DEV tasks and deduplication.
  - `open_ended_meta_stage` backward compatibility (`RSI_100X_V3=0`) vs `RSI_100X_V3=1` /
    `RSI_META_FAILURE_TARGETED=1` dry-run prompt injection & proposal logging.
  - Failure-targeted `_screen_meta_candidates_on_dev` reusing `VerifiedCaStepCache` to skip
    Turn-0 and `M_parent` re-evaluation completely.
  - `_eval_noble_task_code` optional `NobleEvalStreamClient` fast-path + `subprocess.run` fallback.
"""

from __future__ import annotations

import hashlib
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

import ca_step_cache as csc  # noqa: E402
import meta_rsi_core as mrc  # noqa: E402
import meta_tournament_bench as mtb  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_meta_stage as oems  # noqa: E402


def _make_frontier_row(task_id: str, fn_name: str, domain: str = "ct_crypto_fold") -> dict[str, object]:
    return {
        "task_id": task_id,
        "family_id": f"fam_{task_id}",
        "modality": "noble_v3",
        "domain": domain,
        "fn_name": fn_name,
        "require_ct": False,
        "require_pre_count": 1,
        "prompt": f"Implement `{fn_name}(buf: &[u8], len: u64) -> i64` over `{task_id}`.",
        "hidden_cases": [{"args": [1], "expected": 2}],
    }


class TestShiftLeftV3MetaBreakout(unittest.TestCase):
    def test_extract_parent_unsolved_diagnostics_split_histogram_tamper_and_forbidden_guards(self) -> None:
        parent_digest = "de1d56252e0412fc47373fbff50626a54a0566a2e7263ea09a19febe08487350"
        other_digest = "9999999999999999aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        parent_tag = f"meta_parent:{parent_digest[:16]}"
        other_tag = f"meta_parent:{other_digest[:16]}"

        with tempfile.TemporaryDirectory(prefix="v3-meta-diag-") as td:
            cache_dir = Path(td) / ".ca_meta_step_cache"
            cache = csc.VerifiedCaStepCache(cache_dir)

            def _put_turn0(tid: str, err0: str, ok0: bool = False) -> str:
                k = csc.canonical_eval_cache_key(
                    model_id="test-model",
                    adapter_id="meta_turn0_base",
                    adapter_sha256="test-model",
                    task_id=tid,
                    prompt_text=f"prompt_{tid}",
                    decode_cap=8192,
                    temperature=0.0,
                    seed=100,
                    extra_salt="turn0",
                    split="dev",
                )
                cache.put(
                    k,
                    {
                        "ok0": ok0,
                        "g0_code_fenced": "```rust\npub fn f() -> i64 { 0 }\n```",
                        "err0": err0,
                        "adapter_id": "meta_turn0_base",
                        "task_id": tid,
                        "split": "dev",
                        "elapsed_secs": 1.0,
                    },
                )
                return k

            def _put_parent(tid: str, solved: bool, *, tag: str = parent_tag, sha: str = parent_digest) -> str:
                k = csc.canonical_eval_cache_key(
                    model_id="test-model",
                    adapter_id=tag,
                    adapter_sha256=sha,
                    task_id=tid,
                    prompt_text=f"prompt_{tid}",
                    decode_cap=8192,
                    temperature=0.0,
                    seed=200,
                    extra_salt="b=6",
                    split="dev",
                )
                cache.put(
                    k,
                    {
                        "solved": solved,
                        "adapter_id": tag,
                        "adapter_sha256": sha,
                        "task_id": tid,
                        "split": "dev",
                        "elapsed_secs": 5.0,
                    },
                )
                return k

            # 3 unsolved tasks for M_parent across 2 error classes + 1 solved task + 1 unrelated parent + 1 tampered
            _put_turn0("dev_t1", "E_EVAL_WRONG_RETURN: case 1: expected ret 42, got 0 in noble_ep39_bitvec_01")
            _put_parent("dev_t1", solved=False)

            _put_turn0("dev_t2", "E_EVAL_WRONG_RETURN: case 0: expected ret 99, got 1 at /opt/sandbox/tmp/foo.rs")
            _put_parent("dev_t2", solved=False)

            _put_turn0("dev_t3", "E_R2N_MIXED_SIGNEDNESS: mixed signed/unsigned op between U64 and I64")
            _put_parent("dev_t3", solved=False)

            _put_turn0("dev_t4_solved", "E_EVAL_WRONG_RETURN: case 0: expected 1, got 0")
            _put_parent("dev_t4_solved", solved=True)

            _put_turn0("dev_t5_other_parent", "E_R2N_CONTRACT_SYNTAX: bad @ct")
            _put_parent("dev_t5_other_parent", solved=False, tag=other_tag, sha=other_digest)

            # Tampered entry: flip `solved` on disk without updating `value_sha256` -> MUST be rejected!
            _put_turn0("dev_t6_tampered", "E_STATIC_SYNTAX: tampered")
            tamper_key = _put_parent("dev_t6_tampered", solved=False)
            tamper_path = cache_dir / tamper_key[:2] / f"{tamper_key}.json"
            tamper_doc = json.loads(tamper_path.read_text(encoding="utf-8"))
            tamper_doc["value"]["elapsed_secs"] = 999.0
            tamper_path.write_text(json.dumps(tamper_doc), encoding="utf-8")

            diag = mtb.extract_parent_unsolved_diagnostics(
                cache_dir,
                parent_digest=parent_digest,
                max_examples=8,
            )
            self.assertEqual(diag["source_split"], "DEV_ONLY")
            self.assertEqual(diag["parent_tag"], parent_tag)
            self.assertEqual(diag["unsolved_task_ids"], ["dev_t1", "dev_t2", "dev_t3"])
            self.assertEqual(diag["solved_task_ids"], ["dev_t4_solved"])
            self.assertEqual(
                diag["error_histogram"],
                {"E_EVAL_WRONG_RETURN": 2, "E_R2N_MIXED_SIGNEDNESS": 1},
            )
            self.assertEqual(list(diag["error_histogram"].keys()), ["E_EVAL_WRONG_RETURN", "E_R2N_MIXED_SIGNEDNESS"])
            self.assertEqual(diag["tamper_rejects"], 1)
            self.assertEqual(len(diag["top_error_samples"]), 3)
            # Round-robin ordering puts most frequent class first, then second class, then 2nd sample of first class
            self.assertEqual(diag["top_error_samples"][0]["error_code"], "E_EVAL_WRONG_RETURN")
            self.assertEqual(diag["top_error_samples"][1]["error_code"], "E_R2N_MIXED_SIGNEDNESS")
            # Anonymization strips noble_ep* function names & filesystem paths while preserving `signed/unsigned`
            joined_snips = " | ".join(s["snippet"] for s in diag["top_error_samples"])
            self.assertNotIn("noble_ep39_bitvec_01", joined_snips)
            self.assertNotIn("/opt/sandbox/tmp/foo.rs", joined_snips)
            self.assertIn("signed/unsigned", joined_snips)

            # Fail-closed guard 1: forbidden split inside a verified cache entry (`lockbox`, `eval`, `val`)
            for bad_split in ("lockbox", "t3_lockbox", "eval", "val"):
                with tempfile.TemporaryDirectory(prefix="v3-bad-split-") as td_bad:
                    bad_dir = Path(td_bad) / ".ca_meta_step_cache"
                    bad_cache = csc.VerifiedCaStepCache(bad_dir)
                    bad_k = csc.canonical_eval_cache_key(
                        model_id="m",
                        adapter_id=parent_tag,
                        adapter_sha256=parent_digest,
                        task_id="dev_x",
                        prompt_text="p",
                        decode_cap=8192,
                        temperature=0.0,
                        seed=1,
                        split="dev",
                    )
                    bad_cache.put(
                        bad_k,
                        {"solved": False, "adapter_id": parent_tag, "task_id": "dev_x", "split": bad_split},
                    )
                    with self.assertRaises(RuntimeError) as ctx_s:
                        mtb.extract_parent_unsolved_diagnostics(bad_dir, parent_digest=parent_digest)
                    self.assertIn("E_META_DIAG_FORBIDDEN_SPLIT", str(ctx_s.exception))

            # Fail-closed guard 2: forbidden directory path (`eval`, `lockbox`, `val`)
            for bad_name in ("eval_cache", "t3_lockbox_cache", "val_pool_cache"):
                with self.assertRaises(RuntimeError) as ctx_p:
                    mtb.extract_parent_unsolved_diagnostics(Path(td) / bad_name, parent_digest=parent_digest)
                self.assertIn("E_META_DIAG_FORBIDDEN_PATH", str(ctx_p.exception))

            # Fail-closed guard 3: forbidden task_id inside verified cache entry
            with tempfile.TemporaryDirectory(prefix="v3-bad-tid-") as td_tid:
                tid_dir = Path(td_tid) / ".ca_meta_step_cache"
                tid_cache = csc.VerifiedCaStepCache(tid_dir)
                tk = csc.canonical_eval_cache_key(
                    model_id="m",
                    adapter_id=parent_tag,
                    adapter_sha256=parent_digest,
                    task_id="sp_ep019_eval_001",
                    prompt_text="p",
                    decode_cap=8192,
                    temperature=0.0,
                    seed=1,
                    split="dev",
                )
                tid_cache.put(
                    tk,
                    {"solved": False, "adapter_id": parent_tag, "task_id": "sp_ep019_eval_001", "split": "dev"},
                )
                with self.assertRaises(RuntimeError) as ctx_t:
                    mtb.extract_parent_unsolved_diagnostics(tid_dir, parent_digest=parent_digest)
                self.assertIn("E_META_DIAG_FORBIDDEN_TASK_ID", str(ctx_t.exception))

    def test_extract_parent_unsolved_diagnostics_legacy_key_reconstruction(self) -> None:
        """Legacy pre-v3 cache entries lacking embedded `adapter_id`/`task_id` still resolve via task keys."""
        parent_digest = "ab12cd34ef567890" * 4
        with tempfile.TemporaryDirectory(prefix="v3-legacy-diag-") as td:
            cache_dir = Path(td) / ".ca_meta_step_cache"
            cache = csc.VerifiedCaStepCache(cache_dir)
            task = oems._DevFrontierMetaTask(_make_frontier_row("dev_leg_01", "noble_leg_01"))
            prompt = task.format_prompt()
            t0_seed = oems._stable_task_seed(task.task_id)
            g0_text = "```rust\npub fn noble_leg_01() -> i64 { 0 }\n```"
            err0 = "E_R2N_UNBOUNDED_LOOP_FORBIDDEN: unbounded while loop"
            t0_key = csc.canonical_eval_cache_key(
                model_id="test-model",
                adapter_id="meta_turn0_base",
                adapter_sha256="test-model",
                task_id=task.task_id,
                prompt_text=prompt,
                decode_cap=8192,
                temperature=0.0,
                seed=t0_seed,
                verifier_id="noble-rust-to-nssa:v1",
                extra_salt="turn0",
                split="dev",
            )
            cache.put(t0_key, {"ok0": False, "g0_code_fenced": g0_text, "err0": err0, "elapsed_secs": 3.0})
            t0_sha = hashlib.sha256(f"{g0_text}\x00{err0}".encode("utf-8")).hexdigest()[:16]
            p_key = csc.canonical_eval_cache_key(
                model_id="test-model",
                adapter_id=f"meta_parent:{parent_digest[:16]}",
                adapter_sha256=parent_digest,
                task_id=task.task_id,
                prompt_text=prompt,
                decode_cap=8192,
                temperature=0.0,
                seed=t0_seed + 1000,
                verifier_id="noble-rust-to-nssa:v1",
                extra_salt=f"b=6:t2=0.350:t0={t0_sha}",
                split="dev",
            )
            cache.put(p_key, {"solved": False, "elapsed_secs": 12.0})

            diag = mtb.extract_parent_unsolved_diagnostics(
                cache_dir,
                parent_digest=parent_digest,
                tasks=[task],
                model_id="test-model",
                verifier_id="noble-rust-to-nssa:v1",
                decode_cap=8192,
                turn1_temp=0.0,
                turn2_temp=0.35,
                budget_calls=6,
                task_seed_fn=oems._stable_task_seed,
            )
            self.assertEqual(diag["unsolved_task_ids"], ["dev_leg_01"])
            self.assertEqual(diag["error_histogram"], {"E_R2N_UNBOUNDED_LOOP_FORBIDDEN": 1})

    def test_select_failure_targeted_screen_tasks_deterministic_priority_and_dedup(self) -> None:
        dict_tasks = [{"task_id": f"t{i}"} for i in range(6)]
        # Duplicate entry t3 must be deduplicated cleanly
        dict_tasks_dup = dict_tasks + [{"task_id": "t3"}]
        selected = mtb.select_failure_targeted_screen_tasks(
            dict_tasks_dup,
            unsolved_task_ids={"t2", "t4", "t5"},
            max_tasks=4,
        )
        self.assertEqual([t["task_id"] for t in selected], ["t2", "t4", "t5", "t0"])

        # When >= max_tasks unsolved exist, 100% of screen slots go to known-unsolved tasks
        obj_tasks = [SimpleNamespace(task_id=f"u{i}") for i in range(8)]
        selected_all_unsolved = mtb.select_failure_targeted_screen_tasks(
            obj_tasks,
            unsolved_task_ids=["u7", "u5", "u3", "u1", "u6"],
            max_tasks=4,
        )
        self.assertEqual([t.task_id for t in selected_all_unsolved], ["u1", "u3", "u5", "u6"])
        self.assertEqual(mtb.select_failure_targeted_screen_tasks(obj_tasks, unsolved_task_ids=[], max_tasks=0), [])

    def test_open_ended_meta_stage_v3_off_backward_compat_and_v3_on_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v3-meta-dry-") as td:
            tdir = Path(td)
            ca_sd = tdir / "ca_store"
            ws_v2 = tdir / "meta_epoch_050"
            ws_v3 = tdir / "meta_epoch_051"
            hist_ep = tdir / "meta_epoch_045"
            ws_v2.mkdir()
            ws_v3.mkdir()
            hist_ep.mkdir()

            # Write historical DEV frontier tasks
            hist_rows = [
                _make_frontier_row("dev_h0", "noble_h0"),
                _make_frontier_row("dev_h1", "noble_h1"),
            ]
            (hist_ep / "frontier_dev.jsonl").write_text(
                "\n".join(json.dumps(r) for r in hist_rows) + "\n", encoding="utf-8"
            )

            # Create ChampionState
            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st_path = tdir / "champion_state.json"
            oel.ChampionState(
                generation=2,
                epoch_id="epoch_test_v3",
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

            # Run 1 (v3 OFF): backward compatibility preserved!
            captured_v2: list[dict[str, object]] = []
            orig_build_prompt = mrc.build_meta_mutation_prompt

            def _capture_prompt_v2(**kwargs: object) -> str:
                captured_v2.append(dict(kwargs.get("dev_diagnostics") or {}))  # type: ignore[arg-type]
                return orig_build_prompt(**kwargs)  # type: ignore[arg-type]

            env_off = {"RSI_100X_V3": "0", "RSI_META_FAILURE_TARGETED": "0"}
            with (
                mock.patch.dict(os.environ, env_off, clear=False),
                mock.patch.object(mrc, "build_meta_mutation_prompt", side_effect=_capture_prompt_v2),
            ):
                rc_off = oems.main(
                    [
                        "propose-meta-mutation",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws_v2),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_off, 0)
            prop_v2 = json.loads((ws_v2 / "meta_mutation_proposal.json").read_text(encoding="utf-8"))
            self.assertIsNone(prop_v2["failure_targeted_diag"])
            self.assertEqual(prop_v2["screening_source"], "synthetic_v4")
            self.assertNotIn("parent_unsolved_error_histogram", captured_v2[0])
            self.assertNotIn("parent_unsolved_top_errors", captured_v2[0])

            # Seed `.ca_meta_step_cache` for this exact parent digest
            parent_src = (ws_v2 / "meta_parent.py").read_text(encoding="utf-8")
            parent_digest = str(
                prop_v2["parent_meta_blake3"] or hashlib.sha256(parent_src.encode("utf-8")).hexdigest()
            )
            parent_tag = f"meta_parent:{parent_digest[:16]}"
            cache = csc.VerifiedCaStepCache(tdir / ".ca_meta_step_cache")
            t0_k = csc.canonical_eval_cache_key(
                model_id="test-model",
                adapter_id="meta_turn0_base",
                adapter_sha256="test-model",
                task_id="dev_h0",
                prompt_text="p0",
                decode_cap=8192,
                temperature=0.0,
                seed=1,
                extra_salt="turn0",
                split="dev",
            )
            cache.put(
                t0_k,
                {
                    "ok0": False,
                    "g0_code_fenced": "```rust\npub fn noble_h0() -> i64 { 0 }\n```",
                    "err0": "E_R2N_OVERFLOW_BOUNDARY: shift-right count 8 >= 8",
                    "adapter_id": "meta_turn0_base",
                    "task_id": "dev_h0",
                    "split": "dev",
                    "elapsed_secs": 2.0,
                },
            )
            p_k = csc.canonical_eval_cache_key(
                model_id="test-model",
                adapter_id=parent_tag,
                adapter_sha256=parent_digest,
                task_id="dev_h0",
                prompt_text="p0",
                decode_cap=8192,
                temperature=0.0,
                seed=2,
                extra_salt="b=3",
                split="dev",
            )
            cache.put(
                p_k,
                {
                    "solved": False,
                    "adapter_id": parent_tag,
                    "adapter_sha256": parent_digest,
                    "task_id": "dev_h0",
                    "split": "dev",
                    "elapsed_secs": 9.0,
                },
            )

            # Run 2 (RSI_100X_V3=1): injects parent_unsolved_error_histogram + top_errors and logs diagnostics!
            captured_v3: list[dict[str, object]] = []

            def _capture_prompt_v3(**kwargs: object) -> str:
                captured_v3.append(dict(kwargs.get("dev_diagnostics") or {}))  # type: ignore[arg-type]
                return orig_build_prompt(**kwargs)  # type: ignore[arg-type]

            env_on = {"RSI_100X_V3": "1"}
            with (
                mock.patch.dict(os.environ, env_on, clear=False),
                mock.patch.object(mrc, "build_meta_mutation_prompt", side_effect=_capture_prompt_v3),
            ):
                os.environ.pop("RSI_META_FAILURE_TARGETED", None)
                rc_on = oems.main(
                    [
                        "propose-meta-mutation",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws_v3),
                        "--endpoint",
                        "http://127.0.0.1:1/v1",
                        "--ca-state-dir",
                        str(ca_sd),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_on, 0)
            prop_v3 = json.loads((ws_v3 / "meta_mutation_proposal.json").read_text(encoding="utf-8"))
            self.assertEqual(prop_v3["screening_source"], "dev_unsolved_hard_miss")
            self.assertIsNotNone(prop_v3["failure_targeted_diag"])
            self.assertEqual(prop_v3["failure_targeted_diag"]["unsolved_task_ids"], ["dev_h0"])
            self.assertEqual(
                prop_v3["failure_targeted_diag"]["error_histogram"],
                {"E_R2N_OVERFLOW_BOUNDARY": 1},
            )
            self.assertEqual(
                captured_v3[0]["parent_unsolved_error_histogram"],
                {"E_R2N_OVERFLOW_BOUNDARY": 1},
            )
            self.assertEqual(len(captured_v3[0]["parent_unsolved_top_errors"]), 1)

    def test_failure_targeted_screening_reuses_ca_cache_and_skips_parent_reeval(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v3-screen-cache-") as td:
            tdir = Path(td)
            hist_ep1 = tdir / "meta_epoch_045"
            hist_ep2 = tdir / "meta_epoch_046"
            cur_ws = tdir / "meta_epoch_052"
            hist_ep1.mkdir()
            hist_ep2.mkdir()
            cur_ws.mkdir()

            rows = [_make_frontier_row(f"dev_s{i}", f"noble_s{i}") for i in range(6)]
            # Spread across 2 historical epochs so `max_per_epoch=4` includes all 6 tasks
            (hist_ep1 / "frontier_dev.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows[:3]) + "\n", encoding="utf-8"
            )
            (hist_ep2 / "frontier_dev.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows[3:]) + "\n", encoding="utf-8"
            )

            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st = oel.ChampionState(
                generation=2,
                epoch_id="epoch_screen_v3",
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
            )

            parent_src = mrc.DEFAULT_META_PROGRAM_SOURCE
            parent_sb = mrc.MetaProgramSandbox(parent_src)
            parent_digest = hashlib.sha256(parent_src.encode("utf-8")).hexdigest()
            cand0_src = (
                parent_src
                + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
                + "    return [{'mode': 'patch', 'temperature': 0.0, 'feedback': 'CAND0_ATTEMPT'}]\n"
            )
            cand1_src = (
                parent_src
                + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
                + "    return [{'mode': 'patch', 'temperature': 0.0, 'feedback': 'WIN_TOKEN_CAND1'}]\n"
            )
            cand0_smoke = mrc.MetaProgramSandbox(cand0_src).run_self_test_battery()
            cand1_smoke = mrc.MetaProgramSandbox(cand1_src).run_self_test_battery()

            # Pre-populate CA cache for all 6 tasks: s0, s1 solved by parent; s2..s5 UNSOLVED by parent!
            cache = csc.VerifiedCaStepCache(tdir / ".ca_meta_step_cache")
            fake_noble_bin = str(tdir / "nonexistent-noble-bin")
            ver_digest = oems._noble_verifier_digest(fake_noble_bin)
            for idx, r in enumerate(rows):
                task = oems._DevFrontierMetaTask(r)
                prompt = task.format_prompt()
                t0_seed = oems._stable_task_seed(task.task_id)
                g0_text = f"```rust\npub fn {r['fn_name']}() -> i64 {{ 0 }}\n```"
                err0 = "E_EVAL_WRONG_RETURN: case 0: expected 2, got 0"
                t0_k = csc.canonical_eval_cache_key(
                    model_id=st.base_model_id,
                    adapter_id="meta_turn0_base",
                    adapter_sha256=st.base_model_id,
                    task_id=task.task_id,
                    prompt_text=prompt,
                    decode_cap=oems.resolve_meta_max_tokens(),
                    temperature=0.0,
                    seed=t0_seed,
                    verifier_id=f"noble-rust-to-nssa:{ver_digest}",
                    extra_salt="turn0",
                    split="dev",
                )
                cache.put(
                    t0_k,
                    {
                        "ok0": False,
                        "g0_code_fenced": g0_text,
                        "err0": err0,
                        "adapter_id": "meta_turn0_base",
                        "task_id": task.task_id,
                        "split": "dev",
                        "elapsed_secs": 4.0,
                    },
                )
                t0_sha = hashlib.sha256(f"{g0_text}\x00{err0}".encode("utf-8")).hexdigest()[:16]
                p_k = csc.canonical_eval_cache_key(
                    model_id=st.base_model_id,
                    adapter_id=f"meta_parent:{parent_digest[:16]}",
                    adapter_sha256=parent_digest,
                    task_id=task.task_id,
                    prompt_text=prompt,
                    decode_cap=oems.resolve_meta_max_tokens(),
                    temperature=0.0,
                    seed=t0_seed + 1000,
                    verifier_id=f"noble-rust-to-nssa:{ver_digest}",
                    extra_salt=f"b=2:t2=0.350:t0={t0_sha}",
                    split="dev",
                )
                cache.put(
                    p_k,
                    {
                        "solved": idx < 2,
                        "adapter_id": f"meta_parent:{parent_digest[:16]}",
                        "adapter_sha256": parent_digest,
                        "task_id": task.task_id,
                        "split": "dev",
                        "elapsed_secs": 10.0,
                    },
                )

            # Fail loudly if `parent_sb.plan_repair_schedule` is EVER invoked (must be 100% cache hit!)
            def _forbid_parent_repair(*_a: object, **_kw: object) -> object:
                raise AssertionError("M_parent should NOT be re-evaluated when CA cache hits!")

            def _fake_vllm_generate(_ep: str, _mid: str, prompt: str, **_kw: object) -> object:
                if "WIN_TOKEN" in prompt:
                    return SimpleNamespace(text="```rust\n// SOLVED\n```")
                return SimpleNamespace(text="```rust\n// FAIL\n```")

            def _fake_eval(_task: object, raw_text: str, **_kw: object) -> tuple[bool, str]:
                if "// SOLVED" in raw_text:
                    return True, "OK"
                return False, "E_EVAL_WRONG_RETURN: still wrong"

            meta_out: dict[str, object] = {}
            with (
                mock.patch.dict(os.environ, {"RSI_100X_V3": "1"}, clear=False),
                mock.patch.object(parent_sb, "plan_repair_schedule", side_effect=_forbid_parent_repair),
                mock.patch.object(oems.sss, "_vllm_generate", side_effect=_fake_vllm_generate),
                mock.patch.object(oems, "_eval_noble_task_code", side_effect=_fake_eval),
            ):
                os.environ.pop("RSI_META_FAILURE_TARGETED", None)
                best_idx, screen_rows = oems._screen_meta_candidates_on_dev(
                    st=st,
                    parent_sb=parent_sb,
                    candidates=[(cand0_src, cand0_smoke), (cand1_src, cand1_smoke)],
                    endpoint="http://127.0.0.1:1/v1",
                    noble_bin=fake_noble_bin,
                    n_tasks=4,
                    turn1_temp=0.0,
                    turn2_temp=0.35,
                    budget_calls=2,
                    evidence_root=tdir,
                    exclude_ws=cur_ws,
                    parent_digest=parent_digest,
                    screening_meta_out=meta_out,
                )

            self.assertEqual(meta_out["screening_source"], "dev_unsolved_hard_miss")
            # Every single screened task must be from the 4 parent-unsolved tasks (s2..s5)
            self.assertEqual(set(meta_out["screen_task_ids"]), {"dev_s2", "dev_s3", "dev_s4", "dev_s5"})  # type: ignore[arg-type]
            # 4 Turn-0 hits + 4 M_parent hits = 8 CA cache hits, 0 misses!
            self.assertEqual(meta_out["ca_step_cache"]["hits"], 8)  # type: ignore[index]
            self.assertEqual(meta_out["ca_step_cache"]["misses"], 0)  # type: ignore[index]
            # Candidate 1 recovered all 4 unsolved tasks while M_parent recovered 0 -> winner is 1!
            self.assertEqual(best_idx, 1)
            self.assertEqual(screen_rows[0]["wins"], 0)
            self.assertEqual(screen_rows[1]["wins"], 4)
            self.assertEqual(screen_rows[1]["losses"], 0)

    def test_eval_noble_task_code_uses_stream_client_and_falls_back_cleanly(self) -> None:
        task = oems._DevFrontierMetaTask(_make_frontier_row("dev_stream_01", "noble_stream_01"))

        class _OkStream:
            def __init__(self) -> None:
                self.calls = 0

            def eval_one(self, req: dict[str, object]) -> dict[str, object]:
                self.calls += 1
                return {"ok": True, "cases_passed": len(req["cases"]), "cases_total": len(req["cases"])}  # type: ignore[arg-type]

        ok_client = _OkStream()
        with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must not be called on stream hit")):
            ok, err = oems._eval_noble_task_code(
                task,
                "```rust\npub fn noble_stream_01() -> i64 { 2 }\n```",
                noble_bin="/nonexistent",
                stream_client=ok_client,
            )
        self.assertTrue(ok)
        self.assertEqual(err, "OK")
        self.assertEqual(ok_client.calls, 1)

        # Broken stream client falls back seamlessly to subprocess.run
        class _BrokenStream:
            def eval_one(self, _req: dict[str, object]) -> dict[str, object]:
                raise RuntimeError("pipe closed")

        fake_cp = SimpleNamespace(
            stdout=json.dumps({"ok": False, "error_code": "E_EVAL_WRONG_RETURN", "first_failure": "got 0"}),
            stderr="",
        )
        with mock.patch("subprocess.run", return_value=fake_cp) as m_sub:
            ok2, err2 = oems._eval_noble_task_code(
                task,
                "```rust\npub fn noble_stream_01() -> i64 { 0 }\n```",
                noble_bin="/fake/noble",
                stream_client=_BrokenStream(),
            )
        self.assertFalse(ok2)
        self.assertIn("E_EVAL_WRONG_RETURN", err2)
        self.assertEqual(m_sub.call_count, 1)

        # Stage-0 R2: Real `ThreadSafeNobleVerifierPool` must work without calling subprocess.run!
        import shift_left_verifier as slv

        pool_calls = 0

        class _MockStreamWorker:
            def __enter__(self) -> "_MockStreamWorker":
                return self

            def __exit__(self, *_a: object) -> None:
                pass

            def eval_one(self, req: dict[str, object]) -> dict[str, object]:
                nonlocal pool_calls
                pool_calls += 1
                return {"ok": True, "cases_passed": len(req["cases"]), "cases_total": len(req["cases"])}  # type: ignore[arg-type]

            def close(self) -> None:
                pass

        with slv.ThreadSafeNobleVerifierPool(
            noble_bin=Path("/nonexistent"),
            max_workers=2,
            stream_client_factory=lambda _p: _MockStreamWorker(),
        ) as vpool:
            with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must not be called with vpool")):
                ok3, err3 = oems._eval_noble_task_code(
                    task,
                    "```rust\npub fn noble_stream_01() -> i64 { 2 }\n```",
                    noble_bin="/nonexistent",
                    stream_client=vpool,
                )
        self.assertTrue(ok3)
        self.assertEqual(err3, "OK")
        self.assertEqual(pool_calls, 1)

    def test_stage0_b3_screening_is_readonly_on_ca_cache_and_excludes_screen_tasks_from_gate(self) -> None:
        """Concurrent screening MUST NOT `.put()` into `.ca_meta_step_cache` and `screen_task_ids`
        must be excluded from `eval-and-gate-meta`'s gating bench."""
        import inspect

        screen_src = inspect.getsource(oems._screen_meta_candidates_on_dev)
        self.assertNotIn("screen_ca_cache.put(", screen_src)
        eval_src = inspect.getsource(oems.cmd_eval_and_gate_meta)
        self.assertIn("excluded_screen_ids", eval_src)
        self.assertIn("excluded_screen_task_ids", eval_src)


if __name__ == "__main__":
    unittest.main()
