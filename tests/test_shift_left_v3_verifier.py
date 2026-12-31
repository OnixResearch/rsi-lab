"""Unit & live-CLI tests for `tools/nemotron-rsi/shift_left_verifier.py` (`100x RSI v3`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"))

import noble_ca_bridge as nca  # noqa: E402
from noble_eval_batch import DEFAULT_NOBLE_BIN  # noqa: E402
import shift_left_verifier as slv  # noqa: E402


class ResolveProposalMaxTokensTests(unittest.TestCase):
    def test_v3_default_and_legacy_default(self) -> None:
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V3": "1"}), 3072)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={"RSI_100X_V3": "0"}), 8192)
        self.assertEqual(slv.resolve_proposal_max_tokens(env={}), 8192)
        self.assertEqual(
            slv.resolve_proposal_max_tokens(default_v3=2560, default_legacy=6144, env={"RSI_100X_V3": "1"}),
            2560,
        )
        self.assertEqual(
            slv.resolve_proposal_max_tokens(default_v3=2560, default_legacy=6144, env={}),
            6144,
        )

    def test_explicit_override_clamped_and_env_read(self) -> None:
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_PROPOSE_MAX_TOKENS": "4096", "RSI_100X_V3": "1"}),
            4096,
        )
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_PROPOSE_MAX_TOKENS": "256"}),
            1024,
        )
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_PROPOSE_MAX_TOKENS": "-50"}),
            1024,
        )
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_PROPOSE_MAX_TOKENS": "32768"}),
            8192,
        )
        self.assertEqual(
            slv.resolve_proposal_max_tokens(env={"RSI_PROPOSE_MAX_TOKENS": "not_an_int", "RSI_100X_V3": "1"}),
            3072,
        )

        with mock.patch.dict(os.environ, {"RSI_100X_V3": "1"}, clear=False):
            os.environ.pop("RSI_PROPOSE_MAX_TOKENS", None)
            self.assertEqual(slv.resolve_proposal_max_tokens(), 3072)


class ThreadSafeNobleVerifierPoolMockedTests(unittest.TestCase):
    def test_automatic_worker_respawn_on_broken_pipe(self) -> None:
        spawn_count = 0

        class FlakyOnceStreamClient:
            def __init__(self, _noble_bin: Path) -> None:
                nonlocal spawn_count
                spawn_count += 1
                self.instance_id = spawn_count
                self.closed = False

            def __enter__(self) -> "FlakyOnceStreamClient":
                return self

            def eval_one(self, req: dict[str, object]) -> dict[str, object]:
                if self.instance_id == 1:
                    raise BrokenPipeError("simulated stream broken pipe")
                return {
                    "ok": True,
                    "fn_name": req["fn_name"],
                    "cases_passed": len(req["cases"]),  # type: ignore[arg-type]
                    "cases_total": len(req["cases"]),  # type: ignore[arg-type]
                }

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                self.closed = True

        with slv.ThreadSafeNobleVerifierPool(
            max_workers=2,
            stream_client_factory=FlakyOnceStreamClient,
        ) as pool:
            ok, err, meta = pool.eval_one(
                "pub fn f(a: u64) -> i64 { return a as i64; }",
                "f",
                require_ct=False,
                require_pre_count=0,
                cases=[{"args": [{"u64": 7}], "expected_ret": 7}],
            )
            self.assertTrue(ok)
            self.assertEqual(err, "OK")
            self.assertEqual(meta["mode"], "stream")
            self.assertTrue(meta["respawned"])
            self.assertEqual(spawn_count, 2)

            # Second call reuses the healthy respawned worker without spawning a 3rd.
            ok2, err2, meta2 = pool.eval_one(
                "pub fn f(a: u64) -> i64 { return a as i64; }",
                "f",
                require_ct=False,
                require_pre_count=0,
                cases=[{"args": [{"u64": 9}], "expected_ret": 9}],
            )
            self.assertTrue(ok2)
            self.assertEqual(err2, "OK")
            self.assertEqual(meta2["mode"], "stream")
            self.assertFalse(meta2["respawned"])
            self.assertEqual(spawn_count, 2)
            st = pool.stats()
            self.assertEqual(st["stream_calls"], 2)
            self.assertEqual(st["respawns"], 1)
            self.assertEqual(st["subprocess_fallbacks"], 0)

    def test_subprocess_eval_json_fallback_when_stream_fails(self) -> None:
        class AlwaysDeadStreamClient:
            def __init__(self, _noble_bin: Path) -> None:
                pass

            def __enter__(self) -> "AlwaysDeadStreamClient":
                return self

            def eval_one(self, _req: dict[str, object]) -> dict[str, object]:
                raise RuntimeError("noble-rust-to-nssa --stream closed unexpectedly")

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                pass

        fake_stdout = json.dumps(
            {
                "ok": False,
                "error_code": "E_EVAL_WRONG_RETURN",
                "first_failure": "case 0: expected ret 10, got 7",
            }
        )
        fake_cp = subprocess.CompletedProcess(
            args=["/fake/noble-rust-to-nssa", "eval-json"],
            returncode=0,
            stdout=fake_stdout,
            stderr="",
        )

        with mock.patch.object(slv.subprocess, "run", return_value=fake_cp) as mocked_run:
            with slv.ThreadSafeNobleVerifierPool(
                noble_bin=Path("/fake/noble-rust-to-nssa"),
                max_workers=2,
                stream_client_factory=AlwaysDeadStreamClient,
            ) as pool:
                ok, err, meta = pool.eval_one(
                    "pub fn f(a: u64) -> i64 { return a as i64; }",
                    "f",
                    require_ct=True,
                    require_pre_count=2,
                    cases=[{"args": [{"u64": 7}], "expected_ret": 10}],
                )
                self.assertFalse(ok)
                self.assertIn("E_EVAL_WRONG_RETURN", err)
                self.assertEqual(meta["mode"], "subprocess")
                self.assertEqual(pool.stats()["subprocess_fallbacks"], 1)

            mocked_run.assert_called_once()
            cmd = mocked_run.call_args[0][0]
            self.assertEqual(cmd, ["/fake/noble-rust-to-nssa", "eval-json"])
            sent_payload = json.loads(mocked_run.call_args.kwargs["input"])
            self.assertEqual(sent_payload["fn_name"], "f")
            self.assertTrue(sent_payload["require_ct"])
            self.assertEqual(sent_payload["max_nssa_branches"], 0)
            self.assertEqual(sent_payload["require_pre_count"], 2)

    def test_fastvc_guard_graceful_skip_when_binary_absent_and_reject_in_pool(self) -> None:
        # Missing binary fails gracefully without raising.
        skipped = slv.run_fastvc_guard_if_available(
            "fn f(%a: i64) {}",
            ca_bin="/nonexistent/path/to/rsi-noble-ca",
        )
        self.assertFalse(skipped["available"])
        self.assertTrue(skipped["ok"])
        self.assertTrue(skipped["skipped"])

        # When guard_nssa_fastvc rejects, pool returns mode="fastvc_reject" without calling stream.
        stream_called = False

        class MustNotRunStreamClient:
            def __init__(self, _noble_bin: Path) -> None:
                pass

            def __enter__(self) -> "MustNotRunStreamClient":
                return self

            def eval_one(self, _req: dict[str, object]) -> dict[str, object]:
                nonlocal stream_called
                stream_called = True
                return {"ok": True}

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                pass

        bad_guard = {
            "available": True,
            "ok": False,
            "skipped": False,
            "reason": "checked",
            "error": "E_FASTVC_REJECT:E_SW_PARSE:line 0",
            "report": {"schema": "noble.guard-nssa.v1", "ok": False},
            "elapsed_ms": 4.2,
        }
        with mock.patch.object(slv, "run_fastvc_guard_if_available", return_value=bad_guard):
            with slv.ThreadSafeNobleVerifierPool(
                max_workers=2,
                stream_client_factory=MustNotRunStreamClient,
            ) as pool:
                ok, err, meta = pool.eval_one(
                    "pub fn f(a: u64) -> i64 { return a as i64; }",
                    "f",
                    require_ct=False,
                    require_pre_count=0,
                    cases=[],
                    nssa_text="not valid nssa {{{",
                )
                self.assertFalse(ok)
                self.assertIn("E_FASTVC_REJECT", err)
                self.assertEqual(meta["mode"], "fastvc_reject")
                self.assertFalse(stream_called)
                self.assertEqual(pool.stats()["fastvc_rejects"], 1)


class ThreadSafeNobleVerifierPoolLiveTests(unittest.TestCase):
    def test_live_stream_pool_concurrent_ok_and_fail(self) -> None:
        if not DEFAULT_NOBLE_BIN.is_file():
            self.skipTest("noble-rust-to-nssa not installed")

        ok_src = "/// @post ret >= 0\npub fn f(a: u64) -> i64 { return a as i64; }"
        bad_loop_src = "pub fn f(a: u64) -> i64 { while a > 0u64 {} return 0i64; }"
        jobs = [
            (ok_src, [{"args": [{"u64": i}], "expected_ret": i}], True, "OK")
            for i in range(1, 9)
        ] + [
            (bad_loop_src, [{"args": [{"u64": 5}], "expected_ret": 5}], False, "E_R2N_UNBOUNDED_LOOP_FORBIDDEN"),
            (ok_src, [{"args": [{"u64": 19}], "expected_ret": 99}], False, "E_EVAL_WRONG_RETURN"),
        ]

        with slv.ThreadSafeNobleVerifierPool(noble_bin=DEFAULT_NOBLE_BIN, max_workers=4) as pool:
            def _run(item: tuple[str, list[dict[str, object]], bool, str]) -> tuple[bool, str, dict[str, object], bool, str]:
                src, cases, exp_ok, exp_substr = item
                ok, err, meta = pool.eval_one(
                    src,
                    "f",
                    require_ct=False,
                    require_pre_count=0,
                    cases=cases,
                )
                return ok, err, meta, exp_ok, exp_substr

            with ThreadPoolExecutor(max_workers=6) as ex:
                results = list(ex.map(_run, jobs))

            for ok, err, meta, exp_ok, exp_substr in results:
                self.assertEqual(ok, exp_ok, msg=f"err={err}, meta={meta}")
                self.assertIn(exp_substr, err)
                self.assertEqual(meta["mode"], "stream")

            st = pool.stats()
            self.assertEqual(st["stream_calls"], len(jobs))
            self.assertEqual(st["subprocess_fallbacks"], 0)
            self.assertLessEqual(st["live_workers"], 4)

    def test_live_fastvc_guard_on_transpiled_and_invalid_nssa(self) -> None:
        ca_bin = nca.discover_rsi_noble_ca_bin()
        if not DEFAULT_NOBLE_BIN.is_file() or not ca_bin:
            self.skipTest("noble-rust-to-nssa or rsi-noble-ca not installed")

        with tempfile.TemporaryDirectory(prefix="test_fastvc_") as td:
            rs = Path(td) / "f.rs"
            nssa = Path(td) / "f.nssa"
            rs.write_text("/// @post ret >= 0\npub fn f(a: u64) -> i64 { return a as i64; }\n", encoding="utf-8")
            cp = subprocess.run(
                [str(DEFAULT_NOBLE_BIN), "transpile", str(rs), str(nssa)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, msg=cp.stderr)
            good_res = slv.run_fastvc_guard_if_available(nssa.read_text(encoding="utf-8"), label="f.nssa")
            self.assertTrue(good_res["available"])
            self.assertTrue(good_res["ok"])
            self.assertFalse(good_res["skipped"])

        bad_res = slv.run_fastvc_guard_if_available("not valid nssa {{{", label="bad.nssa")
        self.assertTrue(bad_res["available"])
        self.assertFalse(bad_res["ok"])
        self.assertIn("E_FASTVC_REJECT", bad_res["error"])


class PreExpansionGoldilocksTriageTests(unittest.TestCase):
    def test_build_pre_expansion_probe_plan_domain_diverse_and_filtered(self) -> None:
        novel_rows = [
            {"task_id": "py_1", "family_id": "py_1", "domain": "python_dp", "modality": "python_algo_verified"},
            {"task_id": "c1", "family_id": "c1", "domain": "ct_crypto_fold", "modality": "noble_v3", "ref_code_source": "pub fn f() {}"},
            {"task_id": "c2", "family_id": "c2", "domain": "ct_crypto_fold", "modality": "noble_v3", "ref_code_source": "pub fn f() {}"},
            {"task_id": "c_dup", "family_id": "c1", "domain": "ct_crypto_fold", "modality": "noble_v3", "ref_code_source": "pub fn f() {}"},
            {"task_id": "empty_ref", "family_id": "empty_ref", "domain": "ct_crypto_fold", "modality": "noble_v3", "ref_code_source": ""},
            {"task_id": "w1", "family_id": "w1", "domain": "wire_frame_codec", "modality": "noble_v3", "ref_code_source": "pub fn w() {}"},
            {"task_id": "w2", "family_id": "w2", "domain": "wire_frame_codec", "modality": "noble_v3", "ref_code_source": "pub fn w() {}"},
            {"task_id": "d1", "family_id": "d1", "domain": "fixed_point_dsp", "modality": "noble_v3", "ref_code_source": "pub fn d() {}"},
            {"task_id": "b1", "family_id": "b1", "domain": "bitvec_index_scan", "modality": "noble_v3", "ref_code_source": "pub fn b() {}"},
        ]
        plan = slv.build_pre_expansion_probe_plan(
            novel_rows,
            max_probe_families=5,
            probe_variants_per_family=2,
            max_select=3,
        )
        self.assertEqual(len(plan), 5)
        # First 4 items must span all 4 distinct Noble domains in first-seen order!
        self.assertEqual(
            [p["family_id"] for p in plan],
            ["c1", "w1", "d1", "b1", "c2"],
        )
        self.assertEqual([p["probe_index"] for p in plan], [0, 1, 2, 3, 4])
        for entry in plan:
            self.assertEqual(entry["probe_variants"], 2)
            self.assertEqual(entry["probe_split"], "DEV_ONLY")
            self.assertEqual(entry["max_select_target"], 3)

        # Deterministic repeatability
        plan2 = slv.build_pre_expansion_probe_plan(
            novel_rows,
            max_probe_families=5,
            probe_variants_per_family=2,
            max_select=3,
        )
        self.assertEqual(plan, plan2)

    def test_select_post_triage_families_ranks_goldilocks_and_emits_telemetry(self) -> None:
        probe_records = [
            # Saturated (2/2) -> should be dropped
            {"probe_index": 0, "family_id": "sat_ct", "domain": "ct_crypto_fold", "probe_total": 2, "turn0_hits": 2, "compile_ok_count": 2},
            # Goldilocks (1/2) -> should be selected
            {"probe_index": 1, "family_id": "gold_wire", "domain": "wire_frame_codec", "probe_total": 2, "turn0_hits": 1, "compile_ok_count": 2},
            # Goldilocks (1/2) -> should be selected
            {"probe_index": 2, "family_id": "gold_dsp", "domain": "fixed_point_dsp", "probe_total": 2, "turn0_hits": 1, "compile_ok_count": 1},
            # Dead (0/2, compile_ok=0) -> should be dropped
            {"probe_index": 3, "family_id": "dead_wal", "domain": "atomic_wal_state", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 0},
            # Goldilocks (1/2) -> should be selected
            {"probe_index": 4, "family_id": "gold_bitvec", "domain": "bitvec_index_scan", "probe_total": 2, "turn0_hits": 1, "compile_ok_count": 2},
            # Saturated (2/2) -> should be dropped
            {"probe_index": 5, "family_id": "sat_sched", "domain": "graph_queue_sched", "probe_total": 2, "turn0_hits": 2, "compile_ok_count": 2},
        ]
        selected, telemetry = slv.select_post_triage_families(probe_records, max_select=3)

        self.assertEqual(len(selected), 3)
        self.assertEqual(
            telemetry["selected_family_ids"],
            ["gold_wire", "gold_dsp", "gold_bitvec"],
        )
        self.assertEqual(telemetry["probed_count"], 6)
        self.assertEqual(telemetry["goldilocks_hits_count"], 3)
        self.assertEqual(telemetry["saturated_dropped"], 2)
        self.assertEqual(telemetry["dead_dropped"], 1)
        self.assertEqual(telemetry["goldilocks_dropped"], 0)
        self.assertEqual(telemetry["selected_count"], 3)

    def test_select_post_triage_families_empty_input(self) -> None:
        selected, telemetry = slv.select_post_triage_families([], max_select=3)
        self.assertEqual(selected, [])
        self.assertEqual(telemetry["probed_count"], 0)
        self.assertEqual(telemetry["goldilocks_hits_count"], 0)
        self.assertEqual(telemetry["saturated_dropped"], 0)
        self.assertEqual(telemetry["dead_dropped"], 0)
        self.assertEqual(telemetry["selected_family_ids"], [])


if __name__ == "__main__":
    unittest.main()
