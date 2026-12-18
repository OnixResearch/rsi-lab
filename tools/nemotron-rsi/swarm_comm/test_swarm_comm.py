"""Comprehensive unit tests for `tools/nemotron-rsi/swarm_comm` (NWSP-1 + noble-ssa/0).

Covers:
1. NWSP-1 protocol round-trips (JSON <=256 B and U1-Typed <=64 B) and all
   adversarial wire firewall attacks with exact `E_WIRE_*` error codes.
2. Exact 64-bit BitVec `noble-ssa/0` parser, SSA checker, interpreter, and
   128-vector public-vs-hidden spec-oracle verifier (`E_SSA_*`).
3. Full 3-role + Weight-Editor/Coordinator offline swarm loop (sync, async,
   strict U1 <=64 B, transient fault retry, fail-closed hidden-guard, and
   live localhost HTTP mock for `OpenAICompatBackend`).
4. Curriculum generator & verifier (`>=120` DEV_BOOTSTRAP, `>=32` EVAL_SWARM,
   0% train/eval overlap, SHA-256 manifest integrity).
"""

from __future__ import annotations

import asyncio
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

# Support running both via `python3 -m unittest discover -s tools/nemotron-rsi/swarm_comm`
# and via package import from `tools/nemotron-rsi`.
_PKG_PARENT = str(Path(__file__).resolve().parent.parent)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from swarm_comm.curriculum import (  # noqa: E402
    DEV_FAMILIES,
    EVAL_FAMILIES,
    generate_seed_curriculum,
    verify_curriculum_dir,
)
from swarm_comm.noble_ssa_verifier import (  # noqa: E402
    E_SSA_BAD_OP,
    E_SSA_HIDDEN_FAIL,
    E_SSA_MISSING_RET,
    E_SSA_NONE,
    E_SSA_PARSE,
    E_SSA_PUBLIC_FAIL,
    E_SSA_REDEF,
    E_SSA_UNDEF_VAR,
    I64_MAX,
    I64_MIN,
    bv64_add,
    bv64_mul,
    bv64_sub,
    eval_noble_ssa,
    make_noble_ssa_verifier,
    parse_noble_ssa,
    verify_noble_ssa,
    verify_with_noble_cli,
)
from swarm_comm.protocol import (  # noqa: E402
    DEFAULT_MAX_WIRE_BYTES,
    E_WIRE_BAD_OP,
    E_WIRE_MALFORMED,
    E_WIRE_MISSING_FIELD,
    E_WIRE_OVERSIZED,
    E_WIRE_SCHEMA_VIOLATION,
    STRICT_U1_MAX_WIRE_BYTES,
    WireError,
    WireFrame,
    encode_frame,
    parse_frame_strict,
    validate_frame,
)
from swarm_comm.runtime import (  # noqa: E402
    DeterministicMockBackend,
    NemotronSwarmOrchestrator,
    OpenAICompatBackend,
    SwarmConfig,
    SwarmTask,
)


class TestNWSP1Protocol(unittest.TestCase):
    """Protocol schema, round-trips, and fail-closed adversarial firewall."""

    def test_all_seven_opcodes_json_and_u1_roundtrip(self) -> None:
        sha64 = "a1b2c3d4" * 8
        frames = [
            WireFrame("CLAIM", "scout", "t1", {"scope": "f.nssa", "nonce": "n1"}),
            WireFrame(
                "DIAG",
                "verifier",
                "t1",
                {
                    "err": E_SSA_PUBLIC_FAIL,
                    "test_idx": 0,
                    "cause": "sub",
                    "summary": "bad",
                },
            ),
            WireFrame(
                "PATCH_HINT",
                "patcher",
                "t1",
                {"target": "%out", "action": "replace", "old": "i64.or", "new": "i64.xor"},
            ),
            WireFrame(
                "COUNTEREXAMPLE",
                "verifier",
                "t1",
                {"input": "1,2,3", "expected": "4", "actual": "-4"},
            ),
            WireFrame(
                "VERIFY_HASH",
                "verifier",
                "t1",
                {"passed": True, "sha256": sha64, "hidden_ok": True},
            ),
            WireFrame(
                "EDIT_PROPOSAL",
                "weight_editor",
                "g1",
                {
                    "plan_sha256": sha64,
                    "preset": "attn_o_proj",
                    "gain_bp": 350,
                    "risk": "low",
                },
            ),
            WireFrame(
                "VERDICT",
                "coordinator",
                "g1",
                {"decision": "PROMOTE", "reason": "SSA_PASS"},
            ),
        ]

        for frame in frames:
            raw_json = encode_frame(frame, max_bytes=DEFAULT_MAX_WIRE_BYTES, wire_format="json")
            self.assertLessEqual(len(raw_json.encode("utf-8")), DEFAULT_MAX_WIRE_BYTES)
            parsed_json = parse_frame_strict(raw_json, max_bytes=DEFAULT_MAX_WIRE_BYTES)
            self.assertEqual(parsed_json.op, frame.op)
            self.assertEqual(parsed_json.role, frame.role)
            self.assertEqual(parsed_json.task, frame.task)
            self.assertEqual(parsed_json.payload, frame.payload)

            raw_u1 = encode_frame(
                frame,
                max_bytes=STRICT_U1_MAX_WIRE_BYTES,
                wire_format="u1",
                strict_u1=True,
            )
            self.assertLessEqual(
                len(raw_u1.encode("utf-8")),
                STRICT_U1_MAX_WIRE_BYTES,
                f"U1 frame exceeded 64 B: {raw_u1!r}",
            )
            parsed_u1 = parse_frame_strict(
                raw_u1, max_bytes=STRICT_U1_MAX_WIRE_BYTES, strict_u1=True
            )
            self.assertEqual(parsed_u1.op, frame.op)
            self.assertEqual(parsed_u1.role, frame.role)
            self.assertEqual(parsed_u1.task, frame.task)

    def test_adversarial_oversized_rejected(self) -> None:
        big_json = (
            '{"v":1,"op":"DIAG","role":"verifier","task":"t1","err":"E_SSA_PARSE",'
            '"test_idx":0,"cause":"big","summary":"' + ("x" * 200) + '"}'
        )
        self.assertGreater(len(big_json.encode("utf-8")), 256)
        res = validate_frame(big_json, max_bytes=256)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, E_WIRE_OVERSIZED)

        # Strict <=64 B U1 cap rejects valid 85 B JSON frame.
        small_json = encode_frame(
            WireFrame("CLAIM", "scout", "t01", {"scope": "mod/foo.nssa", "nonce": "abc123"})
        )
        self.assertGreater(len(small_json.encode("utf-8")), 64)
        res_u1 = validate_frame(small_json, strict_u1=True)
        self.assertFalse(res_u1.ok)
        self.assertEqual(res_u1.error_code, E_WIRE_OVERSIZED)

        # Strict <=64 B rejects 65-byte U1 record.
        u1_65 = "op=CLAIM r=sc t=t1 sc=" + ("a" * 39) + " n=1"
        self.assertEqual(len(u1_65.encode("utf-8")), 65)
        res_65 = validate_frame(u1_65, strict_u1=True)
        self.assertFalse(res_65.ok)
        self.assertEqual(res_65.error_code, E_WIRE_OVERSIZED)

    def test_adversarial_malformed_rejected(self) -> None:
        malformed_cases = [
            "",
            "   ",
            '{"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"a","nonce":"1"}\n',
            'Sure! {"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"a","nonce":"1"}',
            '```json\n{"v":1,"op":"CLAIM"}\n```',
            '<think>plan</think>{"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"a","nonce":"1"}',
            '{"v":1,"op":"CLAIM","op":"VERDICT","role":"scout","task":"t1","scope":"a","nonce":"1"}',
            '["not", "an", "object"]',
            "{bad json",
            "op=CLAIM  r=sc t=t1 sc=a n=1",  # double space
            "op=CLAIM r=sc r=pt t=t1 sc=a n=1",  # duplicate U1 key
            b"\xff\xfe\xfd",  # invalid UTF-8
        ]
        for raw in malformed_cases:
            res = validate_frame(raw)  # type: ignore[arg-type]
            self.assertFalse(res.ok, f"Expected malformed rejection for {raw!r}")
            self.assertEqual(
                res.error_code,
                E_WIRE_MALFORMED,
                f"Wrong error code for {raw!r}: {res}",
            )

    def test_adversarial_bad_op_and_missing_field(self) -> None:
        bad_op = '{"v":1,"op":"EXEC_SHELL","role":"scout","task":"t1","scope":"a","nonce":"1"}'
        self.assertEqual(validate_frame(bad_op).error_code, E_WIRE_BAD_OP)

        missing_op = '{"v":1,"role":"scout","task":"t1","scope":"a","nonce":"1"}'
        self.assertEqual(validate_frame(missing_op).error_code, E_WIRE_MISSING_FIELD)

        missing_payload = '{"v":1,"op":"VERIFY_HASH","role":"verifier","task":"t1","passed":true}'
        self.assertEqual(validate_frame(missing_payload).error_code, E_WIRE_MISSING_FIELD)

        empty_field = '{"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"","nonce":"1"}'
        self.assertEqual(validate_frame(empty_field).error_code, E_WIRE_MISSING_FIELD)

    def test_adversarial_schema_violations_and_leaks(self) -> None:
        sha64 = "f" * 64
        violations = [
            # Wrong protocol version
            '{"v":2,"op":"CLAIM","role":"scout","task":"t1","scope":"a","nonce":"1"}',
            # Extra smuggled field
            '{"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"a","nonce":"1","inject":"x"}',
            # Invalid role
            '{"v":1,"op":"CLAIM","role":"root_admin","task":"t1","scope":"a","nonce":"1"}',
            # Bool smuggled as int test_idx
            '{"v":1,"op":"DIAG","role":"verifier","task":"t1","err":"E_SSA_PARSE","test_idx":true,"cause":"x","summary":"s"}',
            # DIAG summary > 128 B (still < 256 B total)
            '{"v":1,"op":"DIAG","role":"verifier","task":"t1","err":"E_SSA_PARSE","test_idx":0,"cause":"x","summary":"'
            + ("s" * 130)
            + '"}',
            # Bogus counterexample expected == actual
            '{"v":1,"op":"COUNTEREXAMPLE","role":"verifier","task":"t1","input":"(1,2)","expected":"5","actual":"5"}',
            # Secret token leak
            '{"v":1,"op":"DIAG","role":"scout","task":"t1","err":"E_SSA_PARSE","test_idx":0,"cause":"x","summary":"sk-1234567890abcdef"}',
            # Host-local path leak
            '{"v":1,"op":"CLAIM","role":"scout","task":"t1","scope":"/home/alice/x.nssa","nonce":"1"}',
            # Private IP leak
            '{"v":1,"op":"DIAG","role":"scout","task":"t1","err":"E_SSA_PARSE","test_idx":0,"cause":"x","summary":"192.168.1.42"}',
            # Conversational prose leak
            '{"v":1,"op":"DIAG","role":"scout","task":"t1","err":"E_SSA_PARSE","test_idx":0,"cause":"x","summary":"I think this failed"}',
            # Invalid EditPlan preset
            f'{{"v":1,"op":"EDIT_PROPOSAL","role":"weight_editor","task":"g1","plan_sha256":"{sha64}","preset":"mtp_layers","gain_bp":100,"risk":"low"}}',
            # Short hash in JSON mode
            '{"v":1,"op":"VERIFY_HASH","role":"verifier","task":"t1","passed":true,"sha256":"deadbeef","hidden_ok":true}',
        ]
        for raw in violations:
            res = validate_frame(raw)
            self.assertFalse(res.ok, f"Expected schema rejection for {raw!r}")
            self.assertEqual(
                res.error_code,
                E_WIRE_SCHEMA_VIOLATION,
                f"Wrong error code for {raw!r}: {res}",
            )

        with self.assertRaises(WireError) as ctx:
            parse_frame_strict(violations[0])
        self.assertEqual(ctx.exception.code, E_WIRE_SCHEMA_VIOLATION)


class TestNobleSsaVerifier(unittest.TestCase):
    """Exact BitVec 64 noble-ssa/0 parser, SSA rules, and 128-vector oracle."""

    def test_wave_s6_affine_mix_3_reversed_sub_regression(self) -> None:
        buggy = (
            "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 5\n"
            "  %t1 = i64.add %t0, %b\n"
            "  %out = i64.sub %c, %t1\n"
            "  ret %out\n"
            "}\n"
        )
        fixed = buggy.replace("i64.sub %c, %t1", "i64.sub %t1, %c")
        spec = lambda a, b, c: bv64_sub(bv64_add(bv64_mul(a, 5), b), c)

        rep_bug = verify_noble_ssa(buggy, spec, expected_params=3)
        self.assertFalse(rep_bug.ok)
        self.assertEqual(rep_bug.err_code, E_SSA_PUBLIC_FAIL)
        self.assertEqual(rep_bug.counterexample_input, "(1,2,3)")
        self.assertEqual(rep_bug.expected, "4")
        self.assertEqual(rep_bug.actual, "-4")

        rep_fix = verify_noble_ssa(fixed, spec, expected_params=3)
        self.assertTrue(rep_fix.ok)
        self.assertEqual(rep_fix.err_code, E_SSA_NONE)
        self.assertEqual(rep_fix.public_passed_count, 3)
        self.assertEqual(rep_fix.hidden_passed_count, 125)

    def test_exact_bv64_wrapping_shifts_and_signed_vs_unsigned(self) -> None:
        src = (
            "fn bv_ops(%a: i64, %b: i64) -> i64 {\n"
            "  %s0 = i64.add %a, 1\n"
            "  %s1 = i64.ashr %s0, 65\n"
            "  %s2 = i64.lshr %s0, 65\n"
            "  %cmp = i64.ult %b, %s0\n"
            "  %out = i64.select %cmp, %s1, %s2\n"
            "  ret %out\n"
            "}\n"
        )
        fn = parse_noble_ssa(src)
        # I64_MAX + 1 wraps to I64_MIN (-2^63). Shift by 65 masks to 65 & 63 == 1.
        # ult(1, I64_MIN) is True (1 < 2^63 unsigned), so selects ashr(I64_MIN, 1) == -2^62.
        res_signed = eval_noble_ssa(fn, (I64_MAX, 1))
        self.assertEqual(res_signed, -(1 << 62))
        # ult(-1, I64_MIN) is False (2^64-1 < 2^63 is false), selects lshr(I64_MIN, 1) == +2^62.
        res_unsigned = eval_noble_ssa(fn, (I64_MAX, -1))
        self.assertEqual(res_unsigned, 1 << 62)

    def test_all_static_ssa_error_codes(self) -> None:
        spec = lambda a, b: bv64_add(a, b)
        cases = [
            (E_SSA_PARSE, "not a function"),
            (
                E_SSA_REDEF,
                "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.add %a, %b\n  %t0 = i64.sub %t0, 1\n  ret %t0\n}\n",
            ),
            (
                E_SSA_UNDEF_VAR,
                "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.add %a, %missing\n  ret %t0\n}\n",
            ),
            (
                E_SSA_BAD_OP,
                "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.fdiv %a, %b\n  ret %t0\n}\n",
            ),
            (
                E_SSA_MISSING_RET,
                "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.add %a, %b\n}\n",
            ),
        ]
        for expected_code, src in cases:
            rep = verify_noble_ssa(src, spec, expected_params=2)
            self.assertFalse(rep.ok)
            self.assertEqual(rep.err_code, expected_code, f"Mismatch for {src!r}: {rep}")

    def test_hidden_test_overfit_firewall_leaks_zero_hidden_vectors(self) -> None:
        # Public vectors all have %a >= 0, while hidden includes %a = -1 & I64_MIN.
        # Candidate uses lshr instead of ashr: passes public, fails hidden!
        pub = ((8, 1), (16, 2), (32, 3))
        hid = ((-8, 1), (I64_MIN, 2), (0, 1))
        overfit_ssa = (
            "fn shift_fn(%a: i64, %b: i64) -> i64 {\n"
            "  %out = i64.lshr %a, %b\n"
            "  ret %out\n"
            "}\n"
        )
        spec = lambda a, b: (a >> (b & 63))
        rep = verify_noble_ssa(
            overfit_ssa,
            spec,
            expected_params=2,
            public_vectors=pub,
            hidden_vectors=hid,
        )
        self.assertFalse(rep.ok)
        self.assertTrue(rep.public_passed)
        self.assertFalse(rep.hidden_passed)
        self.assertEqual(rep.err_code, E_SSA_HIDDEN_FAIL)
        # Strict public-vs-hidden firewall: NEVER expose hidden inputs/outputs.
        self.assertEqual(rep.counterexample_input, "")
        self.assertEqual(rep.expected, "")
        self.assertEqual(rep.actual, "")

    def test_alpha_normalized_sha256_and_cli_hook_readonly(self) -> None:
        s1 = "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.add %a, %b\n  ret %t0\n}\n"
        s2 = "fn g(%x: i64, %y: i64) -> i64 {\n  %z = i64.add %x, %y\n  ret %z\n}\n"
        self.assertEqual(
            parse_noble_ssa(s1).alpha_normalized_sha256(),
            parse_noble_ssa(s2).alpha_normalized_sha256(),
        )
        cli_res = verify_with_noble_cli(s1, binary_path="/nonexistent/noble-bin")
        self.assertFalse(cli_res["invoked"])
        self.assertEqual(cli_res["noble_repo_writes"], 0)


class TestSwarmOrchestratorRuntime(unittest.TestCase):
    """End-to-end 3-role + Weight-Editor/Coordinator offline loop tests."""

    def _make_affine_task(self) -> tuple[SwarmTask, object]:
        buggy = (
            "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 5\n"
            "  %t1 = i64.add %t0, %b\n"
            "  %out = i64.sub %c, %t1\n"
            "  ret %out\n"
            "}\n"
        )
        task = SwarmTask(
            task_id="ssa01",
            spec="(5 * a + b) - c",
            scope="affine.nssa",
            initial_code=buggy,
            edit_plan_sha256="b" * 64,
            edit_preset="attn_o_proj",
            expected_gain_bp=320,
            expected_risk="low",
            mock_fix_old="i64.sub %c, %t1",
            mock_fix_new="i64.sub %t1, %c",
            mock_target="%out:L4",
        )
        spec = lambda a, b, c: bv64_sub(bv64_add(bv64_mul(a, 5), b), c)
        return task, make_noble_ssa_verifier(spec, expected_params=3)

    def test_full_3role_plus_weight_editor_sync_and_async(self) -> None:
        task, verifier = self._make_affine_task()
        orch = NemotronSwarmOrchestrator(
            DeterministicMockBackend(),
            SwarmConfig(max_wire_bytes=256, max_repair_rounds=3),
        )
        rec = orch.run_episode(task, verifier=verifier)  # type: ignore[arg-type]
        self.assertTrue(rec.public_passed)
        self.assertTrue(rec.hidden_passed)
        self.assertEqual(rec.final_decision, "PROMOTE")
        self.assertEqual(rec.metrics.rejected_frames, 0)
        self.assertLessEqual(rec.metrics.max_accepted_wire_bytes, 256)
        ops = [f["op"] for f in rec.accepted_frames]
        self.assertEqual(
            ops,
            [
                "CLAIM",
                "DIAG",
                "COUNTEREXAMPLE",
                "PATCH_HINT",
                "PATCH_HINT",
                "VERIFY_HASH",
                "EDIT_PROPOSAL",
                "VERDICT",
            ],
        )

        # Verify async batch execution matches deterministically.
        async_recs = asyncio.run(
            orch.arun_batch([task, task], verifier=verifier, max_concurrency=2)  # type: ignore[arg-type]
        )
        self.assertEqual(len(async_recs), 2)
        for ar in async_recs:
            self.assertTrue(ar.public_passed and ar.hidden_passed)
            self.assertEqual(ar.final_decision, "PROMOTE")

    def test_live_mode_omits_mock_fix_keys_sync_and_async(self) -> None:
        buggy = (
            "fn affine_live(%a: i64, %b: i64, %c: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 5\n"
            "  %t1 = i64.add %t0, %b\n"
            "  %out = i64.sub %c, %t1\n"
            "  ret %out\n"
            "}\n"
        )
        live_task = SwarmTask(
            task_id="live01",
            spec="(5 * a + b) - c\n" + buggy,
            scope="live.nssa",
            initial_code=buggy,
            # Live mode: empty mock_fix_old / mock_fix_new!
            mock_fix_old="",
            mock_fix_new="",
        )
        spec = lambda a, b, c: bv64_sub(bv64_add(bv64_mul(a, 5), b), c)
        verifier = make_noble_ssa_verifier(spec, expected_params=3)

        seen_payloads: list[dict[str, object]] = []
        base_mock = DeterministicMockBackend()

        class _CapturingLiveBackend:
            def complete(self, role, messages, *, max_tokens=128, temperature=0.0, seed=None):
                payload = json.loads(messages[-1]["content"])
                seen_payloads.append(payload)
                if payload.get("expected_op") == "PATCH_HINT":
                    frame = WireFrame(
                        op="PATCH_HINT",
                        role=role,
                        task=str(payload["task_id"]),
                        payload={
                            "target": "%out:L4",
                            "action": "replace",
                            "old": "i64.sub %c, %t1",
                            "new": "i64.sub %t1, %c",
                        },
                    )
                    return base_mock.complete(
                        role,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        seed=seed,
                    ).__class__(content=encode_frame(frame), latency_ms=0.1)
                return base_mock.complete(
                    role, messages, max_tokens=max_tokens, temperature=temperature, seed=seed
                )

            async def acomplete(self, role, messages, *, max_tokens=128, temperature=0.0, seed=None):
                return self.complete(
                    role, messages, max_tokens=max_tokens, temperature=temperature, seed=seed
                )

        orch = NemotronSwarmOrchestrator(
            _CapturingLiveBackend(),  # type: ignore[arg-type]
            SwarmConfig(max_wire_bytes=256, max_repair_rounds=2, enable_weight_handoff=False),
        )
        rec_sync = orch.run_episode(live_task, verifier=verifier)
        self.assertTrue(rec_sync.public_passed and rec_sync.hidden_passed)
        self.assertGreaterEqual(len(seen_payloads), 6)
        for p in seen_payloads:
            self.assertNotIn("mock_fix_old", p)
            self.assertNotIn("mock_fix_new", p)
            self.assertNotIn("mock_target", p)

        seen_payloads.clear()
        rec_async = asyncio.run(orch.arun_episode(live_task, verifier=verifier))
        self.assertTrue(rec_async.public_passed and rec_async.hidden_passed)
        self.assertGreaterEqual(len(seen_payloads), 6)
        for p in seen_payloads:
            self.assertNotIn("mock_fix_old", p)
            self.assertNotIn("mock_fix_new", p)
            self.assertNotIn("mock_target", p)

    def test_strict_u1_64b_mode_end_to_end(self) -> None:
        buggy = (
            "fn xor_mix(%a: i64, %b: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 11\n"
            "  %t1 = i64.or %t0, %b\n"
            "  %out = i64.add %t1, 29\n"
            "  ret %out\n"
            "}\n"
        )
        task = SwarmTask(
            task_id="u1",
            spec="((11*a)^b)+29",
            scope="x.nssa",
            initial_code=buggy,
            edit_plan_sha256="c" * 64,
            edit_preset="attn_o_proj",
            expected_gain_bp=200,
            expected_risk="low",
            mock_fix_old="i64.or",
            mock_fix_new="i64.xor",
            mock_target="%t1",
        )
        spec = lambda a, b: bv64_add(bv64_mul(a, 11) ^ b, 29)
        verifier = make_noble_ssa_verifier(spec, expected_params=2)
        orch = NemotronSwarmOrchestrator(
            DeterministicMockBackend(strict_u1=True),
            SwarmConfig(strict_u1=True, max_wire_bytes=64, max_repair_rounds=3),
        )
        rec = orch.run_episode(task, verifier=verifier)
        self.assertTrue(rec.public_passed and rec.hidden_passed)
        self.assertEqual(rec.final_decision, "PROMOTE")
        self.assertLessEqual(rec.metrics.max_accepted_wire_bytes, 64)
        self.assertEqual(rec.metrics.rejected_frames, 0)

    def test_wire_firewall_catches_faults_and_retries_safely(self) -> None:
        task, verifier = self._make_affine_task()
        backend = DeterministicMockBackend(
            fault_once={
                "scout:CLAIM": "oversized",
                "scout:PATCH_HINT": "secret_leak",
                "patcher:PATCH_HINT": "malformed",
            }
        )
        orch = NemotronSwarmOrchestrator(
            backend,
            SwarmConfig(max_wire_retries=2, max_repair_rounds=3),
        )
        rec = orch.run_episode(task, verifier=verifier)  # type: ignore[arg-type]
        self.assertTrue(rec.public_passed and rec.hidden_passed)
        self.assertEqual(rec.final_decision, "PROMOTE")
        self.assertEqual(rec.metrics.rejected_frames, 3)
        self.assertEqual(rec.metrics.rejection_by_code.get(E_WIRE_OVERSIZED), 1)
        self.assertEqual(rec.metrics.rejection_by_code.get(E_WIRE_SCHEMA_VIOLATION), 1)
        self.assertEqual(rec.metrics.rejection_by_code.get(E_WIRE_MALFORMED), 1)

    def test_fail_closed_when_hidden_checks_fail_even_if_coord_tries_promote(self) -> None:
        # Coordinator is scripted to recklessly emit PROMOTE, yet runtime fail-closed
        # hidden-test guard MUST force REJECT!
        overfit_ssa = (
            "fn shift_fn(%a: i64, %b: i64) -> i64 {\n"
            "  %out = i64.lshr %a, %b\n"
            "  ret %out\n"
            "}\n"
        )
        task = SwarmTask(
            task_id="hid01",
            spec="a ashr b",
            scope="shift.nssa",
            initial_code=overfit_ssa,
        )
        pub = ((8, 1), (16, 2), (32, 3))
        hid = ((-8, 1), (I64_MIN, 2))
        verifier = make_noble_ssa_verifier(
            lambda a, b: a >> (b & 63),
            expected_params=2,
            public_vectors=pub,
            hidden_vectors=hid,
        )
        reckless_promote = encode_frame(
            WireFrame(
                "VERDICT",
                "coordinator",
                "hid01",
                {"decision": "PROMOTE", "reason": "RECKLESS_PROMOTE"},
            )
        )
        backend = DeterministicMockBackend(
            scripted_responses={"coordinator": [reckless_promote]}
        )
        orch = NemotronSwarmOrchestrator(backend, SwarmConfig(max_repair_rounds=2))
        rec = orch.run_episode(task, verifier=verifier)
        self.assertTrue(rec.public_passed)
        self.assertFalse(rec.hidden_passed)
        self.assertEqual(rec.final_decision, "REJECT")
        self.assertEqual(rec.final_reason, "FAIL_CLOSED_HIDDEN_GUARD")

    def test_swarm_lift_vs_single_agent_baseline(self) -> None:
        task, verifier = self._make_affine_task()
        backend = DeterministicMockBackend(single_agent_fail=True)
        orch = NemotronSwarmOrchestrator(backend)
        single = orch.run_single_agent_baseline(task, verifier=verifier)  # type: ignore[arg-type]
        swarm = orch.run_episode(task, verifier=verifier)  # type: ignore[arg-type]
        self.assertFalse(single.public_passed)
        self.assertEqual(single.final_decision, "REJECT")
        self.assertTrue(swarm.public_passed and swarm.hidden_passed)
        self.assertEqual(swarm.final_decision, "PROMOTE")

    def test_openai_compat_backend_localhost_http(self) -> None:
        expected_frame = encode_frame(
            WireFrame("VERDICT", "coordinator", "http1", {"decision": "PROMOTE", "reason": "OK"})
        )

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps(
                    {
                        "model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                        "choices": [{"message": {"role": "assistant", "content": expected_frame}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 16},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                del fmt, args

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OpenAICompatBackend(
                f"http://127.0.0.1:{port}",
                model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            )
            sync_resp = client.complete(
                "coordinator", [{"role": "user", "content": "emit verdict"}]
            )
            self.assertEqual(sync_resp.content, expected_frame)
            self.assertEqual(sync_resp.completion_tokens, 16)

            async_resp = asyncio.run(
                client.acomplete("coordinator", [{"role": "user", "content": "emit verdict"}])
            )
            self.assertEqual(async_resp.content, expected_frame)
            self.assertTrue(validate_frame(async_resp.content).ok)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


class TestCurriculumGenerationAndHygiene(unittest.TestCase):
    """Curriculum generation, 0% DEV/EVAL overlap, and SHA-256 custody."""

    def test_generate_and_verify_zero_overlap_curriculum(self) -> None:
        self.assertTrue(set(DEV_FAMILIES).isdisjoint(set(EVAL_FAMILIES)))
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = generate_seed_curriculum(tmpdir, seed=20261202)
            self.assertEqual(manifest["target_language"], "noble-ssa/0")
            self.assertGreaterEqual(manifest["dev_bootstrap"]["count"], 120)
            self.assertGreaterEqual(manifest["eval_swarm"]["count"], 32)
            self.assertTrue(manifest["overlap_audit"]["passed"])
            for k, v in manifest["overlap_audit"].items():
                if k != "passed":
                    self.assertEqual(v, 0, f"Non-zero overlap in {k}: {v}")

            audit = verify_curriculum_dir(tmpdir)
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["dev_count"], manifest["dev_bootstrap"]["count"])
            self.assertEqual(audit["eval_count"], manifest["eval_swarm"]["count"])
            self.assertGreater(audit["verified_assistant_turns"], 400)

            # Confirm tampering with dev_bootstrap.jsonl is caught by SHA-256 audit!
            dev_path = Path(tmpdir) / "dev_bootstrap.jsonl"
            orig = dev_path.read_bytes()
            dev_path.write_bytes(orig + b"\n")
            with self.assertRaises(AssertionError):
                verify_curriculum_dir(tmpdir)

    def test_committed_seed_data_directory_verified_if_present(self) -> None:
        seed_dir = Path(__file__).resolve().parent / "seed_data"
        if (seed_dir / "manifest.json").exists():
            audit = verify_curriculum_dir(seed_dir)
            self.assertTrue(audit["ok"])
            self.assertGreaterEqual(audit["dev_count"], 120)
            self.assertGreaterEqual(audit["eval_count"], 32)


if __name__ == "__main__":
    unittest.main()
