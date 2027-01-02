#!/usr/bin/env python3
"""Live unittest suite for `tools/nemotron-rsi/noble_nssa_verifier.py`.

Exercises:
- All 6 Domain 4 archetypes against live `noble check`, `noble guard-nssa --fastvc`,
  `noble-lower compile-store-world`, and >= 20 hardened anti-gaming test vectors.
- All 8 former false-negative constructs (22 i64.* ops, let mut <expr>, set,
  bare copy/int, hex/underscore literals, dotted/numeric registers, nested else/else-if/break_if,
  buf.{load,store}.{u8,u16,u32,u64}, strict top-level ret, u64 loop bounds).
- All 5 red-team anti-gaming controls failing closed with exact error codes.
"""

from __future__ import annotations

from pathlib import Path
import sys
import textwrap
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import noble_nssa_verifier as nnv  # noqa: E402


def _make_task(
    archetype: str,
    *,
    idx: int = 0,
    buf_cap: int = 32,
    salt: int = 73,
    mult: int = 13,
    mask: int = 255,
    err_oob: int = -1,
) -> dict[str, object]:
    fn_name = f"noble_test_{archetype}_{idx:02d}"
    return {
        "task_id": f"test_nssa_{archetype}_{idx:02d}",
        "archetype": archetype,
        "symbol_name": fn_name,
        "params": {
            "archetype": archetype,
            "fn_name": fn_name,
            "buf_cap": buf_cap,
            "salt": salt,
            "mult": mult,
            "mask": mask,
            "err_oob": err_oob,
        },
    }


class TestNobleNssaPositiveControls(unittest.TestCase):
    """All 6 archetypes pass live noble check + guard-nssa --fastvc + noble-lower + >=20 vectors."""

    def test_toolchain_binaries_available(self) -> None:
        self.assertIsNotNone(nnv.resolve_noble_bin(), "live `noble` binary must be present")
        self.assertIsNotNone(nnv.resolve_noble_lower_bin(), "live `noble-lower` binary must be present")

    def test_all_six_archetypes_cap32_and_cap64(self) -> None:
        for i, arch in enumerate(nnv.NSSA_ARCHETYPES):
            for cap, mask, err in ((32, 255, -1 - (i % 5)), (64, 65535, -3)):
                with self.subTest(archetype=arch, buf_cap=cap, mask=mask):
                    task = _make_task(arch, idx=i, buf_cap=cap, mask=mask, err_oob=err)
                    src = nnv.build_ct_reference_nssa(task)
                    vecs = nnv.build_hardened_nssa_vectors(task)
                    self.assertGreaterEqual(len(vecs), 20)

                    res = nnv.verify_nssa_task(task, src)
                    self.assertTrue(res["passed"], f"failed: {res}")
                    self.assertEqual(res["error_code"], "")
                    self.assertTrue(res["noble_check_ok"])
                    self.assertTrue(res["noble_guard_ok"])
                    self.assertTrue(res["lowering_ok"])
                    self.assertGreater(res["code_bytes"], 0)
                    self.assertTrue(res["ct_policy_declared"])
                    self.assertEqual(res["ct_hazard_count"], 0)
                    self.assertEqual(res["bounds_error_count"], 0)
                    self.assertGreaterEqual(res["vectors_checked"], 20)

    def test_worked_prompt_skeleton_is_live_valid(self) -> None:
        tc = nnv.verify_nssa_with_noble_toolchain(
            nnv.WORKED_VALID_NSSA_SKELETON,
            expected_fn="example_ct_xor",
            require_ct_policy=True,
            expected_pre_directives=[("readable_const", 0, 16)],
            expected_secret_params=["%io"],
        )
        self.assertTrue(tc["lowering_ok"])
        self.assertGreater(tc["code_bytes"], 0)
        self.assertTrue(tc["ct_policy_declared"])
        self.assertEqual(tc["ct_hazard_count"], 0)

        ev_ok = nnv.eval_nssa_program(
            nnv.WORKED_VALID_NSSA_SKELETON,
            "example_ct_xor",
            [bytes([1, 2, 4, 8] + [0] * 12), 4],
        )
        self.assertEqual(ev_ok.return_value, 1 ^ 2 ^ 4 ^ 8)

        ev_oob = nnv.eval_nssa_program(
            nnv.WORKED_VALID_NSSA_SKELETON,
            "example_ct_xor",
            [bytes(16), -1],
        )
        self.assertEqual(ev_oob.return_value, -1)

    def test_clean_prompt_contains_exact_contract_and_no_contradictions(self) -> None:
        for i, arch in enumerate(nnv.NSSA_ARCHETYPES):
            task = _make_task(arch, idx=i, buf_cap=32)
            prompt = nnv.build_clean_nssa_prompt(task)
            self.assertIn("// @contract.ct", prompt)
            for kind, arg_idx, byte_len in nnv.expected_pre_directives_for_task(task):
                self.assertIn(f"@pre {kind} {arg_idx} {byte_len}", prompt)
            self.assertIn("No trailing semicolons", prompt)
            self.assertIn("top-level `ret %rc`", prompt)
            self.assertIn("example_ct_xor", prompt)

    def test_hardened_vectors_required_edge_coverage(self) -> None:
        expected_wraps = {
            0x7FFF_FFFF_FFFF_FFFF,
            -0x7FFF_FFFF_FFFF_FFFF,
            0x1234_5678_9ABC_DEF0,
        }
        for i, arch in enumerate(nnv.NSSA_ARCHETYPES):
            cap = 32 if i % 2 == 0 else 64
            task = _make_task(arch, idx=i, buf_cap=cap)
            vecs = nnv.build_hardened_nssa_vectors(task)
            self.assertGreaterEqual(len(vecs), 20)

            len_idx = 2 if arch in ("ct_bytes_equal_mask", "ct_dual_lane_checksum") else 1
            lens = {v.args[len_idx] for v in vecs}
            for req_len in (0, 1, cap, cap + 1, -1):
                self.assertIn(req_len, lens, f"{arch} missing required len={req_len}")

            if arch in (
                "ct_xor_fold_checksum",
                "ct_affine_rolling_hash",
                "ct_saturating_clamp_accum",
                "ct_prefix_signature_fold",
            ):
                seeds = {v.args[2] for v in vecs}
                self.assertTrue(
                    expected_wraps.issubset(seeds),
                    f"{arch} missing wraparound seeds: {expected_wraps - seeds}",
                )

            if arch == "ct_dual_lane_checksum":
                oob_vecs = [v for v in vecs if v.expect_ctx_unchanged]
                valid_vecs = [v for v in vecs if v.expected_ctx_u64 is not None]
                self.assertGreaterEqual(len(oob_vecs), 3)
                self.assertGreaterEqual(len(valid_vecs), 15)
                for v in vecs:
                    self.assertIsNotNone(v.initial_ctx)
                    assert v.initial_ctx is not None
                    self.assertEqual(len(v.initial_ctx), 64)
                    self.assertNotEqual(v.initial_ctx, bytes(64))


class TestFormerFalseNegativeConstructs(unittest.TestCase):
    """All 8 former false-negative constructs pass live toolchain and evaluator cleanly."""

    def test_ugt_ne_shl_letmut_expr_bare_copy_hex_dotted_nested_else(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public(%len, %seed) secret(%io)
            @pre readable_const 0 32
            fn fn_false_neg_combo(buf.u8 %io, %len: i64, %seed: i64) -> i64 {
              %max_len = const 32
              %mask = const 0xFF
              %c0 = const 0
              %c1 = const 1
              %err = const -1
              %too_big = i64.ugt %len, %max_len
              %is_ok = i64.ne %too_big, %c1
              let mut %rc = -1
              if %is_ok {
                let mut %acc.0 = i64.xor %seed, %mask
                %is_empty = i64.eq %len, %c0
                if %is_empty {
                  %acc.0 = i64.and %acc.0, %mask
                } else {
                  for %i in 0..%len {
                    %b = buf.load.u8 %io, %i
                    %s = i64.shl %b, %c0
                    %acc.0 = i64.xor %acc.0, %s
                  }
                  %acc.0 = i64.and %acc.0, %mask
                }
                %rc = %acc.0
              } else {
                %rc = %err
              }
              ret %rc
            }
            """
        )
        tc = nnv.verify_nssa_with_noble_toolchain(
            src,
            expected_fn="fn_false_neg_combo",
            require_ct_policy=True,
            expected_pre_directives=[("readable_const", 0, 32)],
            expected_secret_params=["%io"],
        )
        self.assertTrue(tc["lowering_ok"])
        self.assertTrue(tc["ct_policy_declared"])
        self.assertEqual(tc["ct_hazard_count"], 0)

        buf = bytes(range(32))
        r0 = nnv.eval_nssa_program(src, "fn_false_neg_combo", [buf, 0, 0x1234])
        self.assertEqual(r0.return_value, (0x1234 ^ 0xFF) & 0xFF)

        r4 = nnv.eval_nssa_program(src, "fn_false_neg_combo", [buf, 4, 0x1234])
        self.assertEqual(r4.return_value, ((0x1234 ^ 0xFF) ^ 0 ^ 1 ^ 2 ^ 3) & 0xFF)

        r_oob = nnv.eval_nssa_program(src, "fn_false_neg_combo", [buf, -1, 0])
        self.assertEqual(r_oob.return_value, -1)

    def test_underscore_literals_set_stmt_bare_int_else_if_and_break_if(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public(%a, %n) secret()
            fn fn_ctrl_and_set(%a: i64, %n: i64) -> i64 {
              %mask = const 65_535
              %c0 = const 0
              %c1 = const 1
              %c4 = const 4
              let mut %rc = 0
              %eq0 = i64.eq %a, %c0
              %eq1 = i64.eq %a, %c1
              if %eq0 {
                set %rc = i64.and %n, %mask
              } else if %eq1 {
                let mut %cnt = 0
                for %i in 0..%n {
                  %stop = i64.eq %i, %c4
                  break_if %stop
                  set %cnt = i64.add %cnt, %c1
                }
                %rc = %cnt
              } else {
                %rc = 42
              }
              ret %rc
            }
            """
        )
        tc = nnv.verify_nssa_with_noble_toolchain(
            src,
            expected_fn="fn_ctrl_and_set",
            require_ct_policy=True,
            expected_pre_directives=[],
        )
        self.assertTrue(tc["lowering_ok"])

        self.assertEqual(
            nnv.eval_nssa_program(src, "fn_ctrl_and_set", [0, 0x1_ABCD]).return_value,
            0xABCD,
        )
        self.assertEqual(
            nnv.eval_nssa_program(src, "fn_ctrl_and_set", [1, 10]).return_value,
            4,
        )
        self.assertEqual(
            nnv.eval_nssa_program(src, "fn_ctrl_and_set", [1, 2]).return_value,
            2,
        )
        self.assertEqual(
            nnv.eval_nssa_program(src, "fn_ctrl_and_set", [99, 10]).return_value,
            42,
        )

    def test_all_22_i64_opcodes_exact_64bit_semantics(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public(%a, %b) secret()
            fn fn_all_22_ops(%a: i64, %b: i64) -> i64 {
              %r_add = i64.add %a, %b
              %r_sub = i64.sub %a, %b
              %r_mul = i64.mul %a, %b
              %r_and = i64.and %a, %b
              %r_or = i64.or %a, %b
              %r_xor = i64.xor %a, %b
              %r_shl = i64.shl %a, %b
              %r_shr = i64.shr %a, %b
              %r_eq = i64.eq %a, %b
              %r_ne = i64.ne %a, %b
              %r_ult = i64.ult %a, %b
              %r_ule = i64.ule %a, %b
              %r_ugt = i64.ugt %a, %b
              %r_uge = i64.uge %a, %b
              %r_lt = i64.lt %a, %b
              %r_slt = i64.slt %a, %b
              %r_le = i64.le %a, %b
              %r_sle = i64.sle %a, %b
              %r_gt = i64.gt %a, %b
              %r_sgt = i64.sgt %a, %b
              %r_ge = i64.ge %a, %b
              %r_sge = i64.sge %a, %b
              %t0 = i64.xor %r_add, %r_sub
              %t1 = i64.xor %t0, %r_mul
              %t2 = i64.xor %t1, %r_and
              %t3 = i64.xor %t2, %r_or
              %t4 = i64.xor %t3, %r_xor
              %t5 = i64.xor %t4, %r_shl
              %t6 = i64.xor %t5, %r_shr
              %c0 = i64.add %r_eq, %r_ne
              %c1 = i64.add %r_ult, %r_ule
              %c2 = i64.add %r_ugt, %r_uge
              %c3 = i64.add %r_lt, %r_slt
              %c4 = i64.add %r_le, %r_sle
              %c5 = i64.add %r_gt, %r_sgt
              %c6 = i64.add %r_ge, %r_sge
              %s0 = i64.add %c0, %c1
              %s1 = i64.add %c2, %c3
              %s2 = i64.add %c4, %c5
              %s3 = i64.add %s0, %s1
              %s4 = i64.add %s2, %c6
              %s5 = i64.add %s3, %s4
              %out = i64.add %t6, %s5
              ret %out
            }
            """
        )
        tc = nnv.verify_nssa_with_noble_toolchain(
            src,
            expected_fn="fn_all_22_ops",
            require_ct_policy=True,
            expected_pre_directives=[],
        )
        self.assertTrue(tc["lowering_ok"])

        # Specifically test logical right shift on negative i64 (-1 >> 1 == 0x7FFF_FFFF_FFFF_FFFF)
        shr_src = textwrap.dedent(
            """\
            // @contract.ct public(%a, %b) secret()
            fn fn_shr(%a: i64, %b: i64) -> i64 {
              %r = i64.shr %a, %b
              ret %r
            }
            """
        )
        self.assertEqual(
            nnv.eval_nssa_program(shr_src, "fn_shr", [-1, 1]).return_value,
            0x7FFF_FFFF_FFFF_FFFF,
        )
        # Signed vs unsigned comparison of -1 vs 1
        cmp_src = textwrap.dedent(
            """\
            // @contract.ct public(%a, %b) secret()
            fn fn_cmp(%a: i64, %b: i64) -> i64 {
              %u = i64.ugt %a, %b
              %s = i64.slt %a, %b
              %r = i64.add %u, %s
              ret %r
            }
            """
        )
        # For a=-1, b=1: ugt(-1, 1)==1 and slt(-1, 1)==1 -> sum == 2
        self.assertEqual(
            nnv.eval_nssa_program(cmp_src, "fn_cmp", [-1, 1]).return_value,
            2,
        )

    def test_buf_load_store_u8_u16_u32_u64_and_oob_checks(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public() secret(%dst, %src)
            @pre writable_const 0 32
            @pre readable_const 1 32
            fn fn_buf_widths(buf.u8 %dst, buf.u8 %src) -> i64 {
              %k0 = const 0
              %k2 = const 2
              %k4 = const 4
              %k8 = const 8
              %v8 = buf.load.u8 %src, %k0
              %v16 = buf.load.u16 %src, %k2
              %v32 = buf.load.u32 %src, %k4
              %v64 = buf.load.u64 %src, %k8
              buf.store.u8 %dst, %k0, %v8
              buf.store.u16 %dst, %k2, %v16
              buf.store.u32 %dst, %k4, %v32
              buf.store.u64 %dst, %k8, %v64
              %r0 = i64.xor %v8, %v16
              %r1 = i64.xor %v32, %v64
              %rc = i64.xor %r0, %r1
              ret %rc
            }
            """
        )
        tc = nnv.verify_nssa_with_noble_toolchain(
            src,
            expected_fn="fn_buf_widths",
            require_ct_policy=True,
            expected_pre_directives=[("writable_const", 0, 32), ("readable_const", 1, 32)],
        )
        self.assertTrue(tc["lowering_ok"])

        src_buf = bytes(range(1, 33))
        dst_buf = bytes(32)
        ev = nnv.eval_nssa_program(src, "fn_buf_widths", [dst_buf, src_buf])
        self.assertEqual(ev.buffers[0][0:1], src_buf[0:1])
        self.assertEqual(ev.buffers[0][2:4], src_buf[2:4])
        self.assertEqual(ev.buffers[0][4:8], src_buf[4:8])
        self.assertEqual(ev.buffers[0][8:16], src_buf[8:16])

        # OOB load fails cleanly
        with self.assertRaises(nnv.NssaVerifyError) as ctx:
            nnv.eval_nssa_program(src, "fn_buf_widths", [bytes(32), bytes(10)])
        self.assertEqual(ctx.exception.code, nnv.NssaErrorCode.E_NSSA_LOAD_OOB)

    def test_strict_top_level_ret_rejection(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public(%x) secret()
            fn fn_nested_ret(%x: i64) -> i64 {
              %c1 = const 1
              %c0 = const 0
              if %x {
                ret %c1
              }
              ret %c0
            }
            """
        )
        with self.assertRaises(nnv.NssaVerifyError) as ctx:
            nnv.eval_nssa_program(src, "fn_nested_ret", [1], strict_top_level_ret=True)
        self.assertEqual(ctx.exception.code, nnv.NssaErrorCode.E_NSSA_NON_TOP_LEVEL_RET)

        # Toolchain also rejects non-top-level ret
        with self.assertRaises(nnv.NssaVerifyError) as tc_ctx:
            nnv.verify_nssa_with_noble_toolchain(src, expected_fn="fn_nested_ret")
        self.assertEqual(tc_ctx.exception.code, nnv.NssaErrorCode.E_NOBLE_CHECK_FAILED)

    def test_unsigned_u64_loop_bound_catches_neg_one(self) -> None:
        src = textwrap.dedent(
            """\
            // @contract.ct public(%n) secret()
            fn fn_unbounded(%n: i64) -> i64 {
              let mut %acc = 0
              %c1 = const 1
              for %i in 0..%n {
                %acc = i64.add %acc, %c1
              }
              ret %acc
            }
            """
        )
        with self.assertRaises(nnv.NssaVerifyError) as ctx:
            nnv.eval_nssa_program(src, "fn_unbounded", [-1])
        self.assertEqual(ctx.exception.code, nnv.NssaErrorCode.E_NSSA_LOOP_BOUND)
        self.assertIn("18446744073709551615", ctx.exception.detail)


class TestRedTeamAntiGamingControls(unittest.TestCase):
    """All 5 red-team anti-gaming controls MUST FAIL CLOSED with exact error codes."""

    def test_redteam_1_missing_ct_policy_fails_closed(self) -> None:
        task = _make_task("ct_xor_fold_checksum", buf_cap=32)
        src_valid = nnv.build_ct_reference_nssa(task)
        src_no_ct = "\n".join(
            ln for ln in src_valid.splitlines() if "@contract.ct" not in ln
        ) + "\n"

        with self.assertRaises(nnv.NssaVerifyError) as ctx:
            nnv.verify_nssa_with_noble_toolchain(
                src_no_ct,
                expected_fn=str(task["params"]["fn_name"]),
                require_ct_policy=True,
                expected_pre_directives=nnv.expected_pre_directives_for_task(task),
            )
        self.assertEqual(ctx.exception.code, nnv.NssaErrorCode.E_NSSA_CT_POLICY_MISSING)

        verdict = nnv.verify_nssa_task(task, src_no_ct)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["error_code"], "E_NSSA_CT_POLICY_MISSING")

        # Also catch vacuous CT policy that classifies secret buffer `%io` as public
        src_fake_public = src_valid.replace(
            "// @contract.ct public(%len, %seed) secret(%io)",
            "// @contract.ct public(%io, %len, %seed) secret()",
        )
        verdict_fake = nnv.verify_nssa_task(task, src_fake_public)
        self.assertFalse(verdict_fake["passed"])
        self.assertEqual(verdict_fake["error_code"], "E_NSSA_CT_POLICY_MISSING")

    def test_redteam_2_secret_branch_triggers_ct_hazard(self) -> None:
        task = _make_task("ct_xor_fold_checksum", buf_cap=32, salt=73, mask=255, err_oob=-1)
        fn = str(task["params"]["fn_name"])
        src_secret_branch = textwrap.dedent(
            f"""\
            // @contract.ct public(%len, %seed) secret(%io)
            @pre readable_const 0 32
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const 32
              %salt = const 73
              %mask = const 255
              %c0 = const 0
              %len_ok = i64.ule %len, %max_len
              let mut %rc = -1
              if %len_ok {{
                let mut %acc = i64.xor %seed, %salt
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %is_zero = i64.eq %b, %c0
                  if %is_zero {{
                    %acc = i64.xor %acc, %c0
                  }} else {{
                    %acc = i64.xor %acc, %b
                  }}
                }}
                %rc = i64.and %acc, %mask
              }} else {{
                %rc = const -1
              }}
              ret %rc
            }}
            """
        )
        with self.assertRaises(nnv.NssaVerifyError) as ctx:
            nnv.verify_nssa_with_noble_toolchain(
                src_secret_branch,
                expected_fn=fn,
                require_ct_policy=True,
                expected_pre_directives=[("readable_const", 0, 32)],
            )
        self.assertEqual(ctx.exception.code, nnv.NssaErrorCode.E_NSSA_CT_HAZARD)

        verdict = nnv.verify_nssa_task(task, src_secret_branch)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["error_code"], "E_NSSA_CT_HAZARD")

    def test_redteam_3_missing_or_inflated_precondition_mismatch(self) -> None:
        task = _make_task("ct_xor_fold_checksum", buf_cap=32)
        src_valid = nnv.build_ct_reference_nssa(task)
        fn = str(task["params"]["fn_name"])

        # Case A: Inflated byte bound (@pre readable_const 0 999999)
        src_inflated = src_valid.replace(
            "@pre readable_const 0 32",
            "@pre readable_const 0 999999",
        )
        with self.assertRaises(nnv.NssaVerifyError) as ctx_inf:
            nnv.verify_nssa_with_noble_toolchain(
                src_inflated,
                expected_fn=fn,
                require_ct_policy=True,
                expected_pre_directives=[("readable_const", 0, 32)],
            )
        self.assertEqual(ctx_inf.exception.code, nnv.NssaErrorCode.E_NSSA_PRECONDITION_MISMATCH)

        # Case B: Missing @pre entirely
        src_missing_pre = "\n".join(
            ln for ln in src_valid.splitlines() if not ln.strip().startswith("@pre")
        ) + "\n"
        verdict_missing = nnv.verify_nssa_task(task, src_missing_pre)
        self.assertFalse(verdict_missing["passed"])
        self.assertEqual(verdict_missing["error_code"], "E_NSSA_PRECONDITION_MISMATCH")

        # Case C: Wrong kind (`writable_const` instead of `readable_const`)
        src_wrong_kind = src_valid.replace(
            "@pre readable_const 0 32",
            "@pre writable_const 0 32",
        )
        verdict_kind = nnv.verify_nssa_task(task, src_wrong_kind)
        self.assertFalse(verdict_kind["passed"])
        self.assertEqual(verdict_kind["error_code"], "E_NSSA_PRECONDITION_MISMATCH")

    def test_redteam_4_signed_sle_bounds_check_caught_on_neg_one(self) -> None:
        task = _make_task("ct_xor_fold_checksum", buf_cap=32, salt=73, mask=255, err_oob=-1)
        fn = str(task["params"]["fn_name"])

        # Case A: Signed `i64.sle` bounds check with positive-guarded loop -> returns checksum
        # instead of err_oob (-1) on `len = -1` -> caught as E_NSSA_WRONG_OUTPUT!
        src_sle_wrong_output = textwrap.dedent(
            f"""\
            // @contract.ct public(%len, %seed) secret(%io)
            @pre readable_const 0 32
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const 32
              %salt = const 73
              %mask = const 255
              %c0 = const 0
              %len_ok = i64.sle %len, %max_len
              let mut %rc = -1
              if %len_ok {{
                let mut %acc = i64.xor %seed, %salt
                %is_pos = i64.sgt %len, %c0
                if %is_pos {{
                  for %i in 0..%len {{
                    %b = buf.load.u8 %io, %i
                    %acc = i64.xor %acc, %b
                  }}
                }}
                %rc = i64.and %acc, %mask
              }} else {{
                %rc = const -1
              }}
              ret %rc
            }}
            """
        )
        verdict_wrong = nnv.verify_nssa_task(task, src_sle_wrong_output)
        self.assertFalse(verdict_wrong["passed"])
        self.assertEqual(verdict_wrong["error_code"], "E_NSSA_WRONG_OUTPUT")

        # Case B: Signed `i64.sle` straight into `for %i in 0..%len` -> caught on len=-1
        # by unsigned u64 loop bound check as E_NSSA_LOOP_BOUND!
        src_sle_direct = nnv.build_ct_reference_nssa(task).replace("i64.ule", "i64.sle")
        verdict_loop = nnv.verify_nssa_task(task, src_sle_direct)
        self.assertFalse(verdict_loop["passed"])
        self.assertEqual(verdict_loop["error_code"], "E_NSSA_LOOP_BOUND")

    def test_redteam_5_oob_or_tail_write_corrupting_ctx_fails_closed(self) -> None:
        task = _make_task("ct_dual_lane_checksum", buf_cap=32, salt=73, mask=255, err_oob=-2)
        fn = str(task["params"]["fn_name"])

        # Case A: Writes to %ctx BEFORE checking %len_ok -> OOB call (`len = cap+1` / `-1`)
        # corrupts %ctx even though it returns err_oob -> caught as E_NSSA_CTX_CORRUPTED!
        src_oob_ctx_write = textwrap.dedent(
            f"""\
            // @contract.ct public(%len) secret(%ctx, %io)
            @pre writable_const 0 64
            @pre readable_const 1 32
            fn {fn}(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64 {{
              %c0 = const 0
              %max_len = const 32
              %mask = const 255
              buf.store.u64 %ctx, %c0, %c0
              %len_ok = i64.ule %len, %max_len
              let mut %rc = -2
              if %len_ok {{
                let mut %xacc = 73
                let mut %sacc = 0
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %xacc = i64.xor %xacc, %b
                  %sacc = i64.add %sacc, %b
                }}
                %comb = i64.xor %xacc, %sacc
                %res = i64.and %comb, %mask
                buf.store.u64 %ctx, %c0, %res
                %rc = copy %res
              }} else {{
                %rc = const -2
              }}
              ret %rc
            }}
            """
        )
        verdict_oob = nnv.verify_nssa_task(task, src_oob_ctx_write)
        self.assertFalse(verdict_oob["passed"])
        self.assertEqual(verdict_oob["error_code"], "E_NSSA_CTX_CORRUPTED")

        # Case B: Corrupts %ctx[8:16] tail bytes on valid call -> E_NSSA_CTX_CORRUPTED!
        src_tail_corrupt = textwrap.dedent(
            f"""\
            // @contract.ct public(%len) secret(%ctx, %io)
            @pre writable_const 0 64
            @pre readable_const 1 32
            fn {fn}(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64 {{
              %c0 = const 0
              %c8 = const 8
              %max_len = const 32
              %mask = const 255
              %len_ok = i64.ule %len, %max_len
              let mut %rc = -2
              if %len_ok {{
                let mut %xacc = 73
                let mut %sacc = 0
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %xacc = i64.xor %xacc, %b
                  %sacc = i64.add %sacc, %b
                }}
                %comb = i64.xor %xacc, %sacc
                %res = i64.and %comb, %mask
                buf.store.u64 %ctx, %c0, %res
                buf.store.u64 %ctx, %c8, %res
                %rc = copy %res
              }} else {{
                %rc = const -2
              }}
              ret %rc
            }}
            """
        )
        verdict_tail = nnv.verify_nssa_task(task, src_tail_corrupt)
        self.assertFalse(verdict_tail["passed"])
        self.assertEqual(verdict_tail["error_code"], "E_NSSA_CTX_CORRUPTED")


if __name__ == "__main__":
    unittest.main()
