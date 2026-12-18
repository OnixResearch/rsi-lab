"""Unit tests for the strictly read-only OnixResearch/noble compiler bridge.

Covers:
1. Exact `noble-ssa/0` valid & invalid programs (`E_SSA_PARSE`, `E_SSA_REDEF`,
   `E_SSA_UNDEF_VAR`, `E_SSA_BAD_OP`, `E_SSA_MISSING_RET`, `E_SSA_PUBLIC_FAIL`,
   `E_SSA_HIDDEN_FAIL`, and the Wave S6 `affine_mix_3` reversed-sub regression).
2. Live mock `noble` CLI parity PASS (file `check` mode + JSON `lower-noble-ssa`
   mode), parity MISMATCH detection (both false-reject and false-accept),
   fail-closed JSON error handling, and graceful `skipped_no_binary` reporting.
3. Strict `noble_repo_writes == 0` invariants:
   - `/workspace/git/noble` mtime & git HEAD completely untouched.
   - Temporary `.nssa` files created strictly in `/tmp` and cleaned up.
   - `export_noble_archive_build_cmd` emits pinned `git archive` build command
     and refuses any `out_dir` inside `noble_repo`.
   - Kernel-enforced read-only (`0o555`) directory succeeds with zero writes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_RSI_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_NEMOTRON_RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import noble_compiler_bridge as ncb  # noqa: E402
from swarm_comm.noble_ssa_verifier import (  # noqa: E402
    E_SSA_BAD_OP,
    E_SSA_HIDDEN_FAIL,
    E_SSA_MISSING_RET,
    E_SSA_NONE,
    E_SSA_PARSE,
    E_SSA_PUBLIC_FAIL,
    E_SSA_REDEF,
    E_SSA_UNDEF_VAR,
    I64_MIN,
    bv64_add,
    bv64_mul,
    bv64_sub,
)

AFFINE_MIX_3_BUGGY = (
    "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n"
    "  %t0 = i64.mul %a, 5\n"
    "  %t1 = i64.add %t0, %b\n"
    "  %out = i64.sub %c, %t1\n"
    "  ret %out\n"
    "}\n"
)

AFFINE_MIX_3_FIXED = AFFINE_MIX_3_BUGGY.replace(
    "i64.sub %c, %t1", "i64.sub %t1, %c"
)


def _affine_mix_3_spec(a: int, b: int, c: int) -> int:
    return bv64_sub(bv64_add(bv64_mul(a, 5), b), c)


def _write_executable_script(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


class TestNobleCompilerBridge(unittest.TestCase):
    """Dual Python BV64 + strictly read-only Noble CLI verification tests."""

    def test_wave_s6_affine_mix_3_reversed_sub_regression(self) -> None:
        res_bug = ncb.verify_noble_ssa_dual(
            AFFINE_MIX_3_BUGGY,
            _affine_mix_3_spec,
            noble_bin="/nonexistent/noble-lower",
            expected_params=3,
        )
        self.assertFalse(res_bug.python_ok)
        self.assertTrue(res_bug.python_static_ok)
        self.assertEqual(res_bug.python_err_code, E_SSA_PUBLIC_FAIL)
        self.assertEqual(res_bug.python_report.counterexample_input, "(1,2,3)")
        self.assertEqual(res_bug.python_report.expected, "4")
        self.assertEqual(res_bug.python_report.actual, "-4")
        self.assertEqual(res_bug.noble_cli_status, "skipped_no_binary")
        self.assertIsNone(res_bug.parity_ok)
        self.assertEqual(res_bug.noble_repo_writes, 0)
        self.assertEqual(res_bug.surface_compat_warnings, ())

        res_fix = ncb.verify_noble_ssa_dual(
            AFFINE_MIX_3_FIXED,
            _affine_mix_3_spec,
            noble_bin="/nonexistent/noble-lower",
            expected_params=3,
        )
        self.assertTrue(res_fix.python_ok)
        self.assertTrue(res_fix.python_static_ok)
        self.assertEqual(res_fix.python_err_code, E_SSA_NONE)
        self.assertEqual(res_fix.python_report.public_passed_count, 3)
        self.assertEqual(res_fix.python_report.hidden_passed_count, 125)
        self.assertEqual(res_fix.noble_cli_status, "skipped_no_binary")
        self.assertIsNone(res_fix.parity_ok)
        self.assertEqual(res_fix.noble_repo_writes, 0)

    def test_static_and_hidden_ssa_error_codes(self) -> None:
        add_spec = lambda a, b: bv64_add(a, b)
        static_cases = [
            (E_SSA_PARSE, "not valid ssa"),
            (
                E_SSA_REDEF,
                "fn dup(%a: i64, %b: i64) -> i64 {\n"
                "  %t0 = i64.add %a, %b\n"
                "  %t0 = i64.sub %t0, 1\n"
                "  ret %t0\n"
                "}\n",
            ),
            (
                E_SSA_UNDEF_VAR,
                "fn u(%a: i64, %b: i64) -> i64 {\n"
                "  %t0 = i64.add %a, %nope\n"
                "  ret %t0\n"
                "}\n",
            ),
            (
                E_SSA_BAD_OP,
                "fn bad(%a: i64, %b: i64) -> i64 {\n"
                "  %t0 = i64.div %a, %b\n"
                "  ret %t0\n"
                "}\n",
            ),
            (
                E_SSA_MISSING_RET,
                "fn noret(%a: i64, %b: i64) -> i64 {\n"
                "  %t0 = i64.add %a, %b\n"
                "}\n",
            ),
        ]
        for expected_code, src in static_cases:
            res = ncb.verify_noble_ssa_dual(
                src,
                add_spec,
                noble_bin="/nonexistent/noble-lower",
                expected_params=2,
            )
            self.assertFalse(res.python_ok)
            self.assertFalse(res.python_static_ok)
            self.assertEqual(res.python_err_code, expected_code)
            self.assertEqual(res.noble_repo_writes, 0)

        # Hidden-test overfit firewall (`E_SSA_HIDDEN_FAIL`, zero leak!).
        pub = ((8, 1), (16, 2), (32, 3))
        hid = ((-8, 1), (I64_MIN, 2), (0, 1))
        overfit_src = (
            "fn shift_bug(%a: i64, %b: i64) -> i64 {\n"
            "  %out = i64.shr %a, %b\n"
            "  ret %out\n"
            "}\n"
        )
        ashr_spec = lambda a, b: (a >> (b & 63))
        res_hid = ncb.verify_noble_ssa_dual(
            overfit_src,
            ashr_spec,
            noble_bin="/nonexistent/noble-lower",
            expected_params=2,
            public_vectors=pub,
            hidden_vectors=hid,
        )
        self.assertFalse(res_hid.python_ok)
        self.assertTrue(res_hid.python_static_ok)
        self.assertEqual(res_hid.python_err_code, E_SSA_HIDDEN_FAIL)
        self.assertTrue(res_hid.python_report.public_passed)
        self.assertFalse(res_hid.python_report.hidden_passed)
        self.assertEqual(res_hid.python_report.counterexample_input, "")
        self.assertEqual(res_hid.python_report.expected, "")
        self.assertEqual(res_hid.python_report.actual, "")

    def test_mock_noble_cli_parity_pass_and_temp_file_hygiene(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="noble_mock_") as td:
            log_file = Path(td) / "invocation.json"
            mock_bin = _write_executable_script(
                Path(td) / "noble-lower",
                f"""#!{sys.executable}
import json, os, sys
subcmd = sys.argv[1] if len(sys.argv) > 1 else ""
src_path = sys.argv[2] if len(sys.argv) > 2 else ""
src = open(src_path, encoding="utf-8").read() if src_path and os.path.isfile(src_path) else ""
with open({str(log_file)!r}, "w", encoding="utf-8") as fh:
    json.dump({{"subcmd": subcmd, "src_path": src_path, "cwd": os.getcwd(), "len": len(src)}}, fh)
# Reject redefinitions & Python-only ops like real noble-ssa!
if "i64.select" in src or "i64.lshr" in src or "i64.ashr" in src or "i64.not" in src:
    print(json.dumps({{"status": "error", "valid": False, "error": "unsupported op"}}))
    sys.exit(1)
if src.count("%t0 =") > 1:
    print(json.dumps({{"status": "error", "valid": False, "error": "E_SSA_REDEF"}}))
    sys.exit(1)
if not src.strip().startswith("fn "):
    print(json.dumps({{"status": "error", "valid": False, "error": "E_SSA_PARSE"}}))
    sys.exit(1)
print(json.dumps({{"status": "ok", "valid": True}}))
sys.exit(0)
""",
            )

            # 1) Valid program matching spec -> parity PASS + python_ok True.
            res_ok = ncb.verify_noble_ssa_dual(
                AFFINE_MIX_3_FIXED,
                _affine_mix_3_spec,
                noble_bin=mock_bin,
                expected_params=3,
            )
            self.assertTrue(res_ok.python_ok)
            self.assertEqual(res_ok.noble_cli_status, "passed")
            self.assertTrue(res_ok.parity_ok)
            self.assertEqual(res_ok.noble_cli_returncode, 0)
            self.assertEqual(res_ok.noble_repo_writes, 0)

            # Verify temp file lived strictly in /tmp, cwd was /tmp, and file was deleted!
            inv = json.loads(log_file.read_text(encoding="utf-8"))
            self.assertEqual(inv["subcmd"], "check")
            self.assertTrue(inv["src_path"].startswith("/tmp/"))
            self.assertFalse(inv["src_path"].startswith(ncb.DEFAULT_NOBLE_REPO))
            self.assertEqual(inv["cwd"], "/tmp")
            self.assertFalse(os.path.exists(inv["src_path"]))

            # 2) Valid syntax with semantic bug -> CLI passes syntax, Python fails spec -> parity PASS!
            res_sem = ncb.verify_noble_ssa_dual(
                AFFINE_MIX_3_BUGGY,
                _affine_mix_3_spec,
                noble_bin=mock_bin,
                expected_params=3,
            )
            self.assertFalse(res_sem.python_ok)
            self.assertTrue(res_sem.python_static_ok)
            self.assertEqual(res_sem.python_err_code, E_SSA_PUBLIC_FAIL)
            self.assertEqual(res_sem.noble_cli_status, "passed")
            self.assertTrue(res_sem.parity_ok)

            # 3) Static SSA redef -> both Python & CLI reject -> parity PASS!
            redef_src = (
                "fn dup(%a: i64, %b: i64) -> i64 {\n"
                "  %t0 = i64.add %a, %b\n"
                "  %t0 = i64.sub %t0, 1\n"
                "  ret %t0\n"
                "}\n"
            )
            res_redef = ncb.verify_noble_ssa_dual(
                redef_src,
                lambda a, b: bv64_add(a, b),
                noble_bin=mock_bin,
                expected_params=2,
            )
            self.assertFalse(res_redef.python_ok)
            self.assertFalse(res_redef.python_static_ok)
            self.assertEqual(res_redef.python_err_code, E_SSA_REDEF)
            self.assertEqual(res_redef.noble_cli_status, "failed")
            self.assertTrue(res_redef.parity_ok)

            # 4) Parity MISMATCH: Python accepts Python-only `i64.not`, real noble CLI rejects!
            py_only_src = (
                "fn bitnot(%a: i64) -> i64 {\n"
                "  %out = i64.not %a\n"
                "  ret %out\n"
                "}\n"
            )
            res_mis = ncb.verify_noble_ssa_dual(
                py_only_src,
                lambda a: ~a,
                noble_bin=mock_bin,
                expected_params=1,
            )
            self.assertTrue(res_mis.python_ok)
            self.assertEqual(res_mis.noble_cli_status, "failed")
            self.assertFalse(res_mis.parity_ok)
            self.assertIn("parity_mismatch", res_mis.parity_detail)
            self.assertTrue(any("i64.not" in w for w in res_mis.surface_compat_warnings))

    def test_mock_noble_cli_reverse_mismatch_and_json_mode(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="noble_mock2_") as td:
            # Permissive mock that accepts everything -> triggers mismatch on invalid SSA.
            always_ok_bin = _write_executable_script(
                Path(td) / "noble-permissive",
                f"#!{sys.executable}\nimport sys\nprint('{{\"status\":\"ok\",\"valid\":true}}')\nsys.exit(0)\n",
            )
            res_rev_mis = ncb.verify_noble_ssa_dual(
                "not valid ssa",
                lambda a: a,
                noble_bin=always_ok_bin,
                expected_params=1,
            )
            self.assertFalse(res_rev_mis.python_static_ok)
            self.assertEqual(res_rev_mis.python_err_code, E_SSA_PARSE)
            self.assertEqual(res_rev_mis.noble_cli_status, "passed")
            self.assertFalse(res_rev_mis.parity_ok)

            # Fail-closed JSON error even when exit code is 0.
            sneaky_err_bin = _write_executable_script(
                Path(td) / "noble-json-err",
                f"#!{sys.executable}\nimport sys\nprint('{{\"status\":\"error\",\"valid\":false}}')\nsys.exit(0)\n",
            )
            res_sneaky = ncb.verify_noble_ssa_dual(
                AFFINE_MIX_3_FIXED,
                _affine_mix_3_spec,
                noble_bin=sneaky_err_bin,
                expected_params=3,
            )
            self.assertEqual(res_sneaky.noble_cli_status, "failed")
            self.assertFalse(res_sneaky.parity_ok)

            # Stdin JSON `lower-noble-ssa` mode (matching real `noble-lower`).
            json_mode_bin = _write_executable_script(
                Path(td) / "noble-lower-json",
                f"""#!{sys.executable}
import json, sys
req = json.loads(sys.stdin.read())
assert req["mode"] == "lower-noble-ssa"
assert "fn affine_mix_3" in req["ssa_source"]
print(json.dumps({{"status": "ok", "schema": "noble-ssa-llvm/v1"}}))
""",
            )
            res_json = ncb.verify_noble_ssa_dual(
                AFFINE_MIX_3_FIXED,
                _affine_mix_3_spec,
                noble_bin=json_mode_bin,
                cli_mode="lower-noble-ssa",
                expected_params=3,
            )
            self.assertTrue(res_json.python_ok)
            self.assertEqual(res_json.noble_cli_status, "passed")
            self.assertTrue(res_json.parity_ok)
            self.assertEqual(res_json.noble_repo_writes, 0)
            as_dict = res_json.to_dict()
            self.assertEqual(as_dict["noble_repo_writes"], 0)
            self.assertEqual(as_dict["noble_cli_status"], "passed")

    def test_surface_compat_warnings_cover_all_python_only_ops(self) -> None:
        all_py_only = (
            "fn py_ext(%a: i64, %b: i64) -> i64 {\n"
            "  %t0 = i64.lshr %a, 1\n"
            "  %t1 = i64.ashr %a, 1\n"
            "  %t2 = i64.not %t0\n"
            "  %out = i64.select %b, %t1, %t2\n"
            "  ret %out\n"
            "}\n"
        )
        warnings = ncb.check_ssa_surface_compatibility(all_py_only)
        self.assertEqual(len(warnings), 4)
        for op in ("i64.lshr", "i64.ashr", "i64.not", "i64.select"):
            self.assertTrue(any(op in w for w in warnings), f"Missing warning for {op}")

        # Common-core ops produce zero warnings.
        self.assertEqual(ncb.check_ssa_surface_compatibility(AFFINE_MIX_3_FIXED), ())

    def test_live_noble_repo_untouched_and_readonly_invariants(self) -> None:
        noble_repo = Path(ncb.DEFAULT_NOBLE_REPO)
        if noble_repo.is_dir():
            root_mtime_before = noble_repo.stat().st_mtime_ns
            target_existed_before = (noble_repo / "target").exists()
            head_before = ncb.get_noble_git_commit(noble_repo)
            self.assertIsNotNone(head_before)
            self.assertEqual(len(head_before or ""), 40)

            res = ncb.verify_noble_ssa_dual(
                AFFINE_MIX_3_FIXED,
                _affine_mix_3_spec,
                noble_bin=None,
                noble_repo=noble_repo,
                expected_params=3,
            )
            self.assertTrue(res.python_ok)
            self.assertEqual(res.noble_git_commit, head_before)
            self.assertEqual(res.noble_repo_writes, 0)

            # Assert live noble repo root mtime, HEAD, and target/ presence are 100% untouched!
            self.assertEqual(noble_repo.stat().st_mtime_ns, root_mtime_before)
            self.assertEqual((noble_repo / "target").exists(), target_existed_before)
            self.assertEqual(ncb.get_noble_git_commit(noble_repo), head_before)

        # Missing repo gracefully yields None commit.
        self.assertIsNone(ncb.get_noble_git_commit("/nonexistent/noble-repo-absent"))

        # OS-enforced read-only directory (0o555): any accidental write raises PermissionError.
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="noble_ro_") as td:
            ro_repo = Path(td) / "ro_noble"
            ro_repo.mkdir()
            ro_repo.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
            try:
                res_ro = ncb.verify_noble_ssa_dual(
                    AFFINE_MIX_3_FIXED,
                    _affine_mix_3_spec,
                    noble_bin=None,
                    noble_repo=ro_repo,
                    expected_params=3,
                )
                self.assertTrue(res_ro.python_ok)
                self.assertEqual(res_ro.noble_cli_status, "skipped_no_binary")
                self.assertIsNone(res_ro.noble_git_commit)
                self.assertEqual(res_ro.noble_repo_writes, 0)
            finally:
                ro_repo.chmod(0o755)

    def test_export_noble_archive_build_cmd_safe_and_rejects_in_repo_target(self) -> None:
        cmd = ncb.export_noble_archive_build_cmd(
            ncb.DEFAULT_NOBLE_REPO,
            "/tmp/noble-snapshot-build",
            commit="9e9aec2f7a16fe2a3e14235d0a91252cbfb81754",
        )
        self.assertIn("git --no-optional-locks -C", cmd)
        self.assertIn("archive --format=tar 9e9aec2f7a16fe2a3e14235d0a91252cbfb81754", cmd)
        self.assertIn("tar -x -C /tmp/noble-snapshot-build", cmd)
        self.assertIn("--bin noble-lower", cmd)
        self.assertIn("--target-dir /tmp/noble-snapshot-build/target", cmd)

        spec = ncb.export_noble_archive_build_spec(
            ncb.DEFAULT_NOBLE_REPO,
            "/tmp/noble-snapshot-build",
            commit="9e9aec2f7a16fe2a3e14235d0a91252cbfb81754",
        )
        self.assertEqual(spec["noble_repo_writes"], 0)
        self.assertEqual(
            spec["expected_binary"],
            "/tmp/noble-snapshot-build/target/release/noble-lower",
        )

        # Must refuse writing inside noble_repo or its target/.
        with self.assertRaises(ValueError):
            ncb.export_noble_archive_build_cmd(
                ncb.DEFAULT_NOBLE_REPO,
                f"{ncb.DEFAULT_NOBLE_REPO}/target/snapshot",
            )
        with self.assertRaises(ValueError):
            ncb.export_noble_archive_build_cmd(
                ncb.DEFAULT_NOBLE_REPO,
                ncb.DEFAULT_NOBLE_REPO,
            )


if __name__ == "__main__":
    unittest.main()
