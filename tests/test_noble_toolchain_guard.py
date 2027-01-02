"""Live unittest suite for `tools/nemotron-rsi/noble_toolchain_guard.py`.

Exercises the real installed binaries in `~/.local/bin/`:
  - `noble` (`check`, `guard-nssa --fastvc`, `playground`)
  - `noble-lower` (`compile-store-world-regalloc`)
  - `noble-witness-check`
  - legacy `noble-rust-to-nssa` (`transpile`, `--help`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
if str(_RSI_DIR) not in sys.path:
    sys.path.insert(0, str(_RSI_DIR))

import noble_toolchain_guard as ntg  # noqa: E402


_VALID_LEGACY_RUST_FN = """\
/// @pre arg_bounds 0 0 100
pub fn add_one(x: u64) -> i64 {
    let y: u64 = x.wrapping_add(1u64);
    return y as i64;
}
"""

_BROKEN_LEGACY_RUST_FN = """\
pub fn broken_fn(x: u64) -> i64 {
    let y = ;
    return x as i64;
}
"""

_VALID_NSRC_FN = """\
fn mix_u64(a: u64, b: u64) -> i64 {
    let x = a ^ b;
    let y = x + 41;
    let z = y & 0xFFFF;
    return z;
}
"""

_BROKEN_NSRC_FN = """\
fn broken(x: u64) -> i64 {
    let y = ;
    return x;
}
"""


class TestNobleToolchainDiscovery(unittest.TestCase):
    def test_discover_live_installed_binaries(self) -> None:
        tc = ntg.discover_noble_toolchain(
            require_modern=True,
            require_witness_check=True,
            require_legacy_rust=True,
        )
        self.assertIsNotNone(tc.noble)
        self.assertIsNotNone(tc.noble_lower)
        self.assertIsNotNone(tc.noble_witness_check)
        self.assertIsNotNone(tc.noble_rust_to_nssa)
        assert tc.noble is not None and tc.noble.is_file()
        assert tc.noble_lower is not None and tc.noble_lower.is_file()
        assert tc.noble_witness_check is not None and tc.noble_witness_check.is_file()
        assert tc.noble_rust_to_nssa is not None and tc.noble_rust_to_nssa.is_file()
        payload = tc.to_dict()
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["resolutions"]), 4)

    def test_discover_honors_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory(prefix="noble_disc_override_") as td:
            root = Path(td)
            fake_bins: dict[str, Path] = {}
            for name in ("noble", "noble-lower", "noble-witness-check", "noble-rust-to-nssa"):
                p = root / f"custom-{name}"
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)
                fake_bins[name] = p

            env = {
                "PATH": "",
                "RSI_NOBLE_BIN": str(fake_bins["noble"]),
                "NOBLE_LOWER_BIN": str(fake_bins["noble-lower"]),
                "NOBLE_WITNESS_CHECK_BIN": str(fake_bins["noble-witness-check"]),
                "RSI_NOBLE_NSSA_BIN": str(fake_bins["noble-rust-to-nssa"]),
            }
            tc = ntg.discover_noble_toolchain(
                require_modern=True,
                require_witness_check=True,
                require_legacy_rust=True,
                env=env,
                home_dir=root / "empty_home",
            )
            self.assertEqual(tc.noble, fake_bins["noble"].resolve())
            self.assertEqual(tc.noble_lower, fake_bins["noble-lower"].resolve())
            self.assertEqual(tc.noble_witness_check, fake_bins["noble-witness-check"].resolve())
            self.assertEqual(tc.noble_rust_to_nssa, fake_bins["noble-rust-to-nssa"].resolve())
            for res in tc.resolutions:
                self.assertEqual(res.source, ntg.BinaryResolutionSource.ENV_OVERRIDE)

            # NOBLE_RUST_TO_NSSA_BIN takes precedence over RSI_NOBLE_NSSA_BIN.
            p_primary = root / "primary-r2n"
            p_primary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p_primary.chmod(0o755)
            env["NOBLE_RUST_TO_NSSA_BIN"] = str(p_primary)
            tc2 = ntg.discover_noble_toolchain(
                require_modern=True,
                require_legacy_rust=True,
                env=env,
                home_dir=root / "empty_home",
            )
            self.assertEqual(tc2.noble_rust_to_nssa, p_primary.resolve())

    def test_discover_fails_closed_on_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="noble_disc_missing_") as td:
            missing_base = Path(td) / "does_not_exist"

            # 1. Missing `noble` -> E_NOBLE_BINARY_MISSING (must NOT silently fall back to ~/.local/bin)
            with self.assertRaises(ntg.NobleToolchainError) as ctx_noble:
                ntg.discover_noble_toolchain(
                    require_modern=True,
                    env={"RSI_NOBLE_BIN": str(missing_base / "noble")},
                )
            self.assertEqual(ctx_noble.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_BINARY_MISSING)

            # 2. Missing `noble-lower` -> E_NOBLE_LOWER_MISSING
            with self.assertRaises(ntg.NobleToolchainError) as ctx_lower:
                ntg.discover_noble_toolchain(
                    require_modern=True,
                    env={"NOBLE_LOWER_BIN": str(missing_base / "noble-lower")},
                )
            self.assertEqual(ctx_lower.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_LOWER_MISSING)

            # 3. Missing `noble-witness-check` when required -> E_NOBLE_WITNESS_CHECK_MISSING
            with self.assertRaises(ntg.NobleToolchainError) as ctx_wit:
                ntg.discover_noble_toolchain(
                    require_modern=False,
                    require_witness_check=True,
                    env={"NOBLE_WITNESS_CHECK_BIN": str(missing_base / "noble-witness-check")},
                )
            self.assertEqual(
                ctx_wit.exception.code,
                ntg.NobleToolchainErrorCode.E_NOBLE_WITNESS_CHECK_MISSING,
            )

            # 4. Missing legacy `noble-rust-to-nssa` when required -> E_NOBLE_RUST_BINARY_MISSING
            with self.assertRaises(ntg.NobleToolchainError) as ctx_rust:
                ntg.discover_noble_toolchain(
                    require_modern=True,
                    require_legacy_rust=True,
                    env={"NOBLE_RUST_TO_NSSA_BIN": str(missing_base / "noble-rust-to-nssa")},
                )
            self.assertEqual(
                ctx_rust.exception.code,
                ntg.NobleToolchainErrorCode.E_NOBLE_RUST_BINARY_MISSING,
            )

            # 5. Missing legacy binary is permitted when require_legacy_rust=False
            tc_opt = ntg.discover_noble_toolchain(
                require_modern=True,
                require_legacy_rust=False,
                env={"NOBLE_RUST_TO_NSSA_BIN": str(missing_base / "noble-rust-to-nssa")},
            )
            self.assertIsNotNone(tc_opt.noble)
            self.assertIsNone(tc_opt.noble_rust_to_nssa)

            # 6. Completely empty PATH and empty home_dir fails closed
            with self.assertRaises(ntg.NobleToolchainError) as ctx_empty:
                ntg.discover_noble_toolchain(
                    require_modern=True,
                    env={"PATH": ""},
                    home_dir=missing_base,
                )
            self.assertEqual(ctx_empty.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_BINARY_MISSING)


class TestLegacyRustTranspileWrapper(unittest.TestCase):
    def test_compile_rust_via_noble_legacy_live_success(self) -> None:
        res = ntg.compile_rust_via_noble_legacy(_VALID_LEGACY_RUST_FN, fail_closed=True)
        self.assertTrue(res.ok)
        self.assertTrue(res.noble_nssa_used)
        self.assertEqual(res.returncode, 0)
        self.assertGreaterEqual(len(res.command), 3)
        self.assertEqual(res.command[1], "transpile")
        self.assertEqual(res.fn_name, "add_one")
        self.assertIsNotNone(res.ssa_blake3)
        self.assertTrue(ntg.is_valid_blake3_hex64(res.ssa_blake3))
        self.assertIsNotNone(res.stmts)
        assert res.stmts is not None and res.stmts >= 3
        self.assertIsNotNone(res.copies)
        assert res.copies is not None and res.copies >= 1
        self.assertIn("fn add_one", res.nssa_source)

    def test_compile_rust_via_noble_legacy_fails_closed_on_broken_rust(self) -> None:
        with self.assertRaises(ntg.NobleToolchainError) as ctx:
            ntg.compile_rust_via_noble_legacy(_BROKEN_LEGACY_RUST_FN, fail_closed=True)
        self.assertEqual(ctx.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_RUST_TRANSPILE_FAILED)

        # Even with fail_closed=False, errors are explicitly reported — never silently swallowed.
        res = ntg.compile_rust_via_noble_legacy(_BROKEN_LEGACY_RUST_FN, fail_closed=False)
        self.assertFalse(res.ok)
        self.assertFalse(res.noble_nssa_used)
        self.assertIsNotNone(res.error_code)
        self.assertIn("E_R2N", str(res.error_code))
        self.assertTrue(res.error_message)

    def test_compile_rust_via_noble_legacy_fails_closed_on_missing_binary_and_empty_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="noble_r2n_missing_") as td:
            missing_bin = Path(td) / "no-such-noble-rust-to-nssa"
            with self.assertRaises(ntg.NobleToolchainError) as ctx_bin:
                ntg.compile_rust_via_noble_legacy(
                    _VALID_LEGACY_RUST_FN,
                    noble_rust_bin=missing_bin,
                    fail_closed=True,
                )
            self.assertEqual(
                ctx_bin.exception.code,
                ntg.NobleToolchainErrorCode.E_NOBLE_RUST_BINARY_MISSING,
            )

        with self.assertRaises(ntg.NobleToolchainError) as ctx_empty:
            ntg.compile_rust_via_noble_legacy("   \n  ", fail_closed=True)
        self.assertEqual(ctx_empty.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_EMPTY_SOURCE)


class TestNsrcPlaygroundBridge(unittest.TestCase):
    def test_verify_nsrc_via_noble_playground_live(self) -> None:
        expected = ((0x1234 ^ 0x00FF) + 41) & 0xFFFF
        res = ntg.verify_nsrc_via_noble_playground(
            _VALID_NSRC_FN,
            args=(0x1234, 0x00FF),
            use_z3=True,
            expected_return=expected,
            fail_closed=True,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.schema, ntg.PLAYGROUND_RESPONSE_SCHEMA_V1)
        self.assertEqual(res.source_format, "nsrc")
        self.assertEqual(res.fn_name, "mix_u64")
        self.assertEqual(res.return_value, expected)
        self.assertEqual(res.flat_eval_return_value, expected)
        self.assertTrue(res.parity_ok)
        self.assertTrue(res.bytearray_ref_verified)
        self.assertFalse(res.execution_admitted)
        self.assertFalse(res.independent_kernel_verified)
        self.assertIn("fn mix_u64", res.lowered_nssa)
        self.assertTrue(ntg.is_valid_blake3_hex64(res.ssa_blake3))
        self.assertTrue(ntg.is_valid_blake3_hex64(res.wasm_blake3))
        self.assertIsNotNone(res.wasm_bytes_len)
        assert res.wasm_bytes_len is not None and res.wasm_bytes_len > 0
        self.assertIn("status", res.z3_status)

    def test_verify_nsrc_rejects_broken_syntax_and_wrong_expected_return(self) -> None:
        with self.assertRaises(ntg.NobleToolchainError) as ctx_syn:
            ntg.verify_nsrc_via_noble_playground(_BROKEN_NSRC_FN, args=(1,), fail_closed=True)
        self.assertEqual(
            ctx_syn.exception.code,
            ntg.NobleToolchainErrorCode.E_NOBLE_NSRC_PLAYGROUND_FAILED,
        )

        with self.assertRaises(ntg.NobleToolchainError) as ctx_ret:
            ntg.verify_nsrc_via_noble_playground(
                _VALID_NSRC_FN,
                args=(0x1234, 0x00FF),
                expected_return=999999,
                fail_closed=True,
            )
        self.assertEqual(
            ctx_ret.exception.code,
            ntg.NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH,
        )


class TestNobleToolchainSmokeAndCli(unittest.TestCase):
    def test_run_noble_toolchain_smoke_passes_all_4_checks_live(self) -> None:
        report = ntg.run_noble_toolchain_smoke(require_legacy_rust=True, fail_closed=True)
        self.assertTrue(report.passed, msg=json.dumps(report.to_dict(), indent=2))
        self.assertEqual(report.schema, ntg.SMOKE_SCHEMA_V1)
        self.assertEqual(len(report.checks), 4)
        self.assertEqual(report.failed_checks, ())
        self.assertLess(report.elapsed_ms, 5000.0)
        by_name = {c.name: c for c in report.checks}
        self.assertTrue(by_name["valid_ct_nssa_pipeline"].passed)
        self.assertTrue(by_name["red_team_malformed_nssa"].passed)
        self.assertTrue(by_name["red_team_ct_secret_branch"].passed)
        self.assertTrue(by_name["nsrc_playground_and_legacy"].passed)
        self.assertGreater(by_name["red_team_ct_secret_branch"].detail["check_ct_hazard_count"], 0)
        self.assertGreater(by_name["red_team_ct_secret_branch"].detail["fastvc_ct_hazard_count"], 0)
        self.assertTrue(by_name["nsrc_playground_and_legacy"].detail["legacy_rust"]["ok"])

    def test_run_noble_toolchain_smoke_rejects_tampered_redteam_expectations(self) -> None:
        # 1. Tamper: supply a valid .nssa as the malformed red-team fixture -> MUST FAIL
        tampered_malformed = ntg.run_noble_toolchain_smoke(
            malformed_nssa_cases=(("accidentally_valid", ntg.DEFAULT_VALID_CT_NSSA),),
            fail_closed=False,
        )
        self.assertFalse(tampered_malformed.passed)
        self.assertIn("red_team_malformed_nssa", tampered_malformed.failed_checks)

        # 2. Tamper: supply a clean constant-time .nssa as the leaky CT red-team fixture -> MUST FAIL
        with self.assertRaises(ntg.NobleToolchainError) as ctx_ct:
            ntg.run_noble_toolchain_smoke(
                ct_leaky_nssa=ntg.DEFAULT_VALID_CT_NSSA,
                fail_closed=True,
            )
        self.assertEqual(ctx_ct.exception.code, ntg.NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED)
        self.assertIn("red_team_ct_secret_branch", ctx_ct.exception.detail["failed_checks"])

        # 3. Tamper: wrong expected return value on .nsrc playground check -> MUST FAIL
        tampered_nsrc = ntg.run_noble_toolchain_smoke(
            nsrc_expected_return=ntg.DEFAULT_NSRC_SMOKE_EXPECTED_RETURN + 1,
            fail_closed=False,
        )
        self.assertFalse(tampered_nsrc.passed)
        self.assertIn("nsrc_playground_and_legacy", tampered_nsrc.failed_checks)

    def test_cli_subcommands_discover_smoke_and_verify_nsrc(self) -> None:
        script = _RSI_DIR / "noble_toolchain_guard.py"

        # discover
        p_disc = subprocess.run(
            [sys.executable, str(script), "discover", "--require-witness-check", "--require-legacy-rust"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(p_disc.returncode, 0, msg=p_disc.stdout + p_disc.stderr)
        disc_doc = json.loads(p_disc.stdout)
        self.assertTrue(disc_doc["ok"])
        self.assertIsNotNone(disc_doc["noble"])

        # discover fail-closed when RSI_NOBLE_BIN points to missing file
        bad_env = dict(os.environ)
        bad_env["RSI_NOBLE_BIN"] = "/nonexistent/noble_missing_cli_test"
        p_disc_fail = subprocess.run(
            [sys.executable, str(script), "discover"],
            capture_output=True,
            text=True,
            timeout=15,
            env=bad_env,
            check=False,
        )
        self.assertEqual(p_disc_fail.returncode, 1)
        disc_fail_doc = json.loads(p_disc_fail.stdout)
        self.assertEqual(disc_fail_doc["error_code"], "E_NOBLE_BINARY_MISSING")

        # smoke
        p_smoke = subprocess.run(
            [sys.executable, str(script), "smoke", "--require-legacy-rust"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(p_smoke.returncode, 0, msg=p_smoke.stdout + p_smoke.stderr)
        smoke_doc = json.loads(p_smoke.stdout)
        self.assertTrue(smoke_doc["passed"])

        # verify-nsrc
        with tempfile.TemporaryDirectory(prefix="noble_cli_nsrc_") as td:
            nsrc_file = Path(td) / "mix.nsrc"
            nsrc_file.write_text(_VALID_NSRC_FN, encoding="utf-8")
            p_nsrc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "verify-nsrc",
                    "--file",
                    str(nsrc_file),
                    "--args",
                    "0x1234,0x00FF",
                    "--expected-return",
                    str(((0x1234 ^ 0x00FF) + 41) & 0xFFFF),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p_nsrc.returncode, 0, msg=p_nsrc.stdout + p_nsrc.stderr)
            nsrc_doc = json.loads(p_nsrc.stdout)
            self.assertTrue(nsrc_doc["ok"])
            self.assertTrue(nsrc_doc["parity_ok"])

    def test_zero_hardcoded_user_home_paths(self) -> None:
        forbidden_re = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
        for target in (
            _RSI_DIR / "noble_toolchain_guard.py",
            Path(__file__).resolve(),
        ):
            src = target.read_text(encoding="utf-8")
            matches = forbidden_re.findall(src)
            self.assertEqual(
                matches,
                [],
                msg=f"Found forbidden hardcoded user-home paths in {target.name}: {matches}",
            )


if __name__ == "__main__":
    unittest.main()
