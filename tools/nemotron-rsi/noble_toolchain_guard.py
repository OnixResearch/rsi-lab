"""Fail-closed Noble toolchain discovery, legacy Rust-to-NSSA wrapper, `.nsrc` bridge & pre-GPU smoke gate.

Functional Core / Imperative Shell (`AGENTS.md §8`), Python 3.12+ stdlib only, zero hardcoded
user-home paths, and zero silent fallbacks.

Public API:
  - `NobleToolchainErrorCode`, `NobleToolchainError`
  - `NobleToolchainPaths`, `discover_noble_toolchain`
  - `NobleLegacyTranspileResult`, `compile_rust_via_noble_legacy`
  - `NsrcPlaygroundResult`, `verify_nsrc_via_noble_playground`
  - `SmokeCheckResult`, `NobleToolchainSmokeReport`, `run_noble_toolchain_smoke`
  - CLI subcommands: `discover`, `smoke`, `verify-nsrc`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Typed Error Codes & Immutable Domain Records (Functional Core)
# ---------------------------------------------------------------------------


class NobleToolchainErrorCode(str, Enum):
    """Fail-closed error codes for Noble toolchain discovery, compilation, and smoke gates."""

    E_NOBLE_BINARY_MISSING = "E_NOBLE_BINARY_MISSING"
    E_NOBLE_LOWER_MISSING = "E_NOBLE_LOWER_MISSING"
    E_NOBLE_WITNESS_CHECK_MISSING = "E_NOBLE_WITNESS_CHECK_MISSING"
    E_NOBLE_RUST_BINARY_MISSING = "E_NOBLE_RUST_BINARY_MISSING"
    E_NOBLE_EMPTY_SOURCE = "E_NOBLE_EMPTY_SOURCE"
    E_NOBLE_INVALID_ARGS = "E_NOBLE_INVALID_ARGS"
    E_NOBLE_TIMEOUT = "E_NOBLE_TIMEOUT"
    E_NOBLE_EXEC_FAILED = "E_NOBLE_EXEC_FAILED"
    E_NOBLE_BAD_JSON = "E_NOBLE_BAD_JSON"
    E_NOBLE_RUST_TRANSPILE_FAILED = "E_NOBLE_RUST_TRANSPILE_FAILED"
    E_NOBLE_NSRC_PLAYGROUND_FAILED = "E_NOBLE_NSRC_PLAYGROUND_FAILED"
    E_NOBLE_NSRC_PARITY_MISMATCH = "E_NOBLE_NSRC_PARITY_MISMATCH"
    E_NOBLE_SMOKE_FAILED = "E_NOBLE_SMOKE_FAILED"


class NobleToolchainError(RuntimeError):
    """Structured fail-closed exception raised by the Noble toolchain guard."""

    def __init__(
        self,
        code: NobleToolchainErrorCode,
        message: str,
        *,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code: NobleToolchainErrorCode = code
        self.message: str = message
        self.detail: dict[str, Any] = dict(detail) if detail is not None else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": self.code.value,
            "error_message": self.message,
            "detail": dict(self.detail),
        }


class BinaryResolutionSource(str, Enum):
    """Where a discovered binary came from."""

    ENV_OVERRIDE = "env_override"
    PATH = "path"
    LOCAL_BIN = "local_bin"
    MISSING = "missing"
    ENV_OVERRIDE_MISSING = "env_override_missing"


@dataclass(frozen=True)
class ResolvedBinary:
    """Discovery outcome for one Noble toolchain executable."""

    name: str
    path: Path | None
    source: BinaryResolutionSource
    env_var: str | None = None
    requested_value: str | None = None

    @property
    def found(self) -> bool:
        return self.path is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "found": self.found,
            "path": str(self.path) if self.path is not None else None,
            "source": self.source.value,
            "env_var": self.env_var,
            "requested_value": self.requested_value,
        }


@dataclass(frozen=True)
class NobleToolchainPaths:
    """Resolved paths for the modern and legacy Noble toolchains."""

    noble: Path | None
    noble_lower: Path | None
    noble_witness_check: Path | None
    noble_rust_to_nssa: Path | None
    resolutions: tuple[ResolvedBinary, ...]
    lean_bin_dir: Path | None = None
    noble_repo_root: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "noble": str(self.noble) if self.noble is not None else None,
            "noble_lower": str(self.noble_lower) if self.noble_lower is not None else None,
            "noble_witness_check": (
                str(self.noble_witness_check) if self.noble_witness_check is not None else None
            ),
            "noble_rust_to_nssa": (
                str(self.noble_rust_to_nssa) if self.noble_rust_to_nssa is not None else None
            ),
            "lean_bin_dir": str(self.lean_bin_dir) if self.lean_bin_dir is not None else None,
            "noble_repo_root": (
                str(self.noble_repo_root) if self.noble_repo_root is not None else None
            ),
            "resolutions": [r.to_dict() for r in self.resolutions],
        }


@dataclass(frozen=True)
class NobleLegacyTranspileResult:
    """Typed result for `noble-rust-to-nssa transpile <file.rs>`."""

    ok: bool
    noble_nssa_used: bool
    nssa_source: str
    stmts: int | None
    copies: int | None
    fn_name: str | None
    ssa_blake3: str | None
    arity: int | None
    slots: int | None
    frame_bytes: int | None
    returncode: int
    command: tuple[str, ...]
    error_code: str | None = None
    error_message: str | None = None
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "noble_nssa_used": self.noble_nssa_used,
            "noble_nssa_stmts": self.stmts,
            "noble_nssa_copies": self.copies,
            "fn_name": self.fn_name,
            "ssa_blake3": self.ssa_blake3,
            "arity": self.arity,
            "slots": self.slots,
            "frame_bytes": self.frame_bytes,
            "returncode": self.returncode,
            "command": list(self.command),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "nssa_source": self.nssa_source,
        }


@dataclass(frozen=True)
class NsrcPlaygroundResult:
    """Typed result for `noble playground --file <file.nsrc> [--args ...] [--z3] --json`."""

    ok: bool
    schema: str
    source_format: str
    fn_name: str
    args: tuple[int, ...]
    return_value: int | None
    flat_eval_return_value: int | None
    parity_ok: bool
    bytearray_ref_verified: bool
    execution_admitted: bool
    independent_kernel_verified: bool
    lowered_nssa: str
    ssa_blake3: str | None
    wasm_blake3: str | None
    wasm_bytes_len: int | None
    cic_steps: int | None
    z3_status: dict[str, Any]
    returncode: int
    command: tuple[str, ...]
    error_code: str | None = None
    error_message: str | None = None
    raw_payload: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "schema": self.schema,
            "source_format": self.source_format,
            "fn_name": self.fn_name,
            "args": list(self.args),
            "return_value": self.return_value,
            "flat_eval_return_value": self.flat_eval_return_value,
            "parity_ok": self.parity_ok,
            "bytearray_ref_verified": self.bytearray_ref_verified,
            "execution_admitted": self.execution_admitted,
            "independent_kernel_verified": self.independent_kernel_verified,
            "lowered_nssa": self.lowered_nssa,
            "ssa_blake3": self.ssa_blake3,
            "wasm_blake3": self.wasm_blake3,
            "wasm_bytes_len": self.wasm_bytes_len,
            "cic_steps": self.cic_steps,
            "z3_status": dict(self.z3_status),
            "returncode": self.returncode,
            "command": list(self.command),
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class SmokeCheckResult:
    """Outcome of a single live pre-GPU toolchain smoke or red-team check."""

    name: str
    passed: bool
    elapsed_ms: float
    detail: dict[str, Any]
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class NobleToolchainSmokeReport:
    """Aggregate report for `run_noble_toolchain_smoke`."""

    schema: str
    passed: bool
    elapsed_ms: float
    require_legacy_rust: bool
    toolchain: NobleToolchainPaths
    checks: tuple[SmokeCheckResult, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if not c.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "passed": self.passed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "require_legacy_rust": self.require_legacy_rust,
            "failed_checks": list(self.failed_checks),
            "toolchain": self.toolchain.to_dict(),
            "checks": [c.to_dict() for c in self.checks],
        }


# ---------------------------------------------------------------------------
# Built-in Canonical Smoke & Red-Team Fixtures (Pure Constants)
# ---------------------------------------------------------------------------

SMOKE_SCHEMA_V1 = "rsi-lab.noble-toolchain-smoke/v1"
PLAYGROUND_RESPONSE_SCHEMA_V1 = "noble-wasm-playground-response/v1"
LOWER_REGALLOC_SCHEMA_V1 = "noble-lower-compile-store-world-regalloc/v1"

DEFAULT_VALID_CT_NSSA_FN = "ct_mix_smoke"
DEFAULT_VALID_CT_NSSA = """\
// @contract.ct public(x, y) secret(k)
fn ct_mix_smoke(%x: i64, %y: i64, %k: i64) -> i64 {
  %a = i64.xor %x, %k
  %b = i64.add %a, %y
  ret %b
}
"""

DEFAULT_MALFORMED_NSSA_CASES: tuple[tuple[str, str], ...] = (
    (
        "trailing_semicolon",
        """\
fn bad_semi(%a: i64) -> i64 {
  %x = i64.add %a, 1;
  ret %x
}
""",
    ),
    (
        "early_ret_in_if",
        """\
fn bad_ret_in_if(%a: i64) -> i64 {
  if %a {
    ret %a
  }
  ret 0
}
""",
    ),
)

DEFAULT_CT_LEAKY_NSSA = """\
// @contract.ct public(x) secret(k)
fn leaky_ct_smoke(%x: i64, %k: i64) -> i64 {
  let mut %acc = copy %x
  if %k {
    %acc = i64.add %acc, 1
  }
  ret %acc
}
"""

DEFAULT_NSRC_SMOKE_SOURCE = """\
fn mix_u64(a: u64, b: u64) -> i64 {
    let x = a ^ b;
    let y = x + 41;
    let z = y & 0xFFFF;
    return z;
}
"""
DEFAULT_NSRC_SMOKE_ARGS: tuple[int, ...] = (0x1234, 0x00FF)
DEFAULT_NSRC_SMOKE_EXPECTED_RETURN: int = ((0x1234 ^ 0x00FF) + 41) & 0xFFFF  # 4852

_BLAKE3_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_R2N_OK_KV_RE = re.compile(r"\b([a-z][a-z0-9_]*)=([^\s)]+)")
_R2N_ERR_CODE_RE = re.compile(r"\b(E_[A-Z0-9_]+)\b")
_SUPPORTED_RUST_DIALECTS = frozenset({"strict", "checked"})


# ---------------------------------------------------------------------------
# Functional Core (Pure Parsing, Validation & Decision Helpers — Zero I/O)
# ---------------------------------------------------------------------------


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_valid_blake3_hex64(value: Any) -> bool:
    """Return True iff `value` is a canonical lowercase 64-hex BLAKE3 digest."""
    return isinstance(value, str) and bool(_BLAKE3_HEX64_RE.fullmatch(value))


def extract_error_code_from_text(text: str, default: str) -> str:
    """Extract the first structured `E_*` error code from CLI output, or `default`."""
    match = _R2N_ERR_CODE_RE.search(text or "")
    return match.group(1) if match else default


def count_nssa_body_stmts_and_copies(nssa_source: str) -> tuple[int, int]:
    """Count NSSA statements and copy/mov instructions inside function body lines."""
    stmts = 0
    copies = 0
    in_body = False
    for raw_line in nssa_source.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("@"):
            continue
        if not in_body:
            if line.startswith("fn ") and line.endswith("{"):
                in_body = True
            continue
        if line in ("{", "}"):
            continue
        stmts += 1
        lower = line.lower()
        if "= copy " in lower or " copy " in lower or "= mov " in lower or lower.startswith("mov "):
            copies += 1
    return stmts, copies


def parse_legacy_transpile_output(
    stdout: str,
    stderr: str,
    returncode: int,
    command: Sequence[str],
) -> NobleLegacyTranspileResult:
    """Pure parser for `noble-rust-to-nssa transpile <in.rs>` stdout/stderr."""
    cmd_tuple = tuple(str(x) for x in command)
    if returncode != 0:
        combined = (stderr or stdout or "").strip()
        err_code = extract_error_code_from_text(
            combined,
            NobleToolchainErrorCode.E_NOBLE_RUST_TRANSPILE_FAILED.value,
        )
        return NobleLegacyTranspileResult(
            ok=False,
            noble_nssa_used=False,
            nssa_source="",
            stmts=None,
            copies=None,
            fn_name=None,
            ssa_blake3=None,
            arity=None,
            slots=None,
            frame_bytes=None,
            returncode=returncode,
            command=cmd_tuple,
            error_code=err_code,
            error_message=combined[:400] or f"transpile exited with code {returncode}",
            stderr=stderr,
        )

    nssa_text = stdout.strip()
    if not nssa_text or "fn " not in nssa_text:
        return NobleLegacyTranspileResult(
            ok=False,
            noble_nssa_used=False,
            nssa_source=nssa_text,
            stmts=None,
            copies=None,
            fn_name=None,
            ssa_blake3=None,
            arity=None,
            slots=None,
            frame_bytes=None,
            returncode=returncode,
            command=cmd_tuple,
            error_code=NobleToolchainErrorCode.E_NOBLE_RUST_TRANSPILE_FAILED.value,
            error_message="transpile exited 0 but emitted empty or non-function NSSA stdout",
            stderr=stderr,
        )

    meta: dict[str, str] = {}
    for line in stderr.splitlines():
        if "[noble-rust-to-nssa OK]" in line:
            for key, val in _R2N_OK_KV_RE.findall(line):
                meta[key] = val

    stmts, copies = count_nssa_body_stmts_and_copies(nssa_text)

    fn_name = meta.get("fn")
    ssa_blake3 = meta.get("ssa_blake3")
    if ssa_blake3 is not None and not is_valid_blake3_hex64(ssa_blake3):
        ssa_blake3 = None

    arity: int | None = None
    if "arity" in meta and meta["arity"].isdigit():
        arity = int(meta["arity"])

    slots: int | None = None
    if "slots" in meta and meta["slots"].isdigit():
        slots = int(meta["slots"])

    frame_bytes: int | None = None
    raw_frame = meta.get("frame", "")
    if raw_frame.endswith("B") and raw_frame[:-1].isdigit():
        frame_bytes = int(raw_frame[:-1])

    return NobleLegacyTranspileResult(
        ok=True,
        noble_nssa_used=True,
        nssa_source=nssa_text + "\n",
        stmts=stmts,
        copies=copies,
        fn_name=fn_name,
        ssa_blake3=ssa_blake3,
        arity=arity,
        slots=slots,
        frame_bytes=frame_bytes,
        returncode=returncode,
        command=cmd_tuple,
        error_code=None,
        error_message=None,
        stderr=stderr,
    )


def parse_playground_json_response(
    payload: Mapping[str, Any],
    *,
    args: Sequence[int],
    command: Sequence[str],
    returncode: int,
    expected_return: int | None = None,
    require_parity: bool = True,
    require_bytearray_ref: bool = True,
) -> NsrcPlaygroundResult:
    """Pure validator/parser for `noble playground --json` payloads."""
    cmd_tuple = tuple(str(x) for x in command)
    args_tuple = tuple(int(a) for a in args)

    schema = str(payload.get("schema") or "")
    source_format = str(payload.get("source_format") or "")
    fn_name = str(payload.get("fn_name") or "")
    lowered_nssa = str(payload.get("lowered_nssa") or "")
    raw_ret = payload.get("return_value")
    raw_flat_ret = payload.get("flat_eval_return_value")
    ret_val = int(raw_ret) if _is_non_bool_int(raw_ret) else None
    flat_ret_val = int(raw_flat_ret) if _is_non_bool_int(raw_flat_ret) else None
    parity_ok = bool(payload.get("parity_ok", False))
    bytearray_ref_verified = bool(payload.get("bytearray_ref_verified", False))
    execution_admitted = bool(payload.get("execution_admitted", True))
    independent_kernel_verified = bool(payload.get("independent_kernel_verified", False))
    ssa_blake3 = payload.get("ssa_blake3") if is_valid_blake3_hex64(payload.get("ssa_blake3")) else None
    wasm_blake3 = payload.get("wasm_blake3") if is_valid_blake3_hex64(payload.get("wasm_blake3")) else None
    wasm_bytes_len = (
        int(payload["wasm_bytes_len"]) if _is_non_bool_int(payload.get("wasm_bytes_len")) else None
    )
    cic_steps = int(payload["cic_steps"]) if _is_non_bool_int(payload.get("cic_steps")) else None
    z3_obj = payload.get("z3_status")
    z3_status = dict(z3_obj) if isinstance(z3_obj, Mapping) else {}

    errors: list[tuple[str, str]] = []
    if schema != PLAYGROUND_RESPONSE_SCHEMA_V1:
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                f"unexpected playground schema `{schema}` (expected `{PLAYGROUND_RESPONSE_SCHEMA_V1}`)",
            )
        )
    if not fn_name:
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                "playground response missing non-empty `fn_name`",
            )
        )
    if not lowered_nssa.strip():
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                "playground response missing `lowered_nssa`",
            )
        )
    if ret_val is None or flat_ret_val is None:
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                "playground response missing integer return_value / flat_eval_return_value",
            )
        )
    if execution_admitted:
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH.value,
                "playground honesty invariant violated: execution_admitted MUST be false",
            )
        )
    if require_parity and (not parity_ok or ret_val != flat_ret_val):
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH.value,
                f"playground parity failed: parity_ok={parity_ok}, wasm={ret_val}, flat={flat_ret_val}",
            )
        )
    if require_bytearray_ref and not bytearray_ref_verified:
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH.value,
                "playground ByteArrayRef digest-binding verification returned false",
            )
        )
    if expected_return is not None and ret_val != int(expected_return):
        errors.append(
            (
                NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH.value,
                f"playground return_value={ret_val} != expected_return={expected_return}",
            )
        )

    ok = len(errors) == 0
    err_code = errors[0][0] if errors else None
    err_msg = "; ".join(msg for _, msg in errors) if errors else None

    return NsrcPlaygroundResult(
        ok=ok,
        schema=schema,
        source_format=source_format,
        fn_name=fn_name,
        args=args_tuple,
        return_value=ret_val,
        flat_eval_return_value=flat_ret_val,
        parity_ok=parity_ok,
        bytearray_ref_verified=bytearray_ref_verified,
        execution_admitted=execution_admitted,
        independent_kernel_verified=independent_kernel_verified,
        lowered_nssa=lowered_nssa,
        ssa_blake3=ssa_blake3,
        wasm_blake3=wasm_blake3,
        wasm_bytes_len=wasm_bytes_len,
        cic_steps=cic_steps,
        z3_status=z3_status,
        returncode=returncode,
        command=cmd_tuple,
        error_code=err_code,
        error_message=err_msg,
        raw_payload=dict(payload),
    )


def evaluate_valid_ct_nssa_outputs(
    *,
    check_doc: Mapping[str, Any],
    guard_doc: Mapping[str, Any],
    lower_doc: Mapping[str, Any],
    expected_fn: str,
    bin_size: int,
    elf_size: int,
) -> tuple[bool, list[str]]:
    """Pure validator for Smoke Check 1 (`noble check` + `noble guard-nssa --fastvc` + `noble-lower`)."""
    failures: list[str] = []

    if not bool(check_doc.get("ok", False)):
        failures.append("noble check returned ok != true")
    if str(check_doc.get("fn_name") or "") != expected_fn:
        failures.append(f"noble check fn_name={check_doc.get('fn_name')!r} != {expected_fn!r}")
    if not bool(check_doc.get("ct_policy_declared", False)):
        failures.append("noble check did not detect // @contract.ct policy")
    if int(check_doc.get("ct_hazard_count", -1)) != 0:
        failures.append(f"noble check reported ct_hazard_count={check_doc.get('ct_hazard_count')}")
    if not bool(check_doc.get("definite_assignment_ok", False)):
        failures.append("noble check definite_assignment_ok != true")
    if not bool(check_doc.get("linearity_ok", False)):
        failures.append("noble check linearity_ok != true")
    if not bool(check_doc.get("whole_input_exhausted", False)):
        failures.append("noble check whole_input_exhausted != true")
    if not is_valid_blake3_hex64(check_doc.get("ssa_blake3")):
        failures.append("noble check missing valid 64-hex ssa_blake3")

    if not bool(guard_doc.get("ok", False)):
        failures.append("noble guard-nssa returned ok != true")
    fastvc = guard_doc.get("fastvc")
    if not isinstance(fastvc, Mapping):
        failures.append("noble guard-nssa missing fastvc object")
    else:
        if not bool(fastvc.get("ok", False)):
            failures.append("noble guard-nssa fastvc.ok != true")
        if not bool(fastvc.get("ct_policy_declared", False)):
            failures.append("noble guard-nssa fastvc.ct_policy_declared != true")
        if int(fastvc.get("ct_hazard_count", -1)) != 0:
            failures.append(f"noble guard-nssa fastvc.ct_hazard_count={fastvc.get('ct_hazard_count')}")
        if int(fastvc.get("bounds_error_count", -1)) != 0:
            failures.append(
                f"noble guard-nssa fastvc.bounds_error_count={fastvc.get('bounds_error_count')}"
            )

    if str(lower_doc.get("schema") or "") != LOWER_REGALLOC_SCHEMA_V1:
        failures.append(f"noble-lower unexpected schema={lower_doc.get('schema')!r}")
    if str(lower_doc.get("status") or "") != "ok":
        failures.append(f"noble-lower status={lower_doc.get('status')!r} != 'ok'")
    if str(lower_doc.get("fn_name") or "") != expected_fn:
        failures.append(f"noble-lower fn_name={lower_doc.get('fn_name')!r} != {expected_fn!r}")
    if not _is_non_bool_int(lower_doc.get("regalloc_text_len")) or int(lower_doc["regalloc_text_len"]) <= 0:
        failures.append(f"noble-lower invalid regalloc_text_len={lower_doc.get('regalloc_text_len')!r}")
    if not is_valid_blake3_hex64(lower_doc.get("elf_blake3")):
        failures.append("noble-lower missing valid 64-hex elf_blake3")
    if bin_size <= 0 or elf_size <= 0:
        failures.append(f"noble-lower produced empty artifacts (bin={bin_size}B, elf={elf_size}B)")

    return len(failures) == 0, failures


def evaluate_ct_redteam_outputs(
    *,
    check_doc: Mapping[str, Any],
    guard_doc: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Pure validator for Smoke Check 3 (secret-branching `.nssa` MUST report `ct_hazard_count > 0`)."""
    failures: list[str] = []

    if not bool(check_doc.get("ct_policy_declared", False)):
        failures.append("red-team CT fixture did not declare // @contract.ct policy")
    check_ct = int(check_doc.get("ct_hazard_count", 0))
    if check_ct <= 0:
        failures.append(f"noble check missed secret-branch CT hazard (ct_hazard_count={check_ct})")
    hazards = check_doc.get("hazards")
    hazard_codes = [
        str(h.get("code", "")) for h in hazards if isinstance(h, Mapping)
    ] if isinstance(hazards, list) else []
    if "H_CT_SECRET_BRANCH" not in hazard_codes:
        failures.append(f"noble check missing H_CT_SECRET_BRANCH in hazards={hazard_codes!r}")

    fastvc = guard_doc.get("fastvc")
    if not isinstance(fastvc, Mapping):
        failures.append("noble guard-nssa missing fastvc object on red-team CT fixture")
    else:
        fvc_ct = int(fastvc.get("ct_hazard_count", 0))
        if fvc_ct <= 0:
            failures.append(f"noble guard-nssa --fastvc missed secret-branch CT hazard (ct_hazard_count={fvc_ct})")

    return len(failures) == 0, failures


def parse_args_csv(raw_args: str | None) -> tuple[int, ...]:
    """Parse comma-separated integer arguments for CLI `verify-nsrc`."""
    if raw_args is None or not raw_args.strip():
        return ()
    parsed: list[int] = []
    for part in raw_args.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            parsed.append(int(token, 0))
        except ValueError as exc:
            raise NobleToolchainError(
                NobleToolchainErrorCode.E_NOBLE_INVALID_ARGS,
                f"invalid integer argument `{token}` in --args `{raw_args}`",
            ) from exc
    return tuple(parsed)


# ---------------------------------------------------------------------------
# Imperative Shell (Executable Discovery, Subprocess Execution & Smoke Runner)
# ---------------------------------------------------------------------------


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _resolve_binary(
    binary_name: str,
    env_vars: Sequence[str],
    *,
    env: Mapping[str, str],
    home_dir: Path,
    which_fn: Callable[[str], str | None],
) -> ResolvedBinary:
    """Resolve one executable with strict fail-closed env-override semantics.

    Order:
      1. First non-empty env var in `env_vars` (if set and missing/non-executable, DO NOT
         silently fall through to PATH or `~/.local/bin` — return `ENV_OVERRIDE_MISSING`).
      2. `PATH` via `which_fn` (using `env["PATH"]` when available).
      3. `home_dir / ".local" / "bin" / binary_name`.
    """
    for var in env_vars:
        raw = str(env.get(var, "")).strip()
        if not raw:
            continue
        cand = Path(raw).expanduser()
        if _is_executable_file(cand):
            return ResolvedBinary(
                name=binary_name,
                path=cand.resolve(),
                source=BinaryResolutionSource.ENV_OVERRIDE,
                env_var=var,
                requested_value=raw,
            )
        return ResolvedBinary(
            name=binary_name,
            path=None,
            source=BinaryResolutionSource.ENV_OVERRIDE_MISSING,
            env_var=var,
            requested_value=raw,
        )

    found_on_path = which_fn(binary_name)
    if found_on_path:
        p = Path(found_on_path)
        if _is_executable_file(p):
            return ResolvedBinary(
                name=binary_name,
                path=p.resolve(),
                source=BinaryResolutionSource.PATH,
            )

    local_cand = home_dir / ".local" / "bin" / binary_name
    if _is_executable_file(local_cand):
        return ResolvedBinary(
            name=binary_name,
            path=local_cand.resolve(),
            source=BinaryResolutionSource.LOCAL_BIN,
        )

    return ResolvedBinary(
        name=binary_name,
        path=None,
        source=BinaryResolutionSource.MISSING,
    )


def _discover_lean_bin_dir(env: Mapping[str, str], home_dir: Path) -> Path | None:
    """Locate Lean 4.35 `bin` directory (`lean` + `leanexport`) without hardcoded user paths."""
    explicit_lean = str(env.get("NOBLE_LEAN_BIN_DIR", "")).strip()
    if explicit_lean:
        cand = Path(explicit_lean).expanduser()
        if _is_executable_file(cand / "lean") and _is_executable_file(cand / "leanexport"):
            return cand.resolve()
        return None

    explicit_tc = str(env.get("NOBLE_TOOLCHAIN_DIR", "")).strip()
    if explicit_tc:
        cand = Path(explicit_tc).expanduser() / "bin"
        if _is_executable_file(cand / "lean") and _is_executable_file(cand / "leanexport"):
            return cand.resolve()
        return None

    path_str = str(env.get("PATH", ""))
    if path_str:
        for entry in path_str.split(os.pathsep):
            if not entry:
                continue
            cand = Path(entry)
            if _is_executable_file(cand / "lean") and _is_executable_file(cand / "leanexport"):
                return cand.resolve()

    default_cand = home_dir / ".local" / "share" / "noble-lean-4.35.0" / "bin"
    if _is_executable_file(default_cand / "lean") and _is_executable_file(default_cand / "leanexport"):
        return default_cand.resolve()
    return None


def _discover_noble_repo_root(env: Mapping[str, str], home_dir: Path) -> Path | None:
    """Locate Noble repo root containing `NobleByteArrayReflectSem.lean` without hardcoded user paths."""
    rel_proof = Path("verification") / "gpu-lower" / "proofs" / "NobleByteArrayReflectSem.lean"

    explicit_root = str(env.get("NOBLE_REPO_ROOT", "")).strip()
    if explicit_root:
        cand = Path(explicit_root).expanduser()
        if (cand / rel_proof).is_file():
            return cand.resolve()
        return None

    for cand in (
        home_dir / "git" / "noble",
        home_dir / "git" / "OnixResearch" / "noble-lang",
        home_dir / "git" / "noble-lang",
    ):
        if (cand / rel_proof).is_file():
            return cand.resolve()
    return None


def discover_noble_toolchain(
    *,
    require_modern: bool = True,
    require_witness_check: bool = False,
    require_legacy_rust: bool = False,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> NobleToolchainPaths:
    """Discover modern and legacy Noble binaries with fail-closed validation.

    Resolution priority:
      - `noble`: `RSI_NOBLE_BIN` -> `PATH` -> `~/.local/bin/noble`
      - `noble-lower`: `NOBLE_LOWER_BIN` -> `PATH` -> `~/.local/bin/noble-lower`
      - `noble-witness-check`: `NOBLE_WITNESS_CHECK_BIN` -> `PATH` -> `~/.local/bin/noble-witness-check`
      - `noble-rust-to-nssa`: `NOBLE_RUST_TO_NSSA_BIN` -> `RSI_NOBLE_NSSA_BIN` -> `PATH` -> `~/.local/bin/noble-rust-to-nssa`
    """
    active_env: Mapping[str, str] = os.environ if env is None else env
    active_home = Path.home() if home_dir is None else Path(home_dir)

    if which_fn is None:
        env_path = active_env.get("PATH")

        def _default_which(name: str) -> str | None:
            return shutil.which(name, path=env_path) if env_path is not None else None

        resolved_which: Callable[[str], str | None] = _default_which
    else:
        resolved_which = which_fn

    r_noble = _resolve_binary(
        "noble",
        ("RSI_NOBLE_BIN",),
        env=active_env,
        home_dir=active_home,
        which_fn=resolved_which,
    )
    r_lower = _resolve_binary(
        "noble-lower",
        ("NOBLE_LOWER_BIN",),
        env=active_env,
        home_dir=active_home,
        which_fn=resolved_which,
    )
    r_witness = _resolve_binary(
        "noble-witness-check",
        ("NOBLE_WITNESS_CHECK_BIN",),
        env=active_env,
        home_dir=active_home,
        which_fn=resolved_which,
    )
    r_legacy = _resolve_binary(
        "noble-rust-to-nssa",
        ("NOBLE_RUST_TO_NSSA_BIN", "RSI_NOBLE_NSSA_BIN"),
        env=active_env,
        home_dir=active_home,
        which_fn=resolved_which,
    )

    if require_modern and not r_noble.found:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_BINARY_MISSING,
            (
                f"required `noble` binary missing (source={r_noble.source.value}, "
                f"env_var={r_noble.env_var}, requested={r_noble.requested_value!r})"
            ),
            detail={"resolution": r_noble.to_dict()},
        )

    if require_modern and not r_lower.found:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_LOWER_MISSING,
            (
                f"required `noble-lower` binary missing (source={r_lower.source.value}, "
                f"env_var={r_lower.env_var}, requested={r_lower.requested_value!r})"
            ),
            detail={"resolution": r_lower.to_dict()},
        )

    if require_witness_check and not r_witness.found:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_WITNESS_CHECK_MISSING,
            (
                f"required `noble-witness-check` binary missing (source={r_witness.source.value}, "
                f"env_var={r_witness.env_var}, requested={r_witness.requested_value!r})"
            ),
            detail={"resolution": r_witness.to_dict()},
        )

    if require_legacy_rust and not r_legacy.found:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_RUST_BINARY_MISSING,
            (
                f"required legacy `noble-rust-to-nssa` binary missing "
                f"(source={r_legacy.source.value}, env_var={r_legacy.env_var}, "
                f"requested={r_legacy.requested_value!r})"
            ),
            detail={"resolution": r_legacy.to_dict()},
        )

    return NobleToolchainPaths(
        noble=r_noble.path,
        noble_lower=r_lower.path,
        noble_witness_check=r_witness.path,
        noble_rust_to_nssa=r_legacy.path,
        resolutions=(r_noble, r_lower, r_witness, r_legacy),
        lean_bin_dir=_discover_lean_bin_dir(active_env, active_home),
        noble_repo_root=_discover_noble_repo_root(active_env, active_home),
    )


def _resolve_explicit_or_discovered(
    explicit_bin: str | Path | None,
    *,
    binary_kind: str,
    missing_code: NobleToolchainErrorCode,
    env: Mapping[str, str] | None,
    home_dir: Path | None,
    fail_closed: bool,
) -> Path | None:
    """Resolve an explicitly provided binary path or fall back to `discover_noble_toolchain`."""
    if explicit_bin is not None:
        raw = str(explicit_bin).strip()
        cand = Path(raw).expanduser() if raw else None
        if cand is not None and _is_executable_file(cand):
            return cand.resolve()
        active_env = os.environ if env is None else env
        if raw and os.sep not in raw:
            found = shutil.which(raw, path=active_env.get("PATH"))
            if found and _is_executable_file(Path(found)):
                return Path(found).resolve()
        if fail_closed:
            raise NobleToolchainError(
                missing_code,
                f"explicit `{binary_kind}` binary not found or not executable: {raw!r}",
                detail={"binary_kind": binary_kind, "requested": raw},
            )
        return None

    tc = discover_noble_toolchain(
        require_modern=(binary_kind in ("noble", "noble-lower")) and fail_closed,
        require_witness_check=(binary_kind == "noble-witness-check") and fail_closed,
        require_legacy_rust=(binary_kind == "noble-rust-to-nssa") and fail_closed,
        env=env,
        home_dir=home_dir,
    )
    mapping = {
        "noble": tc.noble,
        "noble-lower": tc.noble_lower,
        "noble-witness-check": tc.noble_witness_check,
        "noble-rust-to-nssa": tc.noble_rust_to_nssa,
    }
    return mapping[binary_kind]


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with explicit timeout and typed fail-closed exception conversion."""
    try:
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=dict(env) if env is not None else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_TIMEOUT,
            f"command timed out after {timeout_s:.1f}s: {' '.join(cmd)}",
            detail={"command": list(cmd), "timeout_s": timeout_s},
        ) from exc
    except OSError as exc:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_EXEC_FAILED,
            f"failed to execute command {' '.join(cmd)}: {exc}",
            detail={"command": list(cmd), "os_error": str(exc)},
        ) from exc


def compile_rust_via_noble_legacy(
    noble_source: str | None,
    *,
    noble_rust_bin: str | Path | None = None,
    dialect: str = "strict",
    timeout_s: float = 15.0,
    fail_closed: bool = True,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> NobleLegacyTranspileResult:
    """Compile a Noble Rust-subset function via `[noble_rust_bin, 'transpile', <rs_path>]`.

    Fixes the broken `_try_compile_noble_nssa` call site that omitted `transpile` and silently
    swallowed errors. Always preserves structured error codes, and raises `NobleToolchainError`
    whenever `fail_closed=True`.
    """
    if dialect not in _SUPPORTED_RUST_DIALECTS:
        err = NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_INVALID_ARGS,
            f"unsupported Noble Rust dialect `{dialect}` (expected one of {sorted(_SUPPORTED_RUST_DIALECTS)})",
        )
        if fail_closed:
            raise err
        return NobleLegacyTranspileResult(
            ok=False,
            noble_nssa_used=False,
            nssa_source="",
            stmts=None,
            copies=None,
            fn_name=None,
            ssa_blake3=None,
            arity=None,
            slots=None,
            frame_bytes=None,
            returncode=-1,
            command=(),
            error_code=err.code.value,
            error_message=err.message,
        )

    if noble_source is None or not str(noble_source).strip():
        err = NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_EMPTY_SOURCE,
            "cannot transpile empty Noble Rust source",
        )
        if fail_closed:
            raise err
        return NobleLegacyTranspileResult(
            ok=False,
            noble_nssa_used=False,
            nssa_source="",
            stmts=None,
            copies=None,
            fn_name=None,
            ssa_blake3=None,
            arity=None,
            slots=None,
            frame_bytes=None,
            returncode=-1,
            command=(),
            error_code=err.code.value,
            error_message=err.message,
        )

    resolved_bin = _resolve_explicit_or_discovered(
        noble_rust_bin,
        binary_kind="noble-rust-to-nssa",
        missing_code=NobleToolchainErrorCode.E_NOBLE_RUST_BINARY_MISSING,
        env=env,
        home_dir=home_dir,
        fail_closed=fail_closed,
    )
    if resolved_bin is None:
        return NobleLegacyTranspileResult(
            ok=False,
            noble_nssa_used=False,
            nssa_source="",
            stmts=None,
            copies=None,
            fn_name=None,
            ssa_blake3=None,
            arity=None,
            slots=None,
            frame_bytes=None,
            returncode=-1,
            command=(),
            error_code=NobleToolchainErrorCode.E_NOBLE_RUST_BINARY_MISSING.value,
            error_message="noble-rust-to-nssa binary missing",
        )

    with tempfile.TemporaryDirectory(prefix="noble_legacy_transpile_") as td:
        rs_path = Path(td) / "kernel.rs"
        rs_path.write_text(str(noble_source), encoding="utf-8")
        cmd: list[str] = [str(resolved_bin), "transpile"]
        if dialect != "strict":
            cmd.append(f"--dialect={dialect}")
        cmd.append(str(rs_path))
        try:
            proc = _run_subprocess(cmd, timeout_s=timeout_s, env=env)
        except NobleToolchainError as exc:
            if fail_closed:
                raise
            return NobleLegacyTranspileResult(
                ok=False,
                noble_nssa_used=False,
                nssa_source="",
                stmts=None,
                copies=None,
                fn_name=None,
                ssa_blake3=None,
                arity=None,
                slots=None,
                frame_bytes=None,
                returncode=-1,
                command=tuple(cmd),
                error_code=exc.code.value,
                error_message=exc.message,
            )

    result = parse_legacy_transpile_output(proc.stdout, proc.stderr, proc.returncode, cmd)
    if not result.ok and fail_closed:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_RUST_TRANSPILE_FAILED,
            f"noble-rust-to-nssa transpile failed ({result.error_code}): {result.error_message}",
            detail=result.to_dict(),
        )
    return result


def build_playground_env(
    *,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> dict[str, str]:
    """Build subprocess environment for `noble playground`, resolving Lean/repo root portably."""
    base_env = dict(os.environ if env is None else env)
    active_home = Path.home() if home_dir is None else Path(home_dir)

    has_base_ndjson = bool(
        str(base_env.get("NOBLE_BYTEARRAY_REF_BASE_NDJSON", "")).strip()
        or str(base_env.get("NOBLE_BASE_NDJSON", "")).strip()
    )
    if has_base_ndjson:
        return base_env

    if not str(base_env.get("NOBLE_LEAN_BIN_DIR", "")).strip() and not str(
        base_env.get("NOBLE_TOOLCHAIN_DIR", "")
    ).strip():
        lean_dir = _discover_lean_bin_dir(base_env, active_home)
        if lean_dir is not None:
            base_env["NOBLE_LEAN_BIN_DIR"] = str(lean_dir)

    if not str(base_env.get("NOBLE_REPO_ROOT", "")).strip():
        repo_root = _discover_noble_repo_root(base_env, active_home)
        if repo_root is not None:
            base_env["NOBLE_REPO_ROOT"] = str(repo_root)

    return base_env


def verify_nsrc_via_noble_playground(
    nsrc_source: str | Path,
    *,
    args: Sequence[int] = (),
    use_z3: bool = False,
    expected_return: int | None = None,
    require_parity: bool = True,
    require_bytearray_ref: bool = True,
    noble_bin: str | Path | None = None,
    timeout_s: float = 30.0,
    fail_closed: bool = True,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> NsrcPlaygroundResult:
    """Verify and execute a `.nsrc` kernel live via `noble playground --file <f.nsrc> [--args ...] [--z3] --json`."""
    resolved_bin = _resolve_explicit_or_discovered(
        noble_bin,
        binary_kind="noble",
        missing_code=NobleToolchainErrorCode.E_NOBLE_BINARY_MISSING,
        env=env,
        home_dir=home_dir,
        fail_closed=fail_closed,
    )
    if resolved_bin is None:
        return NsrcPlaygroundResult(
            ok=False,
            schema="",
            source_format="nsrc",
            fn_name="",
            args=tuple(int(a) for a in args),
            return_value=None,
            flat_eval_return_value=None,
            parity_ok=False,
            bytearray_ref_verified=False,
            execution_admitted=False,
            independent_kernel_verified=False,
            lowered_nssa="",
            ssa_blake3=None,
            wasm_blake3=None,
            wasm_bytes_len=None,
            cic_steps=None,
            z3_status={},
            returncode=-1,
            command=(),
            error_code=NobleToolchainErrorCode.E_NOBLE_BINARY_MISSING.value,
            error_message="noble binary missing",
        )

    child_env = build_playground_env(env=env, home_dir=home_dir)
    args_tuple = tuple(int(a) for a in args)

    def _invoke(nsrc_path: Path) -> NsrcPlaygroundResult:
        cmd: list[str] = [str(resolved_bin), "playground", "--file", str(nsrc_path)]
        if args_tuple:
            cmd.extend(["--args", ",".join(str(a) for a in args_tuple)])
        if use_z3:
            cmd.append("--z3")
        cmd.append("--json")

        try:
            proc = _run_subprocess(cmd, timeout_s=timeout_s, env=child_env)
        except NobleToolchainError as exc:
            if fail_closed:
                raise
            return NsrcPlaygroundResult(
                ok=False,
                schema="",
                source_format="nsrc",
                fn_name="",
                args=args_tuple,
                return_value=None,
                flat_eval_return_value=None,
                parity_ok=False,
                bytearray_ref_verified=False,
                execution_admitted=False,
                independent_kernel_verified=False,
                lowered_nssa="",
                ssa_blake3=None,
                wasm_blake3=None,
                wasm_bytes_len=None,
                cic_steps=None,
                z3_status={},
                returncode=-1,
                command=tuple(cmd),
                error_code=exc.code.value,
                error_message=exc.message,
            )

        if proc.returncode != 0:
            combined = (proc.stderr or proc.stdout or "").strip()
            err_code = extract_error_code_from_text(
                combined,
                NobleToolchainErrorCode.E_NOBLE_NSRC_PLAYGROUND_FAILED.value,
            )
            res = NsrcPlaygroundResult(
                ok=False,
                schema="",
                source_format="nsrc",
                fn_name="",
                args=args_tuple,
                return_value=None,
                flat_eval_return_value=None,
                parity_ok=False,
                bytearray_ref_verified=False,
                execution_admitted=False,
                independent_kernel_verified=False,
                lowered_nssa="",
                ssa_blake3=None,
                wasm_blake3=None,
                wasm_bytes_len=None,
                cic_steps=None,
                z3_status={},
                returncode=proc.returncode,
                command=tuple(cmd),
                error_code=err_code,
                error_message=combined[:400] or f"noble playground exited with code {proc.returncode}",
            )
            if fail_closed:
                raise NobleToolchainError(
                    NobleToolchainErrorCode.E_NOBLE_NSRC_PLAYGROUND_FAILED,
                    f"noble playground failed ({err_code}): {res.error_message}",
                    detail=res.to_dict(),
                )
            return res

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            msg = f"failed to parse JSON from noble playground: {exc}"
            if fail_closed:
                raise NobleToolchainError(
                    NobleToolchainErrorCode.E_NOBLE_BAD_JSON,
                    msg,
                    detail={"stdout_head": proc.stdout[:300]},
                ) from exc
            return NsrcPlaygroundResult(
                ok=False,
                schema="",
                source_format="nsrc",
                fn_name="",
                args=args_tuple,
                return_value=None,
                flat_eval_return_value=None,
                parity_ok=False,
                bytearray_ref_verified=False,
                execution_admitted=False,
                independent_kernel_verified=False,
                lowered_nssa="",
                ssa_blake3=None,
                wasm_blake3=None,
                wasm_bytes_len=None,
                cic_steps=None,
                z3_status={},
                returncode=proc.returncode,
                command=tuple(cmd),
                error_code=NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                error_message=msg,
            )

        if not isinstance(payload, Mapping):
            msg = "noble playground returned non-object JSON payload"
            if fail_closed:
                raise NobleToolchainError(NobleToolchainErrorCode.E_NOBLE_BAD_JSON, msg)
            return NsrcPlaygroundResult(
                ok=False,
                schema="",
                source_format="nsrc",
                fn_name="",
                args=args_tuple,
                return_value=None,
                flat_eval_return_value=None,
                parity_ok=False,
                bytearray_ref_verified=False,
                execution_admitted=False,
                independent_kernel_verified=False,
                lowered_nssa="",
                ssa_blake3=None,
                wasm_blake3=None,
                wasm_bytes_len=None,
                cic_steps=None,
                z3_status={},
                returncode=proc.returncode,
                command=tuple(cmd),
                error_code=NobleToolchainErrorCode.E_NOBLE_BAD_JSON.value,
                error_message=msg,
            )

        parsed = parse_playground_json_response(
            payload,
            args=args_tuple,
            command=cmd,
            returncode=proc.returncode,
            expected_return=expected_return,
            require_parity=require_parity,
            require_bytearray_ref=require_bytearray_ref,
        )
        if not parsed.ok and fail_closed:
            code = (
                NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH
                if parsed.error_code == NobleToolchainErrorCode.E_NOBLE_NSRC_PARITY_MISMATCH.value
                else NobleToolchainErrorCode.E_NOBLE_BAD_JSON
            )
            raise NobleToolchainError(
                code,
                parsed.error_message or "playground verification check failed",
                detail=parsed.to_dict(),
            )
        return parsed

    if isinstance(nsrc_source, Path):
        if not nsrc_source.is_file():
            err = NobleToolchainError(
                NobleToolchainErrorCode.E_NOBLE_EMPTY_SOURCE,
                f".nsrc source file does not exist: {nsrc_source}",
            )
            if fail_closed:
                raise err
            return NsrcPlaygroundResult(
                ok=False,
                schema="",
                source_format="nsrc",
                fn_name="",
                args=args_tuple,
                return_value=None,
                flat_eval_return_value=None,
                parity_ok=False,
                bytearray_ref_verified=False,
                execution_admitted=False,
                independent_kernel_verified=False,
                lowered_nssa="",
                ssa_blake3=None,
                wasm_blake3=None,
                wasm_bytes_len=None,
                cic_steps=None,
                z3_status={},
                returncode=-1,
                command=(),
                error_code=err.code.value,
                error_message=err.message,
            )
        return _invoke(nsrc_source)

    if not str(nsrc_source).strip():
        err = NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_EMPTY_SOURCE,
            "cannot verify empty .nsrc source",
        )
        if fail_closed:
            raise err
        return NsrcPlaygroundResult(
            ok=False,
            schema="",
            source_format="nsrc",
            fn_name="",
            args=args_tuple,
            return_value=None,
            flat_eval_return_value=None,
            parity_ok=False,
            bytearray_ref_verified=False,
            execution_admitted=False,
            independent_kernel_verified=False,
            lowered_nssa="",
            ssa_blake3=None,
            wasm_blake3=None,
            wasm_bytes_len=None,
            cic_steps=None,
            z3_status={},
            returncode=-1,
            command=(),
            error_code=err.code.value,
            error_message=err.message,
        )

    with tempfile.TemporaryDirectory(prefix="noble_nsrc_playground_") as td:
        nsrc_path = Path(td) / "kernel.nsrc"
        nsrc_path.write_text(str(nsrc_source), encoding="utf-8")
        return _invoke(nsrc_path)


def _run_json_cmd(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    env: Mapping[str, str] | None,
) -> tuple[int, dict[str, Any] | None, str, str]:
    proc = _run_subprocess(cmd, timeout_s=timeout_s, env=env)
    parsed: dict[str, Any] | None = None
    if proc.stdout.strip():
        try:
            obj = json.loads(proc.stdout)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    return proc.returncode, parsed, proc.stdout, proc.stderr


def run_noble_toolchain_smoke(
    *,
    require_legacy_rust: bool = False,
    timeout_s: float = 20.0,
    fail_closed: bool = False,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
    valid_nssa: str = DEFAULT_VALID_CT_NSSA,
    valid_nssa_fn: str = DEFAULT_VALID_CT_NSSA_FN,
    malformed_nssa_cases: Sequence[tuple[str, str]] = DEFAULT_MALFORMED_NSSA_CASES,
    ct_leaky_nssa: str = DEFAULT_CT_LEAKY_NSSA,
    nsrc_source: str = DEFAULT_NSRC_SMOKE_SOURCE,
    nsrc_args: Sequence[int] = DEFAULT_NSRC_SMOKE_ARGS,
    nsrc_expected_return: int = DEFAULT_NSRC_SMOKE_EXPECTED_RETURN,
) -> NobleToolchainSmokeReport:
    """Run all 4 live pre-GPU Noble toolchain smoke & red-team gates in < 5s.

    Checks:
      1. `valid_ct_nssa_pipeline`: Valid `.nssa` with `// @contract.ct` passes `noble check`,
         `noble guard-nssa --fastvc`, and `noble-lower compile-store-world-regalloc`.
      2. `red_team_malformed_nssa`: Malformed `.nssa` (semicolon + early `ret` inside `if`)
         MUST FAIL `noble check` as expected (`returncode != 0`).
      3. `red_team_ct_secret_branch`: Secret-branching `.nssa` with `// @contract.ct` MUST FAIL
         CT hygiene with `ct_hazard_count > 0` on both `noble check` and `noble guard-nssa --fastvc`.
      4. `nsrc_playground_and_legacy`: Live `.nsrc` verification via `noble playground` (plus
         explicit `noble-rust-to-nssa --help` contract check when `require_legacy_rust=True`).
    """
    t0 = time.monotonic()
    toolchain = discover_noble_toolchain(
        require_modern=True,
        require_legacy_rust=require_legacy_rust,
        env=env,
        home_dir=home_dir,
    )
    assert toolchain.noble is not None
    assert toolchain.noble_lower is not None

    checks: list[SmokeCheckResult] = []
    with tempfile.TemporaryDirectory(prefix="noble_toolchain_smoke_") as td:
        work = Path(td)

        # --- Check 1: Valid CT .nssa through check + guard-nssa --fastvc + noble-lower ---
        c1_t0 = time.monotonic()
        valid_path = work / "valid_ct.nssa"
        valid_path.write_text(valid_nssa, encoding="utf-8")
        out_bin = work / f"{valid_nssa_fn}.bin"
        out_elf = work / f"{valid_nssa_fn}.so"

        c1_failures: list[str] = []
        check_rc, check_doc, _, check_err = _run_json_cmd(
            [str(toolchain.noble), "check", str(valid_path), "--json"],
            timeout_s=timeout_s,
            env=env,
        )
        if check_rc != 0 or check_doc is None:
            c1_failures.append(f"noble check failed (rc={check_rc}): {check_err.strip()[:200]}")

        guard_rc, guard_doc, _, guard_err = _run_json_cmd(
            [str(toolchain.noble), "guard-nssa", str(valid_path), "--fastvc", "--json"],
            timeout_s=timeout_s,
            env=env,
        )
        if guard_rc != 0 or guard_doc is None:
            c1_failures.append(f"noble guard-nssa failed (rc={guard_rc}): {guard_err.strip()[:200]}")

        lower_rc, lower_doc, _, lower_err = _run_json_cmd(
            [
                str(toolchain.noble_lower),
                "compile-store-world-regalloc",
                "--ssa",
                str(valid_path),
                "--fn-name",
                valid_nssa_fn,
                "--out-bin",
                str(out_bin),
                "--out-elf",
                str(out_elf),
                "--json",
            ],
            timeout_s=timeout_s,
            env=env,
        )
        if lower_rc != 0 or lower_doc is None:
            c1_failures.append(f"noble-lower failed (rc={lower_rc}): {lower_err.strip()[:200]}")

        bin_size = out_bin.stat().st_size if out_bin.is_file() else 0
        elf_size = out_elf.stat().st_size if out_elf.is_file() else 0

        if not c1_failures and check_doc is not None and guard_doc is not None and lower_doc is not None:
            c1_ok, eval_failures = evaluate_valid_ct_nssa_outputs(
                check_doc=check_doc,
                guard_doc=guard_doc,
                lower_doc=lower_doc,
                expected_fn=valid_nssa_fn,
                bin_size=bin_size,
                elf_size=elf_size,
            )
            c1_failures.extend(eval_failures)
        else:
            c1_ok = False

        checks.append(
            SmokeCheckResult(
                name="valid_ct_nssa_pipeline",
                passed=c1_ok,
                elapsed_ms=(time.monotonic() - c1_t0) * 1000.0,
                error_code=None if c1_ok else NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED.value,
                error_message=None if c1_ok else "; ".join(c1_failures),
                detail={
                    "fn_name": valid_nssa_fn,
                    "check_ssa_blake3": check_doc.get("ssa_blake3") if check_doc else None,
                    "fastvc_ct_hazard_count": (
                        guard_doc.get("fastvc", {}).get("ct_hazard_count")
                        if isinstance(guard_doc, Mapping)
                        and isinstance(guard_doc.get("fastvc"), Mapping)
                        else None
                    ),
                    "regalloc_text_len": lower_doc.get("regalloc_text_len") if lower_doc else None,
                    "elf_blake3": lower_doc.get("elf_blake3") if lower_doc else None,
                    "bin_size": bin_size,
                    "elf_size": elf_size,
                },
            )
        )

        # --- Check 2: Red-team malformed .nssa MUST FAIL noble check ---
        c2_t0 = time.monotonic()
        c2_failures: list[str] = []
        c2_cases_detail: list[dict[str, Any]] = []
        if not malformed_nssa_cases:
            c2_failures.append("malformed_nssa_cases must not be empty")
        for idx, (label, bad_src) in enumerate(malformed_nssa_cases):
            bad_path = work / f"malformed_{idx}_{label}.nssa"
            bad_path.write_text(bad_src, encoding="utf-8")
            proc = _run_subprocess(
                [str(toolchain.noble), "check", str(bad_path), "--json"],
                timeout_s=timeout_s,
                env=env,
            )
            combined = (proc.stderr or proc.stdout or "").strip()
            rejected = proc.returncode != 0
            c2_cases_detail.append(
                {
                    "label": label,
                    "rejected": rejected,
                    "returncode": proc.returncode,
                    "diagnostic_head": combined[:180],
                }
            )
            if not rejected:
                c2_failures.append(
                    f"malformed fixture `{label}` unexpectedly PASSED noble check (rc=0)"
                )

        c2_ok = len(c2_failures) == 0
        checks.append(
            SmokeCheckResult(
                name="red_team_malformed_nssa",
                passed=c2_ok,
                elapsed_ms=(time.monotonic() - c2_t0) * 1000.0,
                error_code=None if c2_ok else NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED.value,
                error_message=None if c2_ok else "; ".join(c2_failures),
                detail={"cases": c2_cases_detail},
            )
        )

        # --- Check 3: Red-team secret-branching .nssa with // @contract.ct MUST report ct_hazard_count > 0 ---
        c3_t0 = time.monotonic()
        leaky_path = work / "leaky_ct.nssa"
        leaky_path.write_text(ct_leaky_nssa, encoding="utf-8")
        c3_failures: list[str] = []

        l_check_rc, l_check_doc, _, l_check_err = _run_json_cmd(
            [str(toolchain.noble), "check", str(leaky_path), "--json"],
            timeout_s=timeout_s,
            env=env,
        )
        l_guard_rc, l_guard_doc, _, l_guard_err = _run_json_cmd(
            [str(toolchain.noble), "guard-nssa", str(leaky_path), "--fastvc", "--json"],
            timeout_s=timeout_s,
            env=env,
        )
        if l_check_rc != 0 or l_check_doc is None:
            c3_failures.append(f"noble check failed on CT red-team fixture (rc={l_check_rc}): {l_check_err.strip()[:200]}")
        if l_guard_rc != 0 or l_guard_doc is None:
            c3_failures.append(
                f"noble guard-nssa failed on CT red-team fixture (rc={l_guard_rc}): {l_guard_err.strip()[:200]}"
            )
        if not c3_failures and l_check_doc is not None and l_guard_doc is not None:
            c3_ok, eval_ct_failures = evaluate_ct_redteam_outputs(
                check_doc=l_check_doc,
                guard_doc=l_guard_doc,
            )
            c3_failures.extend(eval_ct_failures)
        else:
            c3_ok = False

        checks.append(
            SmokeCheckResult(
                name="red_team_ct_secret_branch",
                passed=c3_ok,
                elapsed_ms=(time.monotonic() - c3_t0) * 1000.0,
                error_code=None if c3_ok else NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED.value,
                error_message=None if c3_ok else "; ".join(c3_failures),
                detail={
                    "check_ct_hazard_count": l_check_doc.get("ct_hazard_count") if l_check_doc else None,
                    "fastvc_ct_hazard_count": (
                        l_guard_doc.get("fastvc", {}).get("ct_hazard_count")
                        if isinstance(l_guard_doc, Mapping)
                        and isinstance(l_guard_doc.get("fastvc"), Mapping)
                        else None
                    ),
                },
            )
        )

        # --- Check 4: Live .nsrc via noble playground (+ optional legacy rust CLI check) ---
        c4_t0 = time.monotonic()
        c4_failures: list[str] = []
        pg_res = verify_nsrc_via_noble_playground(
            nsrc_source,
            args=nsrc_args,
            expected_return=nsrc_expected_return,
            require_parity=True,
            require_bytearray_ref=True,
            noble_bin=toolchain.noble,
            timeout_s=timeout_s,
            fail_closed=False,
            env=env,
            home_dir=home_dir,
        )
        if not pg_res.ok:
            c4_failures.append(f"noble playground .nsrc failed ({pg_res.error_code}): {pg_res.error_message}")

        legacy_detail: dict[str, Any] = {"checked": False}
        if require_legacy_rust:
            assert toolchain.noble_rust_to_nssa is not None
            legacy_proc = _run_subprocess(
                [str(toolchain.noble_rust_to_nssa), "--help"],
                timeout_s=timeout_s,
                env=env,
            )
            help_text = (legacy_proc.stdout + "\n" + legacy_proc.stderr).strip()
            legacy_ok = (
                legacy_proc.returncode in (0, 2)
                and "noble-rust-to-nssa" in help_text
                and "transpile" in help_text
            )
            legacy_detail = {
                "checked": True,
                "ok": legacy_ok,
                "returncode": legacy_proc.returncode,
                "has_transpile_subcommand": "transpile" in help_text,
            }
            if not legacy_ok:
                c4_failures.append(
                    f"legacy noble-rust-to-nssa --help contract failed (rc={legacy_proc.returncode})"
                )

        c4_ok = len(c4_failures) == 0
        checks.append(
            SmokeCheckResult(
                name="nsrc_playground_and_legacy",
                passed=c4_ok,
                elapsed_ms=(time.monotonic() - c4_t0) * 1000.0,
                error_code=None if c4_ok else NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED.value,
                error_message=None if c4_ok else "; ".join(c4_failures),
                detail={
                    "fn_name": pg_res.fn_name,
                    "return_value": pg_res.return_value,
                    "expected_return": nsrc_expected_return,
                    "parity_ok": pg_res.parity_ok,
                    "bytearray_ref_verified": pg_res.bytearray_ref_verified,
                    "ssa_blake3": pg_res.ssa_blake3,
                    "wasm_bytes_len": pg_res.wasm_bytes_len,
                    "legacy_rust": legacy_detail,
                },
            )
        )

    all_passed = all(c.passed for c in checks)
    report = NobleToolchainSmokeReport(
        schema=SMOKE_SCHEMA_V1,
        passed=all_passed,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
        require_legacy_rust=require_legacy_rust,
        toolchain=toolchain,
        checks=tuple(checks),
    )
    if not all_passed and fail_closed:
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_SMOKE_FAILED,
            f"Noble toolchain smoke failed checks: {', '.join(report.failed_checks)}",
            detail=report.to_dict(),
        )
    return report


# ---------------------------------------------------------------------------
# Thin CLI Entrypoint (`discover`, `smoke`, `verify-nsrc`)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="noble_toolchain_guard",
        description="Fail-closed Noble toolchain discovery, pre-GPU smoke gate, and .nsrc playground verifier.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_disc = sub.add_parser("discover", help="Discover modern and legacy Noble binaries fail-closed.")
    p_disc.add_argument(
        "--require-modern",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require `noble` and `noble-lower` binaries (default: true).",
    )
    p_disc.add_argument(
        "--require-witness-check",
        action="store_true",
        default=False,
        help="Require `noble-witness-check` binary.",
    )
    p_disc.add_argument(
        "--require-legacy-rust",
        action="store_true",
        default=False,
        help="Require legacy `noble-rust-to-nssa` binary (e.g., for v58_anchors_16).",
    )
    p_disc.add_argument("--json", action="store_true", default=True, help="Emit JSON output.")

    p_smoke = sub.add_parser("smoke", help="Run 4 live Noble toolchain smoke and red-team checks (<5s).")
    p_smoke.add_argument(
        "--require-legacy-rust",
        action="store_true",
        default=False,
        help="Also verify legacy `noble-rust-to-nssa --help` contract.",
    )
    p_smoke.add_argument("--timeout", type=float, default=20.0, help="Per-command timeout in seconds.")
    p_smoke.add_argument("--json", action="store_true", default=True, help="Emit JSON output.")

    p_nsrc = sub.add_parser("verify-nsrc", help="Verify a .nsrc file live via `noble playground`.")
    p_nsrc.add_argument("--file", required=True, help="Path to `.nsrc` kernel file.")
    p_nsrc.add_argument("--args", default="", help="Comma-separated integer arguments (e.g. 4660,255).")
    p_nsrc.add_argument("--z3", action="store_true", default=False, help="Enable Z3 QF_BV check.")
    p_nsrc.add_argument(
        "--expected-return",
        type=int,
        default=None,
        help="Optional expected integer return value.",
    )
    p_nsrc.add_argument("--timeout", type=float, default=30.0, help="Command timeout in seconds.")
    p_nsrc.add_argument("--json", action="store_true", default=True, help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if ns.subcommand == "discover":
            tc = discover_noble_toolchain(
                require_modern=bool(ns.require_modern),
                require_witness_check=bool(ns.require_witness_check),
                require_legacy_rust=bool(ns.require_legacy_rust),
            )
            print(json.dumps(tc.to_dict(), indent=2, sort_keys=True))
            return 0
        if ns.subcommand == "smoke":
            report = run_noble_toolchain_smoke(
                require_legacy_rust=bool(ns.require_legacy_rust),
                timeout_s=float(ns.timeout),
                fail_closed=False,
            )
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            return 0 if report.passed else 1
        if ns.subcommand == "verify-nsrc":
            parsed_args = parse_args_csv(ns.args)
            res = verify_nsrc_via_noble_playground(
                Path(ns.file),
                args=parsed_args,
                use_z3=bool(ns.z3),
                expected_return=ns.expected_return,
                timeout_s=float(ns.timeout),
                fail_closed=False,
            )
            print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
            return 0 if res.ok else 1
        raise NobleToolchainError(
            NobleToolchainErrorCode.E_NOBLE_INVALID_ARGS,
            f"unknown subcommand: {ns.subcommand!r}",
        )
    except NobleToolchainError as exc:
        print(json.dumps(exc.to_dict(), indent=2, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
