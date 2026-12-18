"""Strictly read-only OnixResearch/noble live compiler verification bridge.

CRITICAL INVARIANT — ``noble_repo_writes = 0``:
    This module treats ``/workspace/git/noble`` as 100% strictly read-only.
    It NEVER edits, creates, touches, locks, or runs ``cargo`` inside the live
    ``noble`` worktree or its ``target/`` directory. All git metadata lookups
    use ``git --no-optional-locks``, all ephemeral `.nssa` probe files are
    created strictly inside ``/tmp`` (verified via ``os.path.realpath`` to be
    outside ``noble_repo``), and subprocesses execute with ``cwd="/tmp"``.

Parity Audit (`tools/nemotron-rsi/swarm_comm/noble_ssa_verifier.py` vs
`OnixResearch/noble` `crates/noble-ssa/src/{ssa_surface,nssa_module}.rs`):
    1. Common-core exact-parity BV64 ops (13 ops across Python verifier,
       `ssa_surface.rs`, and `nssa_module.rs`):
       `i64.add`, `i64.sub`, `i64.mul`, `i64.and`, `i64.or`, `i64.xor`,
       `i64.shl`, `i64.shr` (logical right shift, `& 63` masked),
       `i64.neg`, `i64.eq`, `i64.lt` (signed), `i64.gt` (signed), `i64.ult`.
    2. Python-only BV64 extensions NOT accepted by `ssa_surface.rs` or
       `nssa_module.rs` (4 ops — will be rejected by real `noble-lower`!):
       - `i64.lshr`: Python alias for `i64.shr`; real `noble-ssa` only accepts
         `i64.shr`.
       - `i64.ashr`: Python arithmetic right shift; `ssa_surface.rs` has no
         arithmetic right shift, and `nssa_module.rs` spells it `i64.sar`.
       - `i64.not`: Python unary bitwise NOT; real `noble-ssa` uses
         `i64.xor %x, -1`.
       - `i64.select`: Python ternary select; real `noble-ssa` uses structured
         `%out = if %cond { yield %then } else { yield %else }`.
    3. Real `noble-ssa` features outside the Python scalar BV64 verifier:
       - `nssa_module.rs` (`noble-lower check <file.nssa>`): `i64.sar`,
         `i64.ne`, `i64.le`, `i64.ge`, `i64.ule`, `i64.ugt`, `i64.uge`,
         `f64.*`, `buf.{load,store}`, `if`/`else`/`yield`, `iterate`, `case`,
         `pair`/`unpair`, `struct.{new,get}`, and multi-function modules.
       - `ssa_surface.rs` (`noble-lower` JSON `mode: "lower-noble-ssa"`):
         `f64.{add,sub,mul,div,abs}`, `i64.to_f64`, `f64.to_i64`, `inl`/`inr`,
         `pair`/`unpair`, `buf.{load,store}`, `if`/`else`/`yield`, `case`,
         `iterate`.
    4. Syntax & error-code nuances:
       - Semicolons (`;`) are tokenized/ignored in Rust (`skip_semis()`),
         whereas Python is strictly line-oriented.
       - Rust requires commas between multi-arg operands; Python accepts
         commas or whitespace (emit commas for dual compatibility).
       - Redefinition error code matches (`E_SSA_REDEF`); undefined register is
         `E_SSA_UNDEF` in Rust vs `E_SSA_UNDEF_VAR` in Python.
       - Alpha-normalized digest: Rust uses `BLAKE3("noble-ssa-alpha/v1", ...)`
         keeping function name (`%0`, `%1`, ...); Python uses SHA-256 with
         erased function name `_` (`%p0`, ..., `%v0`, ...).
       - `crates/noble-ssa` is a library crate (`[lib] noble_ssa`); the
         workspace compiler CLI binary is `crates/noble-lower` (`noble-lower`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Literal, Sequence

# Support running both via `python3 -m unittest tools/nemotron-rsi/lab_bridges/...`
# and via package import when `tools/nemotron-rsi` is on `sys.path`.
_NEMOTRON_RSI_DIR = str(Path(__file__).resolve().parent.parent)
if _NEMOTRON_RSI_DIR not in sys.path:
    sys.path.insert(0, _NEMOTRON_RSI_DIR)

from swarm_comm.noble_ssa_verifier import (  # noqa: E402
    E_SSA_HIDDEN_FAIL,
    E_SSA_NONE,
    E_SSA_PUBLIC_FAIL,
    SsaError,
    SsaVerifyReport,
    parse_noble_ssa,
    verify_noble_ssa,
)

DEFAULT_NOBLE_REPO = "/workspace/git/noble"
NOBLE_REPO_WRITES = 0

NobleCliStatus = Literal["passed", "failed", "skipped_no_binary"]

# 13 BV64 ops with exact syntax + semantics parity across Python verifier,
# `crates/noble-ssa/src/ssa_surface.rs`, and `crates/noble-ssa/src/nssa_module.rs`.
NOBLE_SSA_COMMON_CORE_OPS: frozenset[str] = frozenset(
    {
        "i64.add",
        "i64.sub",
        "i64.mul",
        "i64.and",
        "i64.or",
        "i64.xor",
        "i64.shl",
        "i64.shr",
        "i64.neg",
        "i64.eq",
        "i64.lt",
        "i64.gt",
        "i64.ult",
    }
)

# 4 ops accepted by `swarm_comm.noble_ssa_verifier` that are NOT accepted by
# real `crates/noble-ssa/src/{ssa_surface,nssa_module}.rs`.
PYTHON_ONLY_SSA_OPS: frozenset[str] = frozenset(
    {
        "i64.lshr",
        "i64.ashr",
        "i64.not",
        "i64.select",
    }
)

# Additional scalar i64 ops accepted by `nssa_module.rs` (`noble-lower check`)
# that are not yet in `noble_ssa_verifier.py` or `ssa_surface.rs`.
NSSA_MODULE_ONLY_I64_OPS: frozenset[str] = frozenset(
    {
        "i64.sar",
        "i64.ne",
        "i64.le",
        "i64.ge",
        "i64.ule",
        "i64.ugt",
        "i64.uge",
    }
)

NOBLE_SSA_PARITY_NOTES: dict[str, object] = {
    "common_core_i64_ops": sorted(NOBLE_SSA_COMMON_CORE_OPS),
    "python_only_i64_ops": sorted(PYTHON_ONLY_SSA_OPS),
    "nssa_module_only_i64_ops": sorted(NSSA_MODULE_ONLY_I64_OPS),
    "op_spellings": {
        "logical_shift_right": {
            "noble_ssa": "i64.shr",
            "python_verifier": ["i64.shr", "i64.lshr"],
        },
        "arithmetic_shift_right": {
            "ssa_surface": None,
            "nssa_module": "i64.sar",
            "python_verifier": "i64.ashr",
        },
        "bitwise_not": {
            "noble_ssa": "i64.xor %x, -1 (no unary i64.not)",
            "python_verifier": "i64.not",
        },
        "conditional_select": {
            "noble_ssa": "%out = if %c { yield %t } else { yield %e }",
            "python_verifier": "i64.select",
        },
    },
    "error_codes": {
        "redef": {"noble_ssa": "E_SSA_REDEF", "python_verifier": "E_SSA_REDEF"},
        "undef": {"noble_ssa": "E_SSA_UNDEF", "python_verifier": "E_SSA_UNDEF_VAR"},
    },
    "cli_entrypoints": {
        "noble-ssa": "library crate only ([lib] noble_ssa; no [[bin]])",
        "noble-lower": (
            "workspace compiler binary: `noble-lower check <FILE.nssa>`, "
            "`noble-lower merkle-hash <FILE.nssa>`, or stdin JSON "
            "`{\"mode\":\"lower-noble-ssa\",\"ssa_source\":\"...\"}`"
        ),
        "noble-stepper": (
            "standalone tools/noble-stepper binary (stdin JSON batch "
            "prefix-masking stepper; not a .nssa file checker)"
        ),
    },
}

_STATIC_OK_ERROR_CODES = frozenset(
    {
        E_SSA_NONE,
        E_SSA_PUBLIC_FAIL,
        E_SSA_HIDDEN_FAIL,
    }
)

_DEFAULT_BINARY_CANDIDATES = (
    "noble-lower",
    "noble",
    "noble-ssa",
    "noble-stepper",
)


def _is_subpath(child: str | os.PathLike[str], parent: str | os.PathLike[str]) -> bool:
    """Return True if ``child`` resolves to ``parent`` or inside ``parent``."""
    try:
        child_real = os.path.realpath(os.fspath(child))
        parent_real = os.path.realpath(os.fspath(parent))
        return os.path.commonpath([child_real, parent_real]) == parent_real
    except ValueError:
        return False


def get_noble_git_commit(
    noble_repo: str | os.PathLike[str] = DEFAULT_NOBLE_REPO,
    *,
    timeout_s: float = 5.0,
) -> str | None:
    """Read pinned HEAD SHA from ``noble_repo`` with zero writes or locks.

    Uses ``git --no-optional-locks -C <noble_repo> rev-parse HEAD``. Returns
    ``None`` gracefully if ``noble_repo`` does not exist or is not a git repo.
    """
    repo_str = os.fspath(noble_repo)
    if not os.path.isdir(repo_str):
        return None
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", repo_str, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    if len(commit) == 40 and all(c in "0123456789abcdefABCDEF" for c in commit):
        return commit.lower()
    return commit or None


def discover_noble_binary(
    noble_bin: str | os.PathLike[str] | None = None,
    *,
    noble_repo: str | os.PathLike[str] = DEFAULT_NOBLE_REPO,
) -> str | None:
    """Locate an executable ``noble`` compiler binary strictly read-only.

    Behavior:
    - If ``noble_bin`` is explicitly passed: check ONLY that path (executable
      regular file or lookup via ``shutil.which`` if bare name) and return
      ``None`` if missing so explicit test overrides never silently fall back.
    - If ``noble_bin`` is ``None``: check env vars ``NOBLE_LOWER_BIN`` /
      ``NOBLE_BIN``, then ``PATH``, then already-compiled binaries under
      ``<noble_repo>/target/{release,debug}/`` (pure read-only ``stat``).
    """
    if noble_bin is not None:
        raw = os.fspath(noble_bin).strip()
        if not raw:
            return None
        if os.path.sep in raw or (os.path.altsep and os.path.altsep in raw):
            return raw if (os.path.isfile(raw) and os.access(raw, os.X_OK)) else None
        return shutil.which(raw)

    for env_key in ("NOBLE_LOWER_BIN", "NOBLE_BIN"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val and os.path.isfile(env_val) and os.access(env_val, os.X_OK):
            return env_val

    for name in _DEFAULT_BINARY_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found

    repo_str = os.fspath(noble_repo)
    if os.path.isdir(repo_str):
        for profile in ("release", "debug"):
            for name in _DEFAULT_BINARY_CANDIDATES:
                cand = os.path.join(repo_str, "target", profile, name)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand

    return None


def check_ssa_surface_compatibility(code: str) -> tuple[str, ...]:
    """Check whether ``code`` stays inside the exact-parity 13-op `noble-ssa/0` core.

    Returns a tuple of human-readable parity warnings (empty if strictly within
    the 13-op common core shared by Python, `ssa_surface.rs`, and `nssa_module.rs`).
    """
    warnings: list[str] = []
    try:
        fn = parse_noble_ssa(code)
    except SsaError:
        return ()

    seen_ops: set[str] = set()
    for ins in fn.instrs:
        if ins.op in PYTHON_ONLY_SSA_OPS and ins.op not in seen_ops:
            seen_ops.add(ins.op)
            if ins.op == "i64.lshr":
                warnings.append(
                    "op `i64.lshr` is a Python-only alias; real noble-ssa requires `i64.shr`"
                )
            elif ins.op == "i64.ashr":
                warnings.append(
                    "op `i64.ashr` is Python-only; `nssa_module.rs` spells it `i64.sar` "
                    "and `ssa_surface.rs` has no arithmetic right shift"
                )
            elif ins.op == "i64.not":
                warnings.append(
                    "op `i64.not` is Python-only; real noble-ssa requires `i64.xor %x, -1`"
                )
            elif ins.op == "i64.select":
                warnings.append(
                    "op `i64.select` is Python-only; real noble-ssa uses structured `if ... else`"
                )
    return tuple(warnings)


@dataclass(frozen=True)
class DualVerifyResult:
    """Honest structured receipt from dual Python BV64 + live Noble CLI checks.

    Fields:
    - ``python_ok``: True iff the candidate parsed, passed static SSA checks,
      and matched all public + hidden BV64 spec vectors.
    - ``python_static_ok``: True iff the candidate passed static syntax & SSA
      well-formedness checks in Python (even if it failed dynamic spec tests).
    - ``python_err_code``: Exact ``E_NONE`` or ``E_SSA_*`` code.
    - ``noble_cli_status``: ``"passed" | "failed" | "skipped_no_binary"``.
    - ``noble_git_commit``: Pinned 40-hex git HEAD of ``noble_repo`` (or ``None``).
    - ``noble_repo_writes``: Always ``0`` (enforced read-only invariant).
    - ``parity_ok``:
        * ``True`` when live CLI ran and agreed with ``python_static_ok``.
        * ``False`` when live CLI ran and disagreed with ``python_static_ok``.
        * ``None`` when ``noble_cli_status == "skipped_no_binary"`` (honestly
          unverified rather than falsely claiming parity passed).
    """

    python_ok: bool
    python_static_ok: bool
    python_err_code: str
    python_report: SsaVerifyReport
    noble_cli_status: NobleCliStatus
    noble_git_commit: str | None
    noble_repo_writes: int
    parity_ok: bool | None
    parity_detail: str
    noble_cli_binary: str | None = None
    noble_cli_mode: str = "check"
    noble_cli_returncode: int | None = None
    noble_cli_stdout: str = ""
    noble_cli_stderr: str = ""
    surface_compat_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["surface_compat_warnings"] = list(self.surface_compat_warnings)
        return data


def _interpret_cli_outcome(returncode: int, stdout: str) -> bool:
    """Fail-closed interpretation of `noble-lower` / `noble` CLI exit & JSON output."""
    if returncode != 0:
        return False
    stripped = stdout.strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return True
        if isinstance(payload, dict):
            if payload.get("status") in ("error", "rejected", "failed"):
                return False
            if payload.get("valid") is False or payload.get("ok") is False:
                return False
    return True


def _run_noble_cli_readonly(
    code: str,
    binary_path: str,
    *,
    noble_repo: str | os.PathLike[str] = DEFAULT_NOBLE_REPO,
    cli_mode: Literal["check", "lower-noble-ssa"] = "check",
    cli_subcommand: Sequence[str] | None = None,
    timeout_s: float = 15.0,
) -> tuple[NobleCliStatus, int | None, str, str]:
    """Invoke a live `noble` / `noble-lower` binary with temp files strictly in `/tmp`.

    Enforces ``noble_repo_writes = 0`` by:
    1. Creating any temporary `.nssa` file strictly under ``/tmp`` and asserting
       its resolved path is outside ``noble_repo``.
    2. Running the child process with ``cwd="/tmp"``.
    3. Unconditionally deleting the temporary `.nssa` file in ``finally``.
    """
    tmp_root = "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()
    if _is_subpath(tmp_root, noble_repo):
        raise RuntimeError(
            f"Refusing to run noble CLI: temp root {tmp_root!r} overlaps noble_repo {noble_repo!r}"
        )

    if cli_mode == "lower-noble-ssa" and cli_subcommand is None:
        req_payload = json.dumps({"mode": "lower-noble-ssa", "ssa_source": code})
        try:
            proc = subprocess.run(
                [binary_path],
                input=req_payload,
                capture_output=True,
                text=True,
                cwd=tmp_root,
                timeout=timeout_s,
                check=False,
            )
            passed = _interpret_cli_outcome(proc.returncode, proc.stdout)
            return (
                "passed" if passed else "failed",
                proc.returncode,
                proc.stdout[:512],
                proc.stderr[:512],
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return ("failed", None, "", f"{type(exc).__name__}: {exc}")

    subcmd = tuple(cli_subcommand) if cli_subcommand is not None else ("check",)
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="noble_bridge_",
            suffix=".nssa",
            dir=tmp_root,
            delete=False,
            encoding="utf-8",
        ) as fh:
            fh.write(code)
            tmp_path = fh.name

        if _is_subpath(tmp_path, noble_repo):
            raise RuntimeError(
                f"Invariant violation: temp file {tmp_path!r} resolved inside noble_repo"
            )

        proc = subprocess.run(
            [binary_path, *subcmd, tmp_path],
            capture_output=True,
            text=True,
            cwd=tmp_root,
            timeout=timeout_s,
            check=False,
        )
        passed = _interpret_cli_outcome(proc.returncode, proc.stdout)
        return (
            "passed" if passed else "failed",
            proc.returncode,
            proc.stdout[:512],
            proc.stderr[:512],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ("failed", None, "", f"{type(exc).__name__}: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def verify_noble_ssa_dual(
    code: str,
    spec: Callable[..., int],
    noble_bin: str | os.PathLike[str] | None = None,
    *,
    expected_params: int | None = None,
    public_vectors: Sequence[Sequence[int]] | None = None,
    hidden_vectors: Sequence[Sequence[int]] | None = None,
    seed: int = 0x5531_7950_ED01_2026,
    n_public: int = 3,
    n_hidden: int = 125,
    noble_repo: str | os.PathLike[str] = DEFAULT_NOBLE_REPO,
    cli_mode: Literal["check", "lower-noble-ssa"] = "check",
    cli_subcommand: Sequence[str] | None = None,
    timeout_s: float = 15.0,
) -> DualVerifyResult:
    """Run dual verification: millisecond Python BV64 oracle + read-only Noble CLI.

    Step 1: Runs ``swarm_comm.noble_ssa_verifier.verify_noble_ssa`` with exact
        ``E_SSA_*`` error codes and strict public-vs-hidden firewall.
    Step 2: Discovers/validates ``noble_bin`` (strictly read-only, temp files
        only in ``/tmp``, ``noble_repo_writes = 0``) and cross-checks compiler
        acceptance/lowering parity against Python static SSA validity.
    """
    py_report = verify_noble_ssa(
        code,
        spec,
        expected_params=expected_params,
        public_vectors=public_vectors,
        hidden_vectors=hidden_vectors,
        seed=seed,
        n_public=n_public,
        n_hidden=n_hidden,
    )
    py_static_ok = py_report.err_code in _STATIC_OK_ERROR_CODES
    compat_warnings = check_ssa_surface_compatibility(code) if py_static_ok else ()
    commit = get_noble_git_commit(noble_repo)
    resolved_bin = discover_noble_binary(noble_bin, noble_repo=noble_repo)

    if resolved_bin is None:
        return DualVerifyResult(
            python_ok=py_report.ok,
            python_static_ok=py_static_ok,
            python_err_code=py_report.err_code,
            python_report=py_report,
            noble_cli_status="skipped_no_binary",
            noble_git_commit=commit,
            noble_repo_writes=NOBLE_REPO_WRITES,
            parity_ok=None,
            parity_detail=(
                "live noble CLI binary unavailable; Python BV64 oracle ran "
                f"(python_ok={py_report.ok}, err_code={py_report.err_code})"
            ),
            noble_cli_binary=None,
            noble_cli_mode=cli_mode,
            noble_cli_returncode=None,
            noble_cli_stdout="",
            noble_cli_stderr="",
            surface_compat_warnings=compat_warnings,
        )

    cli_status, rc, stdout, stderr = _run_noble_cli_readonly(
        code,
        resolved_bin,
        noble_repo=noble_repo,
        cli_mode=cli_mode,
        cli_subcommand=cli_subcommand,
        timeout_s=timeout_s,
    )
    cli_passed = cli_status == "passed"
    parity_ok = py_static_ok == cli_passed

    if parity_ok:
        if py_static_ok and py_report.ok:
            parity_detail = "parity_pass: Python BV64 oracle and live noble CLI both accepted"
        elif py_static_ok and not py_report.ok:
            parity_detail = (
                "parity_pass_static: both Python and live noble CLI accepted SSA syntax; "
                f"Python spec oracle caught {py_report.err_code}"
            )
        else:
            parity_detail = (
                f"parity_pass_reject: both Python ({py_report.err_code}) and live noble CLI rejected"
            )
    else:
        parity_detail = (
            f"parity_mismatch: python_static_ok={py_static_ok} ({py_report.err_code}) "
            f"vs noble_cli_status={cli_status} (rc={rc})"
        )

    return DualVerifyResult(
        python_ok=py_report.ok,
        python_static_ok=py_static_ok,
        python_err_code=py_report.err_code,
        python_report=py_report,
        noble_cli_status=cli_status,
        noble_git_commit=commit,
        noble_repo_writes=NOBLE_REPO_WRITES,
        parity_ok=parity_ok,
        parity_detail=parity_detail,
        noble_cli_binary=resolved_bin,
        noble_cli_mode=cli_mode,
        noble_cli_returncode=rc,
        noble_cli_stdout=stdout,
        noble_cli_stderr=stderr,
        surface_compat_warnings=compat_warnings,
    )


def export_noble_archive_build_cmd(
    noble_repo: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    commit: str | None = None,
    bin_name: str = "noble-lower",
    release: bool = True,
) -> str:
    """Return a safe read-only shell command to archive & build `noble` outside its worktree.

    Uses ``git --no-optional-locks -C <noble_repo> archive <commit>`` piped into
    ``tar -x -C <out_dir>`` followed by ``cargo build --target-dir <out_dir>/target``,
    guaranteeing ``noble_repo_writes = 0`` (zero touch to the live worktree or its
    ``target/`` directory).

    Raises ``ValueError`` if ``out_dir`` resolves inside ``noble_repo``.
    """
    repo_str = os.fspath(noble_repo)
    out_str = os.fspath(out_dir)
    if not out_str.strip():
        raise ValueError("out_dir must be a non-empty path outside noble_repo")
    if _is_subpath(out_str, repo_str):
        raise ValueError(
            f"Refusing to generate build command targeting inside noble_repo: {out_str!r}"
        )

    pinned = commit or get_noble_git_commit(repo_str) or "HEAD"
    q_repo = shlex.quote(repo_str)
    q_out = shlex.quote(out_str)
    q_ref = shlex.quote(pinned)
    q_bin = shlex.quote(bin_name)
    q_manifest = shlex.quote(os.path.join(out_str, "Cargo.toml"))
    q_target = shlex.quote(os.path.join(out_str, "target"))
    profile_flag = "--release " if release else ""

    return (
        f"mkdir -p {q_out} && "
        f"git --no-optional-locks -C {q_repo} archive --format=tar {q_ref} | tar -x -C {q_out} && "
        f"cargo build --manifest-path {q_manifest} {profile_flag}--bin {q_bin} --target-dir {q_target}"
    )


def export_noble_archive_build_spec(
    noble_repo: str | os.PathLike[str] = DEFAULT_NOBLE_REPO,
    out_dir: str | os.PathLike[str] = "/tmp/noble-readonly-build",
    *,
    commit: str | None = None,
    bin_name: str = "noble-lower",
    release: bool = True,
) -> dict[str, object]:
    """Structured metadata wrapper around ``export_noble_archive_build_cmd``."""
    pinned = commit or get_noble_git_commit(noble_repo) or "HEAD"
    cmd = export_noble_archive_build_cmd(
        noble_repo,
        out_dir,
        commit=pinned,
        bin_name=bin_name,
        release=release,
    )
    profile = "release" if release else "debug"
    return {
        "noble_repo": os.fspath(noble_repo),
        "noble_git_commit": pinned,
        "out_dir": os.fspath(out_dir),
        "expected_binary": os.path.join(os.fspath(out_dir), "target", profile, bin_name),
        "noble_repo_writes": NOBLE_REPO_WRITES,
        "command": cmd,
    }


def _main(argv: Sequence[str] | None = None) -> int:
    del argv
    info = {
        "noble_repo": DEFAULT_NOBLE_REPO,
        "noble_git_commit": get_noble_git_commit(DEFAULT_NOBLE_REPO),
        "discovered_binary": discover_noble_binary(None, noble_repo=DEFAULT_NOBLE_REPO),
        "noble_repo_writes": NOBLE_REPO_WRITES,
        "archive_build_spec": export_noble_archive_build_spec(),
        "parity_notes": NOBLE_SSA_PARITY_NOTES,
    }
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
