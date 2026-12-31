"""Thin atomic Python adapter for Noble Mantle CA Store (`rsi-noble-ca` / `noble-iroh-store --backend snix`).

Provides fail-closed BLAKE3 content-addressed persistence, arbitrary `.nssa` -> ELF64 `.so`
compilation & CA publication, Bao 4 KiB stream verification, Mantle bridge manifest
export/verification, and triple-kernel certified `rsi_paired_gate` native execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Sequence


class NobleCaBridgeError(RuntimeError):
    """Fail-closed error raised by the Noble Mantle CA Store bridge."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def discover_rsi_noble_ca_bin() -> str | None:
    env_bin = os.environ.get("RSI_NOBLE_CA_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    local_bin = Path.home() / ".local" / "bin" / "rsi-noble-ca"
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which("rsi-noble-ca")
    return found


def default_ca_state_dir() -> Path:
    env_dir = os.environ.get("RSI_NOBLE_CA_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".local" / "share" / "rsi-lab" / "noble-ca-store"


def _run_ca_json(
    args: Sequence[str],
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
    timeout_secs: float = 120.0,
) -> dict[str, Any]:
    binary = ca_bin or discover_rsi_noble_ca_bin()
    if not binary:
        raise NobleCaBridgeError(
            "E_CA_BIN_MISSING",
            "rsi-noble-ca binary not found in RSI_NOBLE_CA_BIN, ~/.local/bin, or PATH",
        )
    cmd = [binary, *args]
    if state_dir is not None:
        cmd.extend(["--state-dir", str(state_dir)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise NobleCaBridgeError(
            "E_CA_CLI_FAILED",
            f"rsi-noble-ca {args[0] if args else ''} exited {proc.returncode}: {detail[:400]}",
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise NobleCaBridgeError(
            "E_CA_BAD_JSON",
            f"failed to parse JSON from rsi-noble-ca {args[0] if args else ''}: {exc}",
        ) from exc


def store_info(*, state_dir: Path | str | None = None, ca_bin: str | None = None) -> dict[str, Any]:
    return _run_ca_json(["store-info"], state_dir=state_dir, ca_bin=ca_bin)


def put_file(
    path: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise NobleCaBridgeError("E_CA_INPUT_MISSING", f"input file missing: {p}")
    return _run_ca_json(["put-blob", "--input", str(p)], state_dir=state_dir, ca_bin=ca_bin)


def put_bytes(
    data: bytes,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="rsi_ca_put_", suffix=".bin", delete=False) as fh:
        fh.write(data)
        tmp = Path(fh.name)
    try:
        return put_file(tmp, state_dir=state_dir, ca_bin=ca_bin)
    finally:
        tmp.unlink(missing_ok=True)


def get_file(
    blake3_hex: str,
    out_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    return _run_ca_json(
        ["get-blob", "--blake3", str(blake3_hex), "--out", str(out_path)],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )


def verify_blob(
    blake3_hex: str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    return _run_ca_json(
        ["verify-blob", "--blake3", str(blake3_hex)],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )


def publish_nssa_source(
    nssa_source: str,
    *,
    fn_name: str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(
        prefix="rsi_ca_nssa_", suffix=".nssa", mode="w", encoding="utf-8", delete=False
    ) as fh:
        fh.write(nssa_source)
        tmp = Path(fh.name)
    try:
        args = ["publish-nssa", "--nssa", str(tmp)]
        if fn_name:
            args.extend(["--fn-name", str(fn_name)])
        return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)
    finally:
        tmp.unlink(missing_ok=True)


def transpile_and_publish_rust_kernel(
    rust_source: str,
    *,
    fn_name: str,
    noble_bin: str,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Transpile verified Noble Rust-subset source -> `.nssa` and compile/publish `.rs`, `.nssa`,
    and native x86-64 ELF64 `.so` directly into the Noble Mantle CA Store.
    """
    rs_put = put_bytes(rust_source.encode("utf-8"), state_dir=state_dir, ca_bin=ca_bin)
    result: dict[str, Any] = {
        "fn_name": fn_name,
        "rs_blob_blake3": rs_put["full_blob_blake3"],
        "rs_manifest_root": rs_put["manifest_root"],
        "rs_chunks_reused": int(rs_put.get("chunks_reused", 0)),
        "nssa_published": False,
        "elf_published": False,
    }
    with tempfile.TemporaryDirectory(prefix="rsi_ca_transpile_") as td:
        td_path = Path(td)
        rs_path = td_path / f"{fn_name}.rs"
        nssa_path = td_path / f"{fn_name}.nssa"
        rs_path.write_text(rust_source, encoding="utf-8")
        proc = subprocess.run(
            [noble_bin, "transpile", str(rs_path), str(nssa_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not nssa_path.is_file():
            result["transpile_error"] = (proc.stderr or proc.stdout or "").strip()[:240]
            return result
        nssa_text = nssa_path.read_text(encoding="utf-8")
        nssa_put = put_bytes(nssa_text.encode("utf-8"), state_dir=state_dir, ca_bin=ca_bin)
        result["nssa_published"] = True
        result["nssa_blob_blake3"] = nssa_put["full_blob_blake3"]
        result["nssa_manifest_root"] = nssa_put["manifest_root"]
        try:
            elf_rec = _run_ca_json(
                ["publish-nssa", "--nssa", str(nssa_path), "--fn-name", fn_name],
                state_dir=state_dir,
                ca_bin=ca_bin,
            )
            result["elf_published"] = True
            result["ssa_blake3"] = elf_rec["ssa_blake3"]
            result["elf_blob_blake3"] = elf_rec["elf_blob_blake3"]
            result["elf_manifest_root"] = elf_rec["elf_manifest_root"]
            result["regalloc_text_len"] = int(elf_rec["regalloc_text_len"])
            result["static_stack_bound_bytes"] = int(elf_rec["static_stack_bound_bytes"])
        except NobleCaBridgeError as exc:
            # Some transpiled frontier kernels use patterns outside StoreWorld regalloc lowering;
            # .rs and .nssa remain verified & persisted in the Noble Mantle CA Store.
            result["lower_note"] = exc.message[:240]
    return result


def transpile_rust_to_nssa_text(
    source_rs: str,
    *,
    noble_bin: str | None = None,
    timeout_secs: float = 12.0,
) -> tuple[str | None, dict[str, Any]]:
    """Transpile Noble Rust-subset source into `.nssa` IR text + deterministic IR stats.

    Fails gracefully returning `(None, {"ok": False, "error": ...})` if the transpiler
    binary is missing, times out, or rejects the source (never raises).
    """
    if not source_rs or not str(source_rs).strip():
        return None, {"ok": False, "error": "empty source_rs"}

    nb: str | None = None
    if noble_bin:
        cand_nb = str(noble_bin).strip()
        if Path(cand_nb).is_file():
            nb = cand_nb
        else:
            found_explicit = shutil.which(cand_nb)
            if found_explicit:
                nb = found_explicit
            else:
                return None, {"ok": False, "error": f"noble_bin not found: {cand_nb}"}
    else:
        found = shutil.which("noble-rust-to-nssa")
        if found:
            nb = found
        else:
            local_nb = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"
            if local_nb.is_file():
                nb = str(local_nb)
    if not nb:
        return None, {"ok": False, "error": "noble-rust-to-nssa binary not found"}

    try:
        with tempfile.TemporaryDirectory(prefix="rsi_nssa_ir_") as td:
            td_path = Path(td)
            in_rs = td_path / "kernel.rs"
            out_nssa = td_path / "kernel.nssa"
            in_rs.write_text(str(source_rs), encoding="utf-8")
            proc = subprocess.run(
                [nb, "transpile", str(in_rs), str(out_nssa)],
                capture_output=True,
                text=True,
                timeout=float(timeout_secs),
                check=False,
            )
            if proc.returncode != 0 or not out_nssa.is_file():
                err = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()[:240]
                return None, {"ok": False, "error": err, "returncode": int(proc.returncode)}
            nssa_text = out_nssa.read_text(encoding="utf-8")
            stderr_summary = (proc.stderr or proc.stdout or "").strip()[:240]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}

    lines = nssa_text.splitlines()
    copy_count = sum(1 for ln in lines if " = copy " in ln)
    const_count = sum(1 for ln in lines if " = const " in ln)
    branch_count = sum(
        1
        for ln in lines
        if (
            ln.lstrip().startswith("if ")
            or ln.lstrip().startswith("br ")
            or ln.lstrip().startswith("br.")
            or ln.lstrip().startswith("} else if ")
        )
    )
    stats: dict[str, Any] = {
        "ok": True,
        "nssa_lines": len(lines),
        "copy_count": copy_count,
        "const_count": const_count,
        "branch_count": branch_count,
        "stderr_summary": stderr_summary,
    }
    return nssa_text, stats


def paired_gate_ca(
    pairs: Sequence[int],
    *,
    ceiling_pct: int = 100,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    if not pairs or len(pairs) > 64:
        raise NobleCaBridgeError(
            "E_CA_PAIR_RANGE",
            f"rsi_paired_gate requires 1..=64 pairs, got {len(pairs)}",
        )
    csv = ",".join(str(int(v)) for v in pairs)
    return _run_ca_json(
        ["paired-gate", "--pairs", csv, "--ceiling-pct", str(int(ceiling_pct))],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )


def export_and_verify_bridge(
    out_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    p = Path(out_path).resolve()
    exp = _run_ca_json(["export-bridge", "--out", str(p)], state_dir=state_dir, ca_bin=ca_bin)
    ver = _run_ca_json(["verify-bridge", "--in", str(p)], state_dir=state_dir, ca_bin=ca_bin)
    if exp.get("export_blake3") != ver.get("export_blake3"):
        raise NobleCaBridgeError(
            "E_CA_BRIDGE_MISMATCH",
            f"export_blake3 mismatch: {exp.get('export_blake3')} vs {ver.get('export_blake3')}",
        )
    return {
        "status": "mantle_bridge_exported_and_verified",
        "backend": ver.get("backend"),
        "castore_roots": int(ver.get("castore_roots", 0)),
        "exported_slots": int(ver.get("exported_slots", 0)),
        "export_blake3": ver.get("export_blake3"),
        "manifest_path": str(p),
    }


def bao_encode_and_verify(
    in_path: Path | str,
    out_bao_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    inp = Path(in_path).resolve()
    outp = Path(out_bao_path).resolve()
    enc = _run_ca_json(
        ["bao-encode", "--in", str(inp), "--out", str(outp)],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )
    ver = _run_ca_json(
        ["bao-verify", "--in", str(outp), "--expected-root", str(enc["bao_root"])],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )
    return {
        "status": "bao_encoded_and_verified",
        "bao_root": str(enc["bao_root"]),
        "verified_bytes": int(ver["verified_bytes"]),
        "chunk_count": int(ver["chunk_count"]),
        "bao_path": str(outp),
    }


def verify_certified_kernels(
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    return _run_ca_json(["verify-certified"], state_dir=state_dir, ca_bin=ca_bin)


def evolve_kernel(
    *,
    kernel_id: str,
    candidate_rs_path: Path | str,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Run fail-closed contract + 16/16 native CPU parity + strict Pareto evolution on a Noble core kernel."""
    p = Path(candidate_rs_path).resolve()
    if not p.is_file():
        raise NobleCaBridgeError("E_CA_INPUT_MISSING", f"candidate kernel file missing: {p}")
    return _run_ca_json(
        ["evolve-kernel", "--kernel", str(kernel_id), "--candidate-rs", str(p)],
        state_dir=state_dir,
        ca_bin=ca_bin,
    )


def guard_nssa_fastvc(
    nssa_source: str,
    *,
    fastvc: bool = True,
    label: str | None = None,
    ca_bin: str | None = None,
    timeout_secs: float = 30.0,
) -> dict[str, Any]:
    """Run `<50ms` shift-left `noble guard-nssa --stdin [--fastvc]` via `rsi-noble-ca`."""
    binary = ca_bin or discover_rsi_noble_ca_bin()
    if not binary:
        raise NobleCaBridgeError(
            "E_CA_BIN_MISSING",
            "rsi-noble-ca binary not found in RSI_NOBLE_CA_BIN, ~/.local/bin, or PATH",
        )
    cmd = [binary, "guard-nssa", "--stdin"]
    if fastvc:
        cmd.append("--fastvc")
    if label:
        cmd.extend(["--file", str(label)])
    proc = subprocess.run(
        cmd,
        input=nssa_source,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise NobleCaBridgeError(
            "E_CA_CLI_FAILED",
            f"rsi-noble-ca guard-nssa exited {proc.returncode}: {detail[:400]}",
        )
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise NobleCaBridgeError(
            "E_CA_BAD_JSON",
            f"failed to parse JSON from rsi-noble-ca guard-nssa: {exc}",
        ) from exc
    if report.get("schema") != "noble.guard-nssa.v1":
        raise NobleCaBridgeError(
            "E_CA_BAD_SCHEMA",
            f"unexpected guard-nssa schema: {report.get('schema')!r}",
        )
    return report


def world_index_nfd1(
    nssa_paths: Sequence[Path | str],
    *,
    world_dir: Path | str | None = None,
    proof_blob: str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Index `.nssa` files into NFD1 Flat DAG subgraphs and advance the NMD1 World Root."""
    if not nssa_paths:
        raise NobleCaBridgeError("E_CA_INPUT_MISSING", "world_index_nfd1 requires at least one .nssa path")
    args: list[str] = ["world-index-nfd1"]
    for raw_p in nssa_paths:
        p = Path(raw_p).resolve()
        if not p.is_file():
            raise NobleCaBridgeError("E_CA_INPUT_MISSING", f".nssa file missing: {p}")
        args.extend(["--nssa", str(p)])
    if world_dir is not None:
        args.extend(["--world-dir", str(Path(world_dir).resolve())])
    if proof_blob:
        args.extend(["--proof-blob", str(proof_blob)])
    return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)


def world_status(
    *,
    world_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Inspect the live NMD1 Merkle-HAMT World Root snapshot via `rsi-noble-ca world-status`."""
    args: list[str] = ["world-status"]
    if world_dir is not None:
        args.extend(["--world-dir", str(Path(world_dir).resolve())])
    return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)


def world_commit(
    *,
    world_dir: Path | str | None = None,
    nfd1_path: Path | str | None = None,
    proof_blob: str | None = None,
    vein_promotions_blob: str | None = None,
    rollback_to: str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Atomically commit (or MVCC rollback) a monotonic NMD1 World Root snapshot."""
    args: list[str] = ["world-commit"]
    if world_dir is not None:
        args.extend(["--world-dir", str(Path(world_dir).resolve())])
    if nfd1_path is not None:
        p = Path(nfd1_path).resolve()
        if not p.is_file():
            raise NobleCaBridgeError("E_CA_INPUT_MISSING", f"nfd1 file missing: {p}")
        args.extend(["--nfd1", str(p)])
    if proof_blob:
        args.extend(["--proof-blob", str(proof_blob)])
    if vein_promotions_blob:
        args.extend(["--vein-promotions-blob", str(vein_promotions_blob)])
    if rollback_to:
        args.extend(["--rollback-to", str(rollback_to)])
    return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)


def lower_superopt_nssa(
    nssa_source: str,
    *,
    fn_name: str | None = None,
    publish: bool = False,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Compile `.nssa` via `noble-lower compile-store-world-superopt` (11-GPR + AVX2)."""
    with tempfile.NamedTemporaryFile(
        prefix="rsi_ca_superopt_", suffix=".nssa", mode="w", encoding="utf-8", delete=False
    ) as fh:
        fh.write(nssa_source)
        tmp = Path(fh.name)
    try:
        args = ["lower-superopt", "--nssa", str(tmp)]
        if fn_name:
            args.extend(["--fn-name", str(fn_name)])
        if publish:
            args.append("--publish")
        return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)
    finally:
        tmp.unlink(missing_ok=True)


def lower_aarch64(
    *,
    nssa_source: str | None = None,
    kernel_name: str | None = None,
    publish: bool = False,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Lower `.nssa` or built-in kernel to verified LAP AArch64 (`ARMv8-A` / AAPCS64)."""
    if (nssa_source is None) == (kernel_name is None):
        raise NobleCaBridgeError(
            "E_CA_USAGE",
            "lower_aarch64 requires exactly one of nssa_source or kernel_name",
        )
    tmp: Path | None = None
    try:
        args = ["lower-aarch64"]
        if nssa_source is not None:
            with tempfile.NamedTemporaryFile(
                prefix="rsi_ca_a64_", suffix=".nssa", mode="w", encoding="utf-8", delete=False
            ) as fh:
                fh.write(nssa_source)
                tmp = Path(fh.name)
            args.extend(["--nssa", str(tmp)])
        else:
            args.extend(["--kernel", str(kernel_name)])
        if publish:
            args.append("--publish")
        return _run_ca_json(args, state_dir=state_dir, ca_bin=ca_bin)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
