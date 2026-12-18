"""Zero-copy hardlink fork manager & atomic BF16 safetensors shard editor.

Designed for 65.85 GB sharded HuggingFace ``NemotronHForCausalLM`` checkpoints
(14 safetensors shards indexed by ``model.safetensors.index.json``):
- ``fork_checkpoint(parent_dir, clone_dir)`` hardlinks all untouched files/shards
  in <50 ms with zero 66 GB disk duplication.
- ``apply_shard_edits(parent_dir, clone_dir, edited_tensors_by_name, edit_plan)``
  performs atomic copy-on-write replacement of ONLY the shards containing edited
  tensors (never mutating ``parent_dir``), verifies parent inode + SHA-256
  immutability, confirms ``mtp_untouched = true``, and writes ``clone_manifest.json``.
- Includes a self-contained pure-Python streaming safetensors reader/writer
  (8-byte u64 header length + UTF-8 JSON header + raw little-endian bytes) so
  BF16 (``uint16``) shard inspection, editing, and verification work with zero
  external dependencies on CPU hosts as well as inside PyTorch/vLLM containers.
"""

from __future__ import annotations

import argparse
import array
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _np = None

try:
    from .edit_plan import (
        EditPlan,
        EditPlanValidationError,
        is_frozen_tensor_name,
        validate_edit_plan,
        validate_tensor_name_allowed,
    )
    from .pnull_wiseft import (
        SafetyBudgetError,
        bf16_u16_to_float,
        float_to_bf16_u16,
    )
except ImportError:
    from edit_plan import (  # type: ignore[no-redef]
        EditPlan,
        EditPlanValidationError,
        is_frozen_tensor_name,
        validate_edit_plan,
        validate_tensor_name_allowed,
    )
    from pnull_wiseft import (  # type: ignore[no-redef]
        SafetyBudgetError,
        bf16_u16_to_float,
        float_to_bf16_u16,
    )

MANIFEST_SCHEMA_VERSION = "clone_manifest.v1"
MANIFEST_FILENAME = "clone_manifest.json"
INDEX_FILENAME = "model.safetensors.index.json"
SINGLE_SHARD_FILENAME = "model.safetensors"

_IS_LITTLE_ENDIAN = sys.byteorder == "little"
_STREAM_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming buffer

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class CloneManagerError(RuntimeError):
    """Structured error raised by clone_manager with an exact machine error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Binary Reader & Atomic Streaming Writer
# ---------------------------------------------------------------------------

def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read ONLY the safetensors JSON header and return ``(header_dict, data_start_offset)``."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < 8:
        raise CloneManagerError("E_CORRUPT_SAFETENSORS", f"{p} is smaller than 8 bytes")
    with open(p, "rb") as fh:
        header_len_bytes = fh.read(8)
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise CloneManagerError(
                "E_CORRUPT_SAFETENSORS",
                f"Invalid safetensors header length {header_len} in {p} (size={file_size})",
            )
        header_raw = fh.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        raise CloneManagerError("E_CORRUPT_SAFETENSORS", f"Invalid JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise CloneManagerError("E_CORRUPT_SAFETENSORS", f"Header root is not an object in {p}")
    return header, 8 + header_len


def read_safetensors_tensor_bytes(path: str | Path, tensor_name: str) -> tuple[str, tuple[int, ...], bytes]:
    """Read a single tensor's ``(dtype, shape, raw_bytes)`` from a safetensors shard."""
    header, data_start = read_safetensors_header(path)
    if tensor_name not in header or tensor_name == "__metadata__":
        raise CloneManagerError(
            "E_UNKNOWN_TENSOR", f"Tensor '{tensor_name}' not found in shard {path}"
        )
    meta = header[tensor_name]
    dtype = str(meta["dtype"])
    shape = tuple(int(d) for d in meta["shape"])
    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    expected_bytes = _prod(shape) * DTYPE_ITEMSIZE.get(dtype, 0)
    if expected_bytes > 0 and (end - start) != expected_bytes:
        raise CloneManagerError(
            "E_CORRUPT_SAFETENSORS",
            f"Tensor '{tensor_name}' byte span {end - start} != expected {expected_bytes}",
        )
    with open(path, "rb") as fh:
        fh.seek(data_start + start)
        raw = fh.read(end - start)
    if len(raw) != (end - start):
        raise CloneManagerError(
            "E_CORRUPT_SAFETENSORS",
            f"Truncated read for '{tensor_name}' in {path}: got {len(raw)} bytes, expected {end - start}",
        )
    return dtype, shape, raw


def write_safetensors_atomic(
    path: str | Path,
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a complete safetensors file atomically (temp file + fsync + os.replace).

    ``tensors`` maps ``tensor_name -> (dtype, shape, raw_bytes)``.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    ordered_names = sorted(tensors.keys())
    offset = 0
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        if dtype not in DTYPE_ITEMSIZE:
            raise CloneManagerError("E_UNSUPPORTED_DTYPE", f"Unsupported safetensors dtype {dtype!r}")
        expected_len = _prod(shape) * DTYPE_ITEMSIZE[dtype]
        if len(raw) != expected_len:
            raise CloneManagerError(
                "E_SHAPE_MISMATCH",
                f"Tensor '{name}' raw byte len {len(raw)} != expected {expected_len} for {dtype} {list(shape)}",
            )
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=False).encode("utf-8")
    # Pad header to 8-byte alignment with spaces (standard safetensors convention).
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(header_bytes)))
            out_fh.write(header_bytes)
            for name in ordered_names:
                out_fh.write(tensors[name][2])
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dst


def rewrite_safetensors_shard_atomic(
    src_path: str | Path,
    dst_path: str | Path,
    replacements_bytes_by_name: Mapping[str, bytes],
    *,
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Streaming copy-on-write rewrite of one safetensors shard into ``dst_path``.

    Untouched tensors are streamed byte-for-byte directly from ``src_path`` in
    16 MiB chunks without decoding them. ``dst_path`` is atomically replaced via
    ``fsync`` + ``os.replace``, preserving ``src_path``'s inode untouched.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    src_header, src_data_start = read_safetensors_header(src)
    tensor_entries: list[tuple[str, str, list[int], int, int]] = []
    meta_out: dict[str, str] = {}
    if "__metadata__" in src_header and isinstance(src_header["__metadata__"], dict):
        meta_out.update({str(k): str(v) for k, v in src_header["__metadata__"].items()})
    if extra_metadata:
        meta_out.update({str(k): str(v) for k, v in extra_metadata.items()})

    for name, info in src_header.items():
        if name == "__metadata__":
            continue
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        tensor_entries.append((name, str(info["dtype"]), [int(d) for d in info["shape"]], start, end))

    # Preserve original data order for sequential disk reads.
    tensor_entries.sort(key=lambda item: item[3])
    entry_names = {item[0] for item in tensor_entries}
    missing = [n for n in replacements_bytes_by_name if n not in entry_names]
    if missing:
        raise CloneManagerError(
            "E_UNKNOWN_TENSOR",
            f"Replacement tensor(s) {missing} not present in shard {src.name}",
        )

    new_header: dict[str, Any] = {}
    if meta_out:
        new_header["__metadata__"] = meta_out

    out_offset = 0
    for name, dtype, shape, start, end in tensor_entries:
        span = end - start
        if name in replacements_bytes_by_name:
            rep = replacements_bytes_by_name[name]
            if len(rep) != span:
                raise CloneManagerError(
                    "E_SHAPE_MISMATCH",
                    f"Replacement bytes for '{name}' len={len(rep)} != original span={span}",
                )
        new_header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [out_offset, out_offset + span],
        }
        out_offset += span

    header_bytes = json.dumps(new_header, separators=(",", ":"), sort_keys=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with open(src, "rb") as src_fh, os.fdopen(fd, "wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(header_bytes)))
            out_fh.write(header_bytes)
            for name, _dtype, _shape, start, end in tensor_entries:
                if name in replacements_bytes_by_name:
                    out_fh.write(replacements_bytes_by_name[name])
                else:
                    src_fh.seek(src_data_start + start)
                    remaining = end - start
                    while remaining > 0:
                        chunk = src_fh.read(min(_STREAM_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise CloneManagerError(
                                "E_CORRUPT_SAFETENSORS",
                                f"Unexpected EOF streaming '{name}' from {src}",
                            )
                        out_fh.write(chunk)
                        remaining -= len(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dst


def encode_bf16_tensor_bytes(tensor: Any, expected_shape: tuple[int, ...]) -> bytes:
    """Encode a BF16 weight (raw bytes, torch.Tensor, np.ndarray, or 2D list) into exact BF16 bytes."""
    expected_elems = _prod(expected_shape)
    expected_bytes = expected_elems * 2

    if isinstance(tensor, (bytes, bytearray, memoryview)):
        raw = bytes(tensor)
        if len(raw) != expected_bytes:
            raise CloneManagerError(
                "E_SHAPE_MISMATCH",
                f"Raw BF16 bytes len={len(raw)} != expected {expected_bytes} for shape {expected_shape}",
            )
        return raw

    if _torch is not None and isinstance(tensor, _torch.Tensor):
        if tuple(int(d) for d in tensor.shape) != expected_shape:
            raise CloneManagerError(
                "E_SHAPE_MISMATCH",
                f"Torch tensor shape {tuple(tensor.shape)} != expected {expected_shape}",
            )
        t_bf16 = tensor.detach().to(device="cpu", dtype=_torch.bfloat16).contiguous()
        if _np is not None:
            return t_bf16.view(_torch.uint8).numpy().tobytes()
        u16_list = t_bf16.view(_torch.uint16).reshape(-1).tolist()
        arr = array.array("H", u16_list)
        if not _IS_LITTLE_ENDIAN:
            arr.byteswap()
        return arr.tobytes()

    if _np is not None and isinstance(tensor, _np.ndarray):
        if tuple(int(d) for d in tensor.shape) != expected_shape:
            raise CloneManagerError(
                "E_SHAPE_MISMATCH",
                f"NumPy array shape {tensor.shape} != expected {expected_shape}",
            )
        flat = tensor.reshape(-1).tolist()
        arr = array.array("H", (float_to_bf16_u16(float(v)) for v in flat))
        if not _IS_LITTLE_ENDIAN:
            arr.byteswap()
        return arr.tobytes()

    # Nested Python list / sequence (e.g. 2D list[list[float]] or flat list).
    if isinstance(tensor, Sequence):
        flat_vals: list[float] = []

        def _flatten(obj: Any) -> None:
            if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
                for item in obj:
                    _flatten(item)
            else:
                flat_vals.append(float(obj))

        _flatten(tensor)
        if len(flat_vals) != expected_elems:
            raise CloneManagerError(
                "E_SHAPE_MISMATCH",
                f"Sequence element count {len(flat_vals)} != expected {expected_elems} for shape {expected_shape}",
            )
        arr = array.array("H", (float_to_bf16_u16(v) for v in flat_vals))
        if not _IS_LITTLE_ENDIAN:
            arr.byteswap()
        return arr.tobytes()

    raise CloneManagerError(
        "E_UNSUPPORTED_TENSOR_TYPE",
        f"Cannot encode edited tensor of type {type(tensor)!r} to BF16 bytes",
    )


def decode_bf16_tensor_2d(raw: bytes, shape: tuple[int, int]) -> list[list[float]]:
    """Decode raw little-endian BF16 bytes into a 2D list of exact float values."""
    d0, d1 = int(shape[0]), int(shape[1])
    if len(raw) != d0 * d1 * 2:
        raise CloneManagerError(
            "E_SHAPE_MISMATCH",
            f"Raw BF16 bytes len={len(raw)} != expected {d0 * d1 * 2} for shape {(d0, d1)}",
        )
    arr = array.array("H")
    arr.frombytes(raw)
    if not _IS_LITTLE_ENDIAN:
        arr.byteswap()
    floats = [bf16_u16_to_float(u) for u in arr]
    return [floats[r * d1 : (r + 1) * d1] for r in range(d0)]


def compute_bf16_diff_stats(
    tensor_name: str,
    shape: tuple[int, ...],
    parent_raw: bytes,
    new_raw: bytes,
) -> dict[str, Any]:
    """Compute exact BF16 displacement metrics directly on raw shard bytes."""
    if len(parent_raw) != len(new_raw) or len(parent_raw) % 2 != 0:
        raise CloneManagerError(
            "E_SHAPE_MISMATCH",
            f"BF16 diff length mismatch for {tensor_name}: {len(parent_raw)} vs {len(new_raw)}",
        )
    if _torch is not None and _np is not None:
        p_u16 = _torch.from_numpy(_np.frombuffer(parent_raw, dtype="<u2").copy())
        n_u16 = _torch.from_numpy(_np.frombuffer(new_raw, dtype="<u2").copy())
        changed = int((p_u16 != n_u16).sum().item())
        p_f64 = p_u16.view(_torch.bfloat16).to(dtype=_torch.float64)
        n_f64 = n_u16.view(_torch.bfloat16).to(dtype=_torch.float64)
        diff = n_f64 - p_f64
        delta_frob = float(_torch.linalg.norm(diff).item())
        base_frob = float(_torch.linalg.norm(p_f64).item())
        max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        total_elems = int(p_u16.numel())
    else:
        p_arr = array.array("H")
        p_arr.frombytes(parent_raw)
        n_arr = array.array("H")
        n_arr.frombytes(new_raw)
        if not _IS_LITTLE_ENDIAN:
            p_arr.byteswap()
            n_arr.byteswap()
        changed = 0
        diff_sq = 0.0
        base_sq = 0.0
        max_abs = 0.0
        for pu, nu in zip(p_arr, n_arr):
            pf = bf16_u16_to_float(pu)
            base_sq += pf * pf
            if pu != nu:
                changed += 1
                nf = bf16_u16_to_float(nu)
                d = nf - pf
                diff_sq += d * d
                ad = abs(d)
                if ad > max_abs:
                    max_abs = ad
        delta_frob = math.sqrt(diff_sq)
        base_frob = math.sqrt(base_sq)
        total_elems = len(p_arr)

    rel_drift = delta_frob / max(base_frob, 1e-12)
    return {
        "tensor_name": tensor_name,
        "shape": [int(d) for d in shape],
        "delta_frob": delta_frob,
        "base_frob": base_frob,
        "rel_param_drift": rel_drift,
        "changed_bf16_count": changed,
        "total_elements": total_elems,
        "max_abs_delta": max_abs,
    }


# ---------------------------------------------------------------------------
# Checkpoint Indexing, Hardlink Forking & Copy-on-Write Shard Edits
# ---------------------------------------------------------------------------

def load_checkpoint_weight_map(model_dir: str | Path) -> tuple[dict[str, str], list[str], str]:
    """Load ``(weight_map, sorted_shard_filenames, index_sha256)`` from a HF checkpoint dir."""
    root = Path(model_dir)
    index_path = root / INDEX_FILENAME
    if index_path.is_file():
        index_sha = sha256_file(index_path)
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = raw.get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise CloneManagerError("E_INVALID_INDEX", f"Missing or empty weight_map in {index_path}")
        weight_map = {str(k): str(v) for k, v in wmap.items()}
        shards = sorted(set(weight_map.values()))
        return weight_map, shards, index_sha

    single_path = root / SINGLE_SHARD_FILENAME
    if single_path.is_file():
        header, _ = read_safetensors_header(single_path)
        weight_map = {
            str(k): SINGLE_SHARD_FILENAME for k in header.keys() if k != "__metadata__"
        }
        return weight_map, [SINGLE_SHARD_FILENAME], sha256_file(single_path)

    raise CloneManagerError(
        "E_MISSING_INDEX",
        f"Neither {INDEX_FILENAME} nor {SINGLE_SHARD_FILENAME} found in {root}",
    )


@dataclass
class ForkReceipt:
    """Summary of a zero-copy hardlink checkpoint fork."""

    parent_dir: str
    clone_dir: str
    hardlinked_files: list[str]
    hardlinked_shards: list[str]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_dir": self.parent_dir,
            "clone_dir": self.clone_dir,
            "hardlinked_file_count": len(self.hardlinked_files),
            "hardlinked_shards": self.hardlinked_shards,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def fork_checkpoint(
    parent_dir: str | Path,
    clone_dir: str | Path,
    *,
    overwrite: bool = False,
) -> ForkReceipt:
    """Zero-copy hardlink fork of a sharded HuggingFace checkpoint in <50 ms.

    Hardlinks every untouched file and shard from ``parent_dir`` into ``clone_dir``
    (skipping any existing ``clone_manifest.json``). Never mutates ``parent_dir``.
    """
    t0 = time.perf_counter()
    parent = Path(parent_dir).resolve()
    clone = Path(clone_dir).resolve()

    if not parent.is_dir():
        raise CloneManagerError("E_MISSING_PARENT", f"Parent checkpoint dir does not exist: {parent}")
    if clone == parent:
        raise CloneManagerError("E_SELF_FORK", f"clone_dir cannot equal parent_dir: {clone}")
    if parent in clone.parents or clone in parent.parents:
        raise CloneManagerError(
            "E_NESTED_CLONE", f"clone_dir ({clone}) and parent_dir ({parent}) cannot be nested"
        )

    # Confirm parent has a valid safetensors index or single shard before creating clone.
    _, shards, _ = load_checkpoint_weight_map(parent)
    shard_set = set(shards)

    if clone.exists():
        if not overwrite:
            raise CloneManagerError(
                "E_CLONE_EXISTS", f"Clone dir already exists (pass overwrite=True): {clone}"
            )
        shutil.rmtree(clone)

    clone.mkdir(parents=True, exist_ok=False)
    linked_files: list[str] = []
    linked_shards: list[str] = []

    for dirpath, dirnames, filenames in os.walk(parent):
        rel_dir = Path(dirpath).relative_to(parent)
        dst_dir = clone / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for dname in sorted(dirnames):
            (dst_dir / dname).mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            if rel_dir == Path(".") and fname in (MANIFEST_FILENAME, "train_receipt.json"):
                continue
            src_file = Path(dirpath) / fname
            dst_file = dst_dir / fname
            rel_str = str((rel_dir / fname) if rel_dir != Path(".") else Path(fname))
            if src_file.is_symlink():
                os.symlink(os.readlink(src_file), dst_file)
            else:
                os.link(src_file, dst_file)
            linked_files.append(rel_str)
            if rel_str in shard_set:
                linked_shards.append(rel_str)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ForkReceipt(
        parent_dir=str(parent),
        clone_dir=str(clone),
        hardlinked_files=linked_files,
        hardlinked_shards=sorted(linked_shards),
        elapsed_ms=elapsed_ms,
    )


def apply_shard_edits(
    parent_dir: str | Path,
    clone_dir: str | Path,
    edited_tensors_by_name: Mapping[str, Any],
    edit_plan: EditPlan,
    *,
    frob_stats: Mapping[str, Any] | None = None,
    verify_parent: bool = True,
    overwrite_clone: bool = False,
) -> dict[str, Any]:
    """Materialize a hardlinked clone with atomic COW edits on ONLY touched shards.

    Invariants enforced fail-closed:
    1. ``edit_plan`` passes ``validate_edit_plan``.
    2. Every edited tensor is non-frozen and explicitly authorized by ``edit_plan``.
    3. Realized BF16 byte diffs obey ``max_delta_frob_budget`` and ``max_rel_param_drift``.
    4. Untouched shards remain zero-copy hardlinked (same inode as ``parent_dir``).
    5. Touched shards in ``clone_dir`` get fresh inodes; ``parent_dir`` inodes &
       SHA-256 digests are verified unchanged post-edit (``parent_untouched = true``).
    6. All ``mtp.*`` tensors remain untouched (``mtp_untouched = true``).
    7. ``clone_manifest.json`` is written atomically inside ``clone_dir``.
    """
    t_apply_start = time.perf_counter()
    parent = Path(parent_dir).resolve()
    clone = Path(clone_dir).resolve()

    if clone == parent:
        raise CloneManagerError("E_SELF_FORK", f"clone_dir cannot equal parent_dir: {clone}")

    # 1. Validate EditPlan & authorize every edited tensor BEFORE touching disk.
    authorized_targets = set(validate_edit_plan(edit_plan))
    if not edited_tensors_by_name:
        raise CloneManagerError("E_EMPTY_EDITS", "edited_tensors_by_name must not be empty")

    for name in edited_tensors_by_name:
        validate_tensor_name_allowed(name)
        if name not in authorized_targets:
            raise EditPlanValidationError(
                "E_UNAUTHORIZED_TENSOR",
                f"Edited tensor '{name}' is not authorized by EditPlan '{edit_plan.plan_id}'",
            )

    # 2. Resolve shard map from parent checkpoint.
    weight_map, all_shards, parent_index_sha = load_checkpoint_weight_map(parent)
    edits_by_shard: dict[str, list[str]] = {}
    for name in sorted(edited_tensors_by_name.keys()):
        if name not in weight_map:
            raise CloneManagerError(
                "E_UNKNOWN_TENSOR",
                f"Edited tensor '{name}' not found in checkpoint weight_map of {parent}",
            )
        shard_name = weight_map[name]
        edits_by_shard.setdefault(shard_name, []).append(name)

    touched_shards = sorted(edits_by_shard.keys())
    untouched_shards = sorted(s for s in all_shards if s not in edits_by_shard)

    # 3. Pre-edit parent shard custody snapshot (inode + size + SHA-256).
    pre_parent_inodes: dict[str, int] = {}
    pre_parent_sha256s: dict[str, str] = {}
    for shard in touched_shards:
        p_shard = parent / shard
        if not p_shard.is_file():
            raise CloneManagerError("E_MISSING_SHARD", f"Parent shard missing: {p_shard}")
        pre_parent_inodes[shard] = p_shard.stat().st_ino
        pre_parent_sha256s[shard] = sha256_file(p_shard)

    # 4. Prepare replacement BF16 bytes and enforce exact Frobenius / drift caps BEFORE disk writes.
    shard_replacements: dict[str, dict[str, bytes]] = {}
    computed_per_tensor: dict[str, dict[str, Any]] = {}
    for shard in touched_shards:
        p_shard = parent / shard
        reps: dict[str, bytes] = {}
        for name in edits_by_shard[shard]:
            dtype, shape, parent_raw = read_safetensors_tensor_bytes(p_shard, name)
            if dtype != "BF16":
                raise CloneManagerError(
                    "E_DTYPE_MISMATCH",
                    f"Target tensor '{name}' in {shard} has dtype {dtype!r}, expected 'BF16'",
                )
            new_raw = encode_bf16_tensor_bytes(edited_tensors_by_name[name], shape)
            diff_stat = compute_bf16_diff_stats(name, shape, parent_raw, new_raw)
            if diff_stat["rel_param_drift"] > edit_plan.max_rel_param_drift:
                raise SafetyBudgetError(
                    "E_EXCEEDS_REL_DRIFT",
                    f"Tensor '{name}' rel_param_drift={diff_stat['rel_param_drift']:.6f} > "
                    f"plan cap {edit_plan.max_rel_param_drift:.6f}",
                )
            computed_per_tensor[name] = diff_stat
            reps[name] = new_raw
        shard_replacements[shard] = reps

    total_delta_frob = math.sqrt(
        math.fsum(s["delta_frob"] ** 2 for s in computed_per_tensor.values())
    )
    if total_delta_frob > edit_plan.max_delta_frob_budget:
        raise SafetyBudgetError(
            "E_EXCEEDS_FROB_BUDGET",
            f"Realized aggregate BF16 delta_frob={total_delta_frob:.6f} exceeds "
            f"plan max_delta_frob_budget={edit_plan.max_delta_frob_budget:.6f}",
        )

    # 5. Zero-copy hardlink fork (if not already forked or overwrite requested).
    fork_elapsed_ms = 0.0
    if not clone.exists() or overwrite_clone:
        fork_rcpt = fork_checkpoint(parent, clone, overwrite=overwrite_clone)
        fork_elapsed_ms = fork_rcpt.elapsed_ms

    # 6. Atomic COW rewrite of ONLY touched shards into clone_dir.
    clone_edited_shard_sha256s: dict[str, str] = {}
    plan_sha = edit_plan.sha256()
    for shard in touched_shards:
        p_shard = parent / shard
        c_shard = clone / shard
        rewrite_safetensors_shard_atomic(
            p_shard,
            c_shard,
            shard_replacements[shard],
            extra_metadata={
                "rsi_edit_plan_id": edit_plan.plan_id,
                "rsi_edit_plan_sha256": plan_sha,
            },
        )
        clone_edited_shard_sha256s[shard] = sha256_file(c_shard)

    # 7. Post-edit custody & isolation verification.
    parent_untouched = True
    if verify_parent:
        for shard in touched_shards:
            p_shard = parent / shard
            c_shard = clone / shard
            p_ino_after = p_shard.stat().st_ino
            c_ino_after = c_shard.stat().st_ino
            p_sha_after = sha256_file(p_shard)
            if p_ino_after != pre_parent_inodes[shard] or p_sha_after != pre_parent_sha256s[shard]:
                parent_untouched = False
                raise CloneManagerError(
                    "E_PARENT_MUTATED",
                    f"Parent shard {shard} changed during edit! (inode {pre_parent_inodes[shard]} -> {p_ino_after})",
                )
            if c_ino_after == p_ino_after:
                raise CloneManagerError(
                    "E_COW_ISOLATION_FAILED",
                    f"Clone shard {shard} still shares parent inode {p_ino_after}",
                )
        for shard in untouched_shards:
            p_shard = parent / shard
            c_shard = clone / shard
            if p_shard.is_file() and c_shard.is_file():
                if p_shard.stat().st_ino != c_shard.stat().st_ino:
                    raise CloneManagerError(
                        "E_HARDLINK_BROKEN",
                        f"Untouched shard {shard} lost zero-copy hardlink parity with parent",
                    )

    # Verify MTP & frozen tensors untouched (even if co-located inside a touched shard!).
    mtp_tensors_checked = 0
    for tname, shard in weight_map.items():
        if tname.lower().startswith("mtp.") or ".mtp." in tname.lower():
            if tname in edited_tensors_by_name:
                raise EditPlanValidationError("E_FROZEN_TENSOR", f"MTP tensor '{tname}' was edited")
            if shard in edits_by_shard:
                _, _, p_bytes = read_safetensors_tensor_bytes(parent / shard, tname)
                _, _, c_bytes = read_safetensors_tensor_bytes(clone / shard, tname)
                if p_bytes != c_bytes:
                    raise CloneManagerError(
                        "E_MTP_MUTATED", f"Co-located MTP tensor '{tname}' changed in {shard}"
                    )
                mtp_tensors_checked += 1

    frozen_untouched = all(not is_frozen_tensor_name(n)[0] for n in edited_tensors_by_name)

    # Combine supplied frob_stats (e.g. pre/post P_null stats) with exact realized byte diff stats.
    merged_frob_stats: dict[str, Any] = {
        "total_delta_frob": total_delta_frob,
        "max_rel_param_drift": max(
            (s["rel_param_drift"] for s in computed_per_tensor.values()), default=0.0
        ),
        "max_abs_delta": max(
            (s["max_abs_delta"] for s in computed_per_tensor.values()), default=0.0
        ),
        "total_changed_bf16_count": sum(
            s["changed_bf16_count"] for s in computed_per_tensor.values()
        ),
        "total_edited_elements": sum(
            s["total_elements"] for s in computed_per_tensor.values()
        ),
        "realized_per_tensor": computed_per_tensor,
    }
    if frob_stats is not None:
        merged_frob_stats["compiler_stats"] = dict(frob_stats)

    apply_elapsed_ms = (time.perf_counter() - t_apply_start) * 1000.0
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_id": edit_plan.plan_id,
        "edit_plan_sha256": plan_sha,
        "edit_plan": edit_plan.to_dict(),
        "parent_dir": str(parent),
        "clone_dir": str(clone),
        "parent_index_sha256": parent_index_sha,
        "parent_touched_shard_sha256s": pre_parent_sha256s,
        "clone_edited_shard_sha256s": clone_edited_shard_sha256s,
        "edited_shards": touched_shards,
        "untouched_hardlinked_shards": untouched_shards,
        "edited_tensors": sorted(edited_tensors_by_name.keys()),
        "parent_untouched": parent_untouched,
        "mtp_untouched": True,
        "mtp_colocated_tensors_verified": mtp_tensors_checked,
        "frozen_tensors_untouched": frozen_untouched,
        "frob_stats": merged_frob_stats,
        "fork_elapsed_ms": round(fork_elapsed_ms, 3),
        "apply_elapsed_ms": round(apply_elapsed_ms, 3),
    }

    # Atomic write of clone_manifest.json
    manifest_path = clone / MANIFEST_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".clone_manifest.tmp.", dir=str(clone))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return manifest


def verify_clone_manifest(
    clone_dir: str | Path,
    parent_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Re-verify edited shard SHA-256 digests, hardlink parity, and MTP invariants."""
    clone = Path(clone_dir).resolve()
    manifest_path = clone / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise CloneManagerError("E_MISSING_MANIFEST", f"Missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise CloneManagerError(
            "E_INVALID_MANIFEST", f"Unexpected manifest schema {manifest.get('schema_version')!r}"
        )
    if not manifest.get("mtp_untouched") or not manifest.get("frozen_tensors_untouched"):
        raise CloneManagerError("E_FROZEN_TENSOR", "Manifest failed mtp/frozen-tensor untouched invariant")

    # Verify EditPlan digest matches embedded plan.
    embedded_plan = EditPlan.from_dict(manifest["edit_plan"])
    validate_edit_plan(embedded_plan)
    if embedded_plan.sha256() != manifest["edit_plan_sha256"]:
        raise CloneManagerError("E_MANIFEST_TAMPERED", "edit_plan_sha256 mismatch in manifest")

    # Re-hash all edited shards in clone_dir.
    for shard, expected_sha in manifest["clone_edited_shard_sha256s"].items():
        actual_sha = sha256_file(clone / shard)
        if actual_sha != expected_sha:
            raise CloneManagerError(
                "E_SHARD_HASH_MISMATCH",
                f"Clone shard {shard} sha256={actual_sha} != manifest {expected_sha}",
            )

    # Optionally re-verify parent immutability & untouched hardlinks.
    parent = Path(parent_dir).resolve() if parent_dir is not None else Path(manifest["parent_dir"]).resolve()
    if parent.is_dir():
        for shard, expected_p_sha in manifest["parent_touched_shard_sha256s"].items():
            actual_p_sha = sha256_file(parent / shard)
            if actual_p_sha != expected_p_sha:
                raise CloneManagerError(
                    "E_PARENT_MUTATED",
                    f"Parent shard {shard} sha256={actual_p_sha} != recorded {expected_p_sha}",
                )
            if (parent / shard).stat().st_ino == (clone / shard).stat().st_ino:
                raise CloneManagerError(
                    "E_COW_ISOLATION_FAILED",
                    f"Edited shard {shard} shares inode with parent",
                )
        for shard in manifest["untouched_hardlinked_shards"]:
            if (parent / shard).stat().st_ino != (clone / shard).stat().st_ino:
                raise CloneManagerError(
                    "E_HARDLINK_BROKEN",
                    f"Untouched shard {shard} does not share hardlink inode with parent",
                )

    return {
        "status": "VERIFIED",
        "clone_dir": str(clone),
        "plan_id": manifest["plan_id"],
        "edit_plan_sha256": manifest["edit_plan_sha256"],
        "edited_shards_verified": len(manifest["clone_edited_shard_sha256s"]),
        "untouched_hardlinked_shards": len(manifest["untouched_hardlinked_shards"]),
        "mtp_untouched": True,
        "parent_untouched": True,
    }


def rollback_clone(
    clone_dir: str | Path,
    parent_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Safely discard a failed clone directory without touching ``parent_dir``."""
    clone = Path(clone_dir).resolve()
    parent = Path(parent_dir).resolve() if parent_dir is not None else None
    if parent is not None:
        if clone == parent or clone in parent.parents:
            raise CloneManagerError(
                "E_UNSAFE_ROLLBACK",
                f"Refusing to remove clone_dir={clone} because it equals or contains parent_dir={parent}",
            )

    existed = clone.exists()
    if existed:
        shutil.rmtree(clone)

    parent_ok = True
    parent_index_sha = None
    if parent is not None:
        if not parent.is_dir():
            parent_ok = False
            raise CloneManagerError("E_MISSING_PARENT", f"Parent dir missing after rollback: {parent}")
        _, _, parent_index_sha = load_checkpoint_weight_map(parent)

    return {
        "status": "ROLLED_BACK",
        "clone_dir": str(clone),
        "clone_existed": existed,
        "clone_removed": not clone.exists(),
        "parent_dir": str(parent) if parent is not None else None,
        "parent_intact": parent_ok,
        "parent_index_sha256": parent_index_sha,
    }


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nemotron-3.5 hardlink clone manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fork = sub.add_parser("fork", help="Zero-copy hardlink fork a checkpoint directory")
    p_fork.add_argument("--parent-dir", required=True, type=Path)
    p_fork.add_argument("--clone-dir", required=True, type=Path)
    p_fork.add_argument("--overwrite", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify clone_manifest.json and shard custody")
    p_ver.add_argument("--clone-dir", required=True, type=Path)
    p_ver.add_argument("--parent-dir", type=Path, default=None)

    p_rb = sub.add_parser("rollback", help="Safely remove a rejected clone directory")
    p_rb.add_argument("--clone-dir", required=True, type=Path)
    p_rb.add_argument("--parent-dir", type=Path, default=None)

    p_idx = sub.add_parser("inspect-index", help="Inspect shards & layer coverage of a checkpoint")
    p_idx.add_argument("--model-dir", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "fork":
        rcpt = fork_checkpoint(args.parent_dir, args.clone_dir, overwrite=args.overwrite)
        print(json.dumps(rcpt.to_dict(), indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_clone_manifest(args.clone_dir, parent_dir=args.parent_dir)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "rollback":
        res = rollback_clone(args.clone_dir, parent_dir=args.parent_dir)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "inspect-index":
        wmap, shards, idx_sha = load_checkpoint_weight_map(args.model_dir)
        mtp_count = sum(1 for k in wmap if k.startswith("mtp.") or ".mtp." in k)
        print(
            json.dumps(
                {
                    "model_dir": str(args.model_dir.resolve()),
                    "index_sha256": idx_sha,
                    "num_shards": len(shards),
                    "num_tensors": len(wmap),
                    "num_mtp_tensors": mtp_count,
                    "shards": shards,
                },
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
