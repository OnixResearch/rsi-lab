"""Sequential-PCA Nullspace Projection (P_null) and WiSE-FT BF16 Low-Displacement Merge.

Grounded directly in rsi-lab weight-space research:
- Waves W2-W4: Right-nullspace projection ``P_null(ΔW) = ΔW - (ΔW B^T) B`` onto the
  orthogonal complement of top-k anchor activation PCA directions ``B`` (so
  ``P_null(ΔW) @ B^T == 0`` preserves off-domain / chat anchor outputs).
- Vault Note 65 (Sprint 23): WiSE-FT low-displacement interpolation
  ``W_new = cast_bf16(W_base + merge_scale * P_null(ΔW))`` with default
  ``merge_scale = 0.5``, which cuts regressions 4x while retaining ~91% of skill gains
  (used here for ``noble-ssa/0`` synthesis consolidation on Nemotron-3.5-Lightning).

Backend support:
- ``torch``: GPU/CPU PyTorch tensors (native ``torch.bfloat16`` + ``float64`` SVD/eigh).
- ``numpy``: Fast CPU NumPy ``float64`` SVD + exact IEEE-754 RNE BF16 conversion.
- ``pure``: Zero-dependency Python stdlib fallback (exact ``float64`` Jacobi
  eigendecomposition + Modified Gram-Schmidt + exact IEEE-754 RNE BF16 rounding),
  ensuring full CPU testability even without PyTorch or NumPy installed.
"""

from __future__ import annotations

import array
import dataclasses
import math
import struct
import sys
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _np = None

_IS_LITTLE_ENDIAN = sys.byteorder == "little"


class SafetyBudgetError(ValueError):
    """Raised when a weight edit violates hard Frobenius, drift, or scale bounds."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def available_backend(requested: str = "auto") -> str:
    """Resolve active numerical backend: ``'torch'``, ``'numpy'``, or ``'pure'``."""
    if requested == "auto":
        if _torch is not None:
            return "torch"
        if _np is not None:
            return "numpy"
        return "pure"
    if requested == "torch":
        if _torch is None:
            raise RuntimeError("Requested backend 'torch' is not installed")
        return "torch"
    if requested == "numpy":
        if _np is None:
            raise RuntimeError("Requested backend 'numpy' is not installed")
        return "numpy"
    if requested == "pure":
        return "pure"
    raise ValueError(f"Unknown backend {requested!r}; expected 'auto', 'torch', 'numpy', or 'pure'")


# ---------------------------------------------------------------------------
# Exact IEEE-754 Round-to-Nearest-Even (RNE) BF16 conversions
# ---------------------------------------------------------------------------

def float_to_bf16_u16(value: float) -> int:
    """Convert a Python float to an exact IEEE-754 RNE bfloat16 uint16 bit pattern."""
    try:
        u32 = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    except OverflowError:
        return 0xFF80 if value < 0 else 0x7F80
    exp = u32 & 0x7F800000
    mant = u32 & 0x007FFFFF
    if exp == 0x7F800000 and mant != 0:
        # Quiet NaN preservation.
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_float(u16: int) -> float:
    """Convert a bfloat16 uint16 bit pattern to its exact float32 value."""
    return struct.unpack("<f", struct.pack("<I", (int(u16) & 0xFFFF) << 16))[0]


def cast_bf16_scalar(value: float) -> float:
    """Round a scalar to exact BF16 precision and return as float."""
    return bf16_u16_to_float(float_to_bf16_u16(value))


def floats_to_bf16_bytes(values: Sequence[float]) -> bytes:
    """Encode a flat sequence of floats into raw little-endian BF16 bytes."""
    arr = array.array("H", (float_to_bf16_u16(v) for v in values))
    if not _IS_LITTLE_ENDIAN:
        arr.byteswap()
    return arr.tobytes()


def bf16_bytes_to_floats(raw: bytes) -> list[float]:
    """Decode raw little-endian BF16 bytes into a flat list of exact floats."""
    if len(raw) % 2 != 0:
        raise ValueError(f"BF16 byte buffer length must be even, got {len(raw)}")
    arr = array.array("H")
    arr.frombytes(raw)
    if not _IS_LITTLE_ENDIAN:
        arr.byteswap()
    return [bf16_u16_to_float(u) for u in arr]


def _matrix_to_lists(mat: Any) -> list[list[float]]:
    if _torch is not None and isinstance(mat, _torch.Tensor):
        t = mat.detach().to(dtype=_torch.float64, device="cpu")
        if t.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {tuple(t.shape)}")
        return t.tolist()
    if _np is not None and isinstance(mat, _np.ndarray):
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {mat.shape}")
        return mat.astype(_np.float64).tolist()
    if isinstance(mat, Sequence):
        rows = [list(float(x) for x in row) for row in mat]
        if rows:
            cols = len(rows[0])
            for r in rows:
                if len(r) != cols:
                    raise ValueError("Ragged 2D matrix input")
        return rows
    raise TypeError(f"Unsupported 2D matrix type: {type(mat)!r}")


def _shape_2d(mat: Any) -> tuple[int, int]:
    if _torch is not None and isinstance(mat, _torch.Tensor):
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D tensor, got {mat.ndim}D")
        return int(mat.shape[0]), int(mat.shape[1])
    if _np is not None and isinstance(mat, _np.ndarray):
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D ndarray, got {mat.ndim}D")
        return int(mat.shape[0]), int(mat.shape[1])
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    return rows, cols


# ---------------------------------------------------------------------------
# Pure-Python exact float64 linear algebra helpers (Jacobi + MGS)
# ---------------------------------------------------------------------------

def _pure_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _pure_matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a or not b:
        return []
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    if len(b) != k:
        raise ValueError(f"Matmul inner dimension mismatch: {k} vs {len(b)}")
    bt = [[b[r][c] for r in range(k)] for c in range(n)]
    out: list[list[float]] = []
    for i in range(m):
        ai = a[i]
        out.append([_pure_dot(ai, bt[j]) for j in range(n)])
    return out


def _pure_transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a:
        return []
    m = len(a)
    n = len(a[0])
    return [[a[r][c] for r in range(m)] for c in range(n)]


def _pure_jacobi_eigh(sym: list[list[float]], max_sweeps: int = 120) -> tuple[list[float], list[list[float]]]:
    """Exact symmetric eigendecomposition via Jacobi rotations in float64.

    Returns ``(eigenvalues_desc, eigenvectors_as_rows)`` where row ``i`` is the
    unit eigenvector corresponding to ``eigenvalues_desc[i]``.
    """
    n = len(sym)
    if n == 0:
        return [], []
    a = [[0.5 * (sym[i][j] + sym[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    diag_scale = max((abs(a[i][i]) for i in range(n)), default=1.0)
    tol = 1e-14 * max(1.0, diag_scale)

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                abs_apq = abs(apq)
                if abs_apq > max_off:
                    max_off = abs_apq
                if abs_apq <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c

                # Update diagonal and zero (p, q)
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0

                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = nrp
                    a[p][r] = nrp
                    a[r][q] = nrq
                    a[q][r] = nrq

                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

        if max_off <= tol:
            break

    order = sorted(range(n), key=lambda idx: a[idx][idx], reverse=True)
    evals = [a[i][i] for i in order]
    evecs_rows = [[v[r][i] for r in range(n)] for i in order]
    return evals, evecs_rows


def _pure_mgs_orthonormalize(rows: list[list[float]], tol: float = 1e-12) -> list[list[float]]:
    """Two-pass Modified Gram-Schmidt orthonormalization of row vectors."""
    basis: list[list[float]] = []
    for raw in rows:
        vec = list(raw)
        for _ in range(2):
            for b in basis:
                proj = _pure_dot(vec, b)
                if proj != 0.0:
                    vec = [x - proj * y for x, y in zip(vec, b)]
        norm = math.sqrt(max(0.0, _pure_dot(vec, vec)))
        if norm > tol:
            inv = 1.0 / norm
            basis.append([x * inv for x in vec])
    return basis


def _orthonormality_err_lists(basis: Sequence[Sequence[float]]) -> float:
    k = len(basis)
    if k == 0:
        return 0.0
    max_err = 0.0
    for i in range(k):
        for j in range(k):
            target = 1.0 if i == j else 0.0
            err = abs(_pure_dot(basis[i], basis[j]) - target)
            if err > max_err:
                max_err = err
    return max_err


# ---------------------------------------------------------------------------
# PCA Basis Construction (P_null)
# ---------------------------------------------------------------------------

@dataclass
class PCABasisResult:
    """Orthonormal anchor subspace basis ``B`` (shape ``(k, d_in)``) for ``P_null``."""

    basis: Any  # torch.Tensor | np.ndarray | list[list[float]], shape (k, d_in)
    singular_values: list[float]
    total_energy: float
    retained_energy: float
    rank: int
    input_dim: int
    max_orthonormality_err: float
    backend: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "input_dim": self.input_dim,
            "total_energy": self.total_energy,
            "retained_energy": self.retained_energy,
            "retained_energy_frac": (
                self.retained_energy / self.total_energy if self.total_energy > 0.0 else 0.0
            ),
            "max_orthonormality_err": self.max_orthonormality_err,
            "top_singular_values": self.singular_values[: min(8, len(self.singular_values))],
            "backend": self.backend,
        }


def _select_rank_by_energy(
    energies_desc: Sequence[float],
    max_rows: int,
    energy_keep: float,
    eps: float = 1e-24,
) -> tuple[int, float, float]:
    pos = [max(0.0, float(e)) for e in energies_desc if float(e) > eps]
    total = math.fsum(pos)
    if total <= eps or max_rows <= 0 or energy_keep <= 0.0:
        return 0, total, 0.0
    limit = min(max_rows, len(pos))
    cum = 0.0
    k = 0
    for idx in range(limit):
        cum += pos[idx]
        k = idx + 1
        if cum / total >= energy_keep - 1e-12:
            break
    return k, total, cum


def build_pca_basis(
    activations: Any,
    max_rows: int = 16,
    energy_keep: float = 0.90,
    *,
    center: bool = False,
    backend: str = "auto",
) -> PCABasisResult:
    """Build orthonormal right-singular anchor subspace ``B`` of shape ``(k, d_in)``.

    Given anchor input activations ``A`` of shape ``(N, d_in)`` entering a linear layer
    ``y = x @ W^T``, computes the top-``k`` right singular vectors ``B = V_k^T`` covering
    at least ``energy_keep`` of ``||A||_F^2`` (capped at ``max_rows``). Uncentered by
    default (``center=False``) so ``P_null(ΔW) @ x_i ≈ 0`` annihilates anchor drift
    including the activation mean direction.
    """
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")
    if not (0.0 <= energy_keep <= 1.0):
        raise ValueError(f"energy_keep must be in [0.0, 1.0], got {energy_keep}")

    be = available_backend(backend)

    if be == "torch":
        t = (
            activations.detach().to(dtype=_torch.float64)
            if isinstance(activations, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(activations), dtype=_torch.float64)
        )
        if t.ndim != 2:
            raise ValueError(f"activations must be 2D (N, d_in), got shape {tuple(t.shape)}")
        n_rows, d_in = int(t.shape[0]), int(t.shape[1])
        if n_rows == 0 or d_in == 0 or max_rows == 0 or energy_keep == 0.0:
            empty = _torch.zeros((0, d_in), dtype=_torch.float64, device=t.device)
            return PCABasisResult(empty, [], 0.0, 0.0, 0, d_in, 0.0, "torch")
        if center:
            t = t - t.mean(dim=0, keepdim=True)
        _, s, vh = _torch.linalg.svd(t, full_matrices=False)
        energies = (s * s).tolist()
        k, total, retained = _select_rank_by_energy(energies, max_rows, energy_keep)
        basis = vh[:k, :].contiguous()
        if k > 0:
            eye = _torch.eye(k, dtype=_torch.float64, device=basis.device)
            ortho_err = float((basis @ basis.T - eye).abs().max().item())
        else:
            ortho_err = 0.0
        return PCABasisResult(
            basis=basis,
            singular_values=[float(x) for x in s[:k].tolist()],
            total_energy=total,
            retained_energy=retained,
            rank=k,
            input_dim=d_in,
            max_orthonormality_err=ortho_err,
            backend="torch",
        )

    if be == "numpy":
        arr = (
            activations.astype(_np.float64, copy=True)
            if isinstance(activations, _np.ndarray)
            else _np.asarray(_matrix_to_lists(activations), dtype=_np.float64)
        )
        if arr.ndim != 2:
            raise ValueError(f"activations must be 2D (N, d_in), got shape {arr.shape}")
        n_rows, d_in = int(arr.shape[0]), int(arr.shape[1])
        if n_rows == 0 or d_in == 0 or max_rows == 0 or energy_keep == 0.0:
            empty = _np.zeros((0, d_in), dtype=_np.float64)
            return PCABasisResult(empty, [], 0.0, 0.0, 0, d_in, 0.0, "numpy")
        if center:
            arr = arr - arr.mean(axis=0, keepdims=True)
        _, s, vh = _np.linalg.svd(arr, full_matrices=False)
        energies = (s * s).tolist()
        k, total, retained = _select_rank_by_energy(energies, max_rows, energy_keep)
        basis = _np.ascontiguousarray(vh[:k, :], dtype=_np.float64)
        if k > 0:
            ortho_err = float(_np.max(_np.abs(basis @ basis.T - _np.eye(k, dtype=_np.float64))))
        else:
            ortho_err = 0.0
        return PCABasisResult(
            basis=basis,
            singular_values=[float(x) for x in s[:k].tolist()],
            total_energy=total,
            retained_energy=retained,
            rank=k,
            input_dim=d_in,
            max_orthonormality_err=ortho_err,
            backend="numpy",
        )

    # Pure-Python exact float64 path.
    mat = _matrix_to_lists(activations)
    n_rows = len(mat)
    d_in = len(mat[0]) if n_rows > 0 else 0
    if n_rows == 0 or d_in == 0 or max_rows == 0 or energy_keep == 0.0:
        return PCABasisResult([], [], 0.0, 0.0, 0, d_in, 0.0, "pure")
    if center:
        mean = [math.fsum(mat[r][c] for r in range(n_rows)) / n_rows for c in range(d_in)]
        mat = [[mat[r][c] - mean[c] for c in range(d_in)] for r in range(n_rows)]

    mat_t = _pure_transpose(mat)
    if n_rows <= d_in:
        gram = _pure_matmul(mat, mat_t)  # (N, N)
        evals, u_rows = _pure_jacobi_eigh(gram)
        k, total, retained = _select_rank_by_energy(evals, max_rows, energy_keep)
        raw_v: list[list[float]] = []
        svals: list[float] = []
        for idx in range(k):
            lam = max(0.0, evals[idx])
            if lam <= 1e-24:
                continue
            sv = math.sqrt(lam)
            u = u_rows[idx]
            # v = (A^T @ u) / sv
            v_vec = [_pure_dot(mat_t[c], u) / sv for c in range(d_in)]
            raw_v.append(v_vec)
            svals.append(sv)
        basis_rows = _pure_mgs_orthonormalize(raw_v)
    else:
        gram = _pure_matmul(mat_t, mat)  # (d_in, d_in)
        evals, v_rows = _pure_jacobi_eigh(gram)
        k, total, retained = _select_rank_by_energy(evals, max_rows, energy_keep)
        raw_v = []
        svals = []
        for idx in range(k):
            lam = max(0.0, evals[idx])
            if lam <= 1e-24:
                continue
            raw_v.append(v_rows[idx])
            svals.append(math.sqrt(lam))
        basis_rows = _pure_mgs_orthonormalize(raw_v)

    svals = svals[: len(basis_rows)]
    ortho_err = _orthonormality_err_lists(basis_rows)
    return PCABasisResult(
        basis=basis_rows,
        singular_values=svals,
        total_energy=total,
        retained_energy=retained,
        rank=len(basis_rows),
        input_dim=d_in,
        max_orthonormality_err=ortho_err,
        backend="pure",
    )


def build_pca_basis_from_gram(
    gram_matrix: Any,
    max_rows: int = 16,
    energy_keep: float = 0.90,
    *,
    backend: str = "auto",
) -> PCABasisResult:
    """Build ``P_null`` basis directly from an accumulated Gram matrix ``G = X^T X``.

    Allows streaming anchor capture in ``O(d_in^2)`` memory regardless of anchor token count.
    """
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")
    if not (0.0 <= energy_keep <= 1.0):
        raise ValueError(f"energy_keep must be in [0.0, 1.0], got {energy_keep}")

    be = available_backend(backend)
    if be == "torch":
        g = (
            gram_matrix.detach().to(dtype=_torch.float64)
            if isinstance(gram_matrix, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(gram_matrix), dtype=_torch.float64)
        )
        if g.ndim != 2 or g.shape[0] != g.shape[1]:
            raise ValueError(f"gram_matrix must be square 2D, got {tuple(g.shape)}")
        d_in = int(g.shape[0])
        if d_in == 0 or max_rows == 0 or energy_keep == 0.0:
            empty = _torch.zeros((0, d_in), dtype=_torch.float64, device=g.device)
            return PCABasisResult(empty, [], 0.0, 0.0, 0, d_in, 0.0, "torch")
        g = 0.5 * (g + g.T)
        evals_asc, evecs_asc = _torch.linalg.eigh(g)
        evals = torch_evals = _torch.flip(evals_asc, dims=(0,))
        evecs = _torch.flip(evecs_asc, dims=(1,))  # columns are eigenvectors
        k, total, retained = _select_rank_by_energy(torch_evals.tolist(), max_rows, energy_keep)
        basis = evecs[:, :k].T.contiguous()
        svals = [math.sqrt(max(0.0, float(x))) for x in evals[:k].tolist()]
        ortho_err = (
            float((basis @ basis.T - _torch.eye(k, dtype=_torch.float64, device=basis.device)).abs().max().item())
            if k > 0
            else 0.0
        )
        return PCABasisResult(basis, svals, total, retained, k, d_in, ortho_err, "torch")

    if be == "numpy":
        g = (
            gram_matrix.astype(_np.float64, copy=True)
            if isinstance(gram_matrix, _np.ndarray)
            else _np.asarray(_matrix_to_lists(gram_matrix), dtype=_np.float64)
        )
        if g.ndim != 2 or g.shape[0] != g.shape[1]:
            raise ValueError(f"gram_matrix must be square 2D, got {g.shape}")
        d_in = int(g.shape[0])
        if d_in == 0 or max_rows == 0 or energy_keep == 0.0:
            return PCABasisResult(_np.zeros((0, d_in), dtype=_np.float64), [], 0.0, 0.0, 0, d_in, 0.0, "numpy")
        g = 0.5 * (g + g.T)
        evals_asc, evecs_asc = _np.linalg.eigh(g)
        evals = evals_asc[::-1]
        evecs = evecs_asc[:, ::-1]
        k, total, retained = _select_rank_by_energy(evals.tolist(), max_rows, energy_keep)
        basis = _np.ascontiguousarray(evecs[:, :k].T, dtype=_np.float64)
        svals = [math.sqrt(max(0.0, float(x))) for x in evals[:k].tolist()]
        ortho_err = (
            float(_np.max(_np.abs(basis @ basis.T - _np.eye(k, dtype=_np.float64))))
            if k > 0
            else 0.0
        )
        return PCABasisResult(basis, svals, total, retained, k, d_in, ortho_err, "numpy")

    g_list = _matrix_to_lists(gram_matrix)
    d_in = len(g_list)
    if d_in == 0 or max_rows == 0 or energy_keep == 0.0:
        return PCABasisResult([], [], 0.0, 0.0, 0, d_in, 0.0, "pure")
    if len(g_list[0]) != d_in:
        raise ValueError(f"gram_matrix must be square, got ({d_in}, {len(g_list[0])})")
    evals, v_rows = _pure_jacobi_eigh(g_list)
    k, total, retained = _select_rank_by_energy(evals, max_rows, energy_keep)
    raw_v = [v_rows[i] for i in range(k) if evals[i] > 1e-24]
    svals = [math.sqrt(max(0.0, evals[i])) for i in range(k) if evals[i] > 1e-24]
    basis_rows = _pure_mgs_orthonormalize(raw_v)
    return PCABasisResult(
        basis_rows,
        svals[: len(basis_rows)],
        total,
        retained,
        len(basis_rows),
        d_in,
        _orthonormality_err_lists(basis_rows),
        "pure",
    )


# ---------------------------------------------------------------------------
# Right-Nullspace Projection
# ---------------------------------------------------------------------------

def _unwrap_basis(basis: Any) -> Any:
    return basis.basis if isinstance(basis, PCABasisResult) else basis


def project_delta_right_nullspace(
    delta_w: Any,
    basis: Any,
    *,
    backend: str = "auto",
) -> Any:
    """Project ``delta_w`` (``d_out x d_in``) into the right nullspace of ``basis`` (``k x d_in``).

    Computes ``delta_w_proj = delta_w - (delta_w @ basis.T) @ basis`` in ``float64``,
    guaranteeing ``delta_w_proj @ basis.T == 0`` (to machine precision) so anchor
    activations in ``span(basis)`` experience zero first-order output perturbation.
    """
    b_raw = _unwrap_basis(basis)
    be = available_backend(backend)

    if be == "torch":
        dw = (
            delta_w.detach().to(dtype=_torch.float64)
            if isinstance(delta_w, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(delta_w), dtype=_torch.float64)
        )
        if b_raw is None:
            return dw.clone()
        b = (
            b_raw.detach().to(dtype=_torch.float64, device=dw.device)
            if isinstance(b_raw, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(b_raw), dtype=_torch.float64, device=dw.device)
        )
        if b.numel() == 0:
            return dw.clone()
        if b.ndim != 2 or dw.ndim != 2 or b.shape[1] != dw.shape[1]:
            raise ValueError(
                f"Shape mismatch: delta_w={tuple(dw.shape)}, basis={tuple(b.shape)}"
            )
        return dw - (dw @ b.T) @ b

    if be == "numpy":
        dw = (
            delta_w.astype(_np.float64, copy=True)
            if isinstance(delta_w, _np.ndarray)
            else _np.asarray(_matrix_to_lists(delta_w), dtype=_np.float64)
        )
        if b_raw is None:
            return dw
        b = (
            b_raw.astype(_np.float64, copy=False)
            if isinstance(b_raw, _np.ndarray)
            else _np.asarray(_matrix_to_lists(b_raw), dtype=_np.float64)
        )
        if b.size == 0:
            return dw
        if b.ndim != 2 or dw.ndim != 2 or b.shape[1] != dw.shape[1]:
            raise ValueError(f"Shape mismatch: delta_w={dw.shape}, basis={b.shape}")
        return dw - (dw @ b.T) @ b

    dw_list = _matrix_to_lists(delta_w)
    if b_raw is None:
        return [list(row) for row in dw_list]
    b_list = _matrix_to_lists(b_raw)
    if not b_list:
        return [list(row) for row in dw_list]
    d_out = len(dw_list)
    d_in = len(dw_list[0]) if d_out > 0 else 0
    if len(b_list[0]) != d_in:
        raise ValueError(
            f"Shape mismatch: delta_w=({d_out}, {d_in}), basis=({len(b_list)}, {len(b_list[0])})"
        )
    # coeffs = dw @ b.T -> (d_out, k)
    k = len(b_list)
    out: list[list[float]] = []
    for i in range(d_out):
        row = list(dw_list[i])
        for j in range(k):
            bj = b_list[j]
            coeff = _pure_dot(row, bj)
            if coeff != 0.0:
                row = [x - coeff * y for x, y in zip(row, bj)]
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# WiSE-FT Low-Displacement BF16 Merge & Accounting
# ---------------------------------------------------------------------------

@dataclass
class MergeStats:
    """Exact Frobenius, energy, orthogonality, and BF16 change accounting for one tensor."""

    tensor_name: str
    shape: tuple[int, int]
    merge_scale: float
    pnull_rank: int
    pre_proj_frob: float
    post_proj_frob: float
    pre_cast_scaled_frob: float
    delta_frob: float
    base_frob: float
    rel_param_drift: float
    retained_energy_frac: float
    changed_bf16_count: int
    total_elements: int
    max_abs_delta: float
    max_abs_ortho_err: float
    rel_ortho_err: float

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["shape"] = list(self.shape)
        return d


def wiseft_merge_bf16(
    w_base: Any,
    delta_w: Any,
    basis: Any = None,
    *,
    merge_scale: float = 0.5,
    tensor_name: str = "<unnamed>",
    max_delta_frob: float | None = None,
    max_rel_param_drift: float | None = None,
    backend: str = "auto",
) -> tuple[Any, MergeStats]:
    """Apply ``W_new = cast_bf16(W_base + merge_scale * P_null(ΔW))`` with exact accounting.

    Returns ``(w_new, MergeStats)`` where ``w_new`` matches the active backend type
    (``torch.bfloat16`` Tensor for ``torch``; ``np.ndarray`` float32 of exact BF16 values
    for ``numpy``; ``list[list[float]]`` of exact BF16 values for ``pure``).
    """
    if not math.isfinite(merge_scale) or not (0.0 < merge_scale <= 1.0):
        raise SafetyBudgetError(
            "E_UNSAFE_MERGE_SCALE",
            f"merge_scale must be in (0.0, 1.0], got {merge_scale!r}",
        )

    be = available_backend(backend)
    b_raw = _unwrap_basis(basis)

    if be == "torch":
        wb_bf16 = (
            w_base.detach().to(dtype=_torch.bfloat16)
            if isinstance(w_base, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(w_base), dtype=_torch.bfloat16)
        )
        dw = (
            delta_w.detach().to(dtype=_torch.float64, device=wb_bf16.device)
            if isinstance(delta_w, _torch.Tensor)
            else _torch.tensor(_matrix_to_lists(delta_w), dtype=_torch.float64, device=wb_bf16.device)
        )
        if wb_bf16.shape != dw.shape or wb_bf16.ndim != 2:
            raise ValueError(
                f"Shape mismatch for {tensor_name}: w_base={tuple(wb_bf16.shape)}, delta_w={tuple(dw.shape)}"
            )
        wb_f64 = wb_bf16.to(dtype=_torch.float64)
        pre_proj_frob = float(_torch.linalg.norm(dw).item())
        dw_proj = project_delta_right_nullspace(dw, b_raw, backend="torch")
        post_proj_frob = float(_torch.linalg.norm(dw_proj).item())

        pnull_rank = 0
        max_abs_ortho = 0.0
        rel_ortho = 0.0
        if b_raw is not None:
            b_t = (
                b_raw.detach().to(dtype=_torch.float64, device=wb_bf16.device)
                if isinstance(b_raw, _torch.Tensor)
                else _torch.tensor(_matrix_to_lists(b_raw), dtype=_torch.float64, device=wb_bf16.device)
            )
            pnull_rank = int(b_t.shape[0])
            if pnull_rank > 0:
                residual = dw_proj @ b_t.T
                max_abs_ortho = float(residual.abs().max().item())
                rel_ortho = float(_torch.linalg.norm(residual).item()) / max(post_proj_frob, 1e-12)

        dw_scaled = dw_proj * float(merge_scale)
        pre_cast_scaled_frob = float(_torch.linalg.norm(dw_scaled).item())
        w_new_bf16 = (wb_f64 + dw_scaled).to(dtype=_torch.bfloat16)
        eff_delta = w_new_bf16.to(dtype=_torch.float64) - wb_f64

        delta_frob = float(_torch.linalg.norm(eff_delta).item())
        base_frob = float(_torch.linalg.norm(wb_f64).item())
        rel_drift = delta_frob / max(base_frob, 1e-12)
        retained = (
            (post_proj_frob * post_proj_frob) / (pre_proj_frob * pre_proj_frob)
            if pre_proj_frob > 0.0
            else 1.0
        )
        changed = int((w_new_bf16.view(_torch.uint16) != wb_bf16.view(_torch.uint16)).sum().item())
        max_abs_delta = float(eff_delta.abs().max().item()) if eff_delta.numel() > 0 else 0.0
        shape = (int(wb_bf16.shape[0]), int(wb_bf16.shape[1]))
        w_out: Any = w_new_bf16

    elif be == "numpy":
        wb_raw = _matrix_to_lists(w_base)
        dw = (
            delta_w.astype(_np.float64, copy=False)
            if isinstance(delta_w, _np.ndarray)
            else _np.asarray(_matrix_to_lists(delta_w), dtype=_np.float64)
        )
        d_out, d_in = len(wb_raw), len(wb_raw[0]) if wb_raw else 0
        if dw.shape != (d_out, d_in):
            raise ValueError(f"Shape mismatch for {tensor_name}: w_base={(d_out, d_in)}, delta_w={dw.shape}")
        wb_u16 = [[float_to_bf16_u16(v) for v in row] for row in wb_raw]
        wb_f64 = _np.asarray([[bf16_u16_to_float(u) for u in row] for row in wb_u16], dtype=_np.float64)

        pre_proj_frob = float(_np.linalg.norm(dw))
        dw_proj = project_delta_right_nullspace(dw, b_raw, backend="numpy")
        post_proj_frob = float(_np.linalg.norm(dw_proj))

        pnull_rank = 0
        max_abs_ortho = 0.0
        rel_ortho = 0.0
        if b_raw is not None:
            b_arr = (
                b_raw.astype(_np.float64, copy=False)
                if isinstance(b_raw, _np.ndarray)
                else _np.asarray(_matrix_to_lists(b_raw), dtype=_np.float64)
            )
            pnull_rank = int(b_arr.shape[0])
            if pnull_rank > 0:
                residual = dw_proj @ b_arr.T
                max_abs_ortho = float(_np.max(_np.abs(residual)))
                rel_ortho = float(_np.linalg.norm(residual)) / max(post_proj_frob, 1e-12)

        dw_scaled = dw_proj * float(merge_scale)
        pre_cast_scaled_frob = float(_np.linalg.norm(dw_scaled))
        merged_f64 = wb_f64 + dw_scaled
        wn_u16 = [[float_to_bf16_u16(float(merged_f64[r, c])) for c in range(d_in)] for r in range(d_out)]
        wn_f64 = _np.asarray([[bf16_u16_to_float(u) for u in row] for row in wn_u16], dtype=_np.float64)
        eff_delta = wn_f64 - wb_f64

        delta_frob = float(_np.linalg.norm(eff_delta))
        base_frob = float(_np.linalg.norm(wb_f64))
        rel_drift = delta_frob / max(base_frob, 1e-12)
        retained = (
            (post_proj_frob * post_proj_frob) / (pre_proj_frob * pre_proj_frob)
            if pre_proj_frob > 0.0
            else 1.0
        )
        changed = sum(
            1
            for r in range(d_out)
            for c in range(d_in)
            if wn_u16[r][c] != wb_u16[r][c]
        )
        max_abs_delta = float(_np.max(_np.abs(eff_delta))) if eff_delta.size > 0 else 0.0
        shape = (d_out, d_in)
        w_out = wn_f64.astype(_np.float32)

    else:
        wb_raw = _matrix_to_lists(w_base)
        dw_list = _matrix_to_lists(delta_w)
        d_out = len(wb_raw)
        d_in = len(wb_raw[0]) if d_out > 0 else 0
        if len(dw_list) != d_out or (d_out > 0 and len(dw_list[0]) != d_in):
            raise ValueError(
                f"Shape mismatch for {tensor_name}: w_base=({d_out}, {d_in}), "
                f"delta_w=({len(dw_list)}, {len(dw_list[0]) if dw_list else 0})"
            )
        wb_u16 = [[float_to_bf16_u16(v) for v in row] for row in wb_raw]
        wb_f64 = [[bf16_u16_to_float(u) for u in row] for row in wb_u16]

        pre_proj_frob = math.sqrt(math.fsum(x * x for row in dw_list for x in row))
        dw_proj = project_delta_right_nullspace(dw_list, b_raw, backend="pure")
        post_proj_frob = math.sqrt(math.fsum(x * x for row in dw_proj for x in row))

        pnull_rank = 0
        max_abs_ortho = 0.0
        rel_ortho = 0.0
        if b_raw is not None:
            b_list = _matrix_to_lists(b_raw)
            pnull_rank = len(b_list)
            if pnull_rank > 0:
                res_sq = 0.0
                for r in range(d_out):
                    for k_idx in range(pnull_rank):
                        val = _pure_dot(dw_proj[r], b_list[k_idx])
                        av = abs(val)
                        if av > max_abs_ortho:
                            max_abs_ortho = av
                        res_sq += val * val
                rel_ortho = math.sqrt(res_sq) / max(post_proj_frob, 1e-12)

        pre_cast_scaled_frob = post_proj_frob * float(merge_scale)
        wn_u16: list[list[int]] = []
        wn_f64: list[list[float]] = []
        changed = 0
        eff_sq = 0.0
        base_sq = 0.0
        max_abs_delta = 0.0
        ms = float(merge_scale)
        for r in range(d_out):
            u_row: list[int] = []
            f_row: list[float] = []
            for c in range(d_in):
                b_val = wb_f64[r][c]
                base_sq += b_val * b_val
                new_u = float_to_bf16_u16(b_val + ms * dw_proj[r][c])
                new_f = bf16_u16_to_float(new_u)
                if new_u != wb_u16[r][c]:
                    changed += 1
                diff = new_f - b_val
                eff_sq += diff * diff
                ad = abs(diff)
                if ad > max_abs_delta:
                    max_abs_delta = ad
                u_row.append(new_u)
                f_row.append(new_f)
            wn_u16.append(u_row)
            wn_f64.append(f_row)

        delta_frob = math.sqrt(eff_sq)
        base_frob = math.sqrt(base_sq)
        rel_drift = delta_frob / max(base_frob, 1e-12)
        retained = (
            (post_proj_frob * post_proj_frob) / (pre_proj_frob * pre_proj_frob)
            if pre_proj_frob > 0.0
            else 1.0
        )
        shape = (d_out, d_in)
        w_out = wn_f64

    stats = MergeStats(
        tensor_name=tensor_name,
        shape=shape,
        merge_scale=float(merge_scale),
        pnull_rank=pnull_rank,
        pre_proj_frob=pre_proj_frob,
        post_proj_frob=post_proj_frob,
        pre_cast_scaled_frob=pre_cast_scaled_frob,
        delta_frob=delta_frob,
        base_frob=base_frob,
        rel_param_drift=rel_drift,
        retained_energy_frac=min(1.0, max(0.0, retained)),
        changed_bf16_count=changed,
        total_elements=shape[0] * shape[1],
        max_abs_delta=max_abs_delta,
        max_abs_ortho_err=max_abs_ortho,
        rel_ortho_err=rel_ortho,
    )

    if max_delta_frob is not None and stats.delta_frob > max_delta_frob:
        raise SafetyBudgetError(
            "E_EXCEEDS_FROB_BUDGET",
            f"Tensor {tensor_name} delta_frob={stats.delta_frob:.6f} exceeds cap {max_delta_frob:.6f}",
        )
    if max_rel_param_drift is not None and stats.rel_param_drift > max_rel_param_drift:
        raise SafetyBudgetError(
            "E_EXCEEDS_REL_DRIFT",
            f"Tensor {tensor_name} rel_param_drift={stats.rel_param_drift:.6f} exceeds cap {max_rel_param_drift:.6f}",
        )

    return w_out, stats


def summarize_and_check_budgets(
    stats_list: Sequence[MergeStats],
    *,
    max_delta_frob_budget: float | None = None,
    max_rel_param_drift: float | None = None,
) -> dict[str, Any]:
    """Compute global multi-tensor Frobenius stats and enforce EditPlan safety caps."""
    total_pre_proj = math.sqrt(math.fsum(s.pre_proj_frob ** 2 for s in stats_list))
    total_post_proj = math.sqrt(math.fsum(s.post_proj_frob ** 2 for s in stats_list))
    total_delta = math.sqrt(math.fsum(s.delta_frob ** 2 for s in stats_list))
    max_rel = max((s.rel_param_drift for s in stats_list), default=0.0)
    max_abs = max((s.max_abs_delta for s in stats_list), default=0.0)
    max_ortho = max((s.max_abs_ortho_err for s in stats_list), default=0.0)
    total_changed = sum(s.changed_bf16_count for s in stats_list)
    total_elems = sum(s.total_elements for s in stats_list)
    agg_retained = (
        (total_post_proj ** 2) / (total_pre_proj ** 2) if total_pre_proj > 0.0 else 1.0
    )

    if max_delta_frob_budget is not None and total_delta > max_delta_frob_budget:
        raise SafetyBudgetError(
            "E_EXCEEDS_FROB_BUDGET",
            f"Aggregate delta_frob={total_delta:.6f} exceeds plan max_delta_frob_budget={max_delta_frob_budget:.6f}",
        )
    if max_rel_param_drift is not None and max_rel > max_rel_param_drift:
        raise SafetyBudgetError(
            "E_EXCEEDS_REL_DRIFT",
            f"Max per-tensor rel_param_drift={max_rel:.6f} exceeds plan max_rel_param_drift={max_rel_param_drift:.6f}",
        )

    return {
        "num_edited_tensors": len(stats_list),
        "total_pre_proj_frob": total_pre_proj,
        "total_post_proj_frob": total_post_proj,
        "total_delta_frob": total_delta,
        "aggregate_retained_energy_frac": min(1.0, max(0.0, agg_retained)),
        "max_rel_param_drift": max_rel,
        "max_abs_delta": max_abs,
        "max_abs_ortho_err": max_ortho,
        "total_changed_bf16_count": total_changed,
        "total_elements": total_elems,
        "per_tensor": {s.tensor_name: s.to_dict() for s in stats_list},
    }
