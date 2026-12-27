"""Closed-Form Zero-Gradient Weight-Space Programming Core (`optimizer_updates = 0`) for `rsi-lab`.

Inspired by the closed-form nullspace-constrained rank-r `attn.wo_ud` editing recipe in
`Ash-Eriga/Inkling-2-Mini-Thinkingless` (`Apache-2.0`), generalized to a clean, deterministic,
framework-free Functional Core (`numpy` / optional `torch` + `safetensors` adapter export):

Given:
  - Positive activation inputs `X_pos` (`[n_pos, d_in]`) and desired residual steering deltas
    `dY_pos` (`[n_pos, d_out]`) harvested from verified DEV `(repaired_fix vs turn0_rejected)` pairs
    (or pass 1..2 vs pass 0 recurrent loop states).
  - Nullspace / anchor activation inputs `X_zero` (`[n_zero, d_in]`) harvested from prior anchor
    suites, retention probes, or pass-0 states that MUST NOT be disturbed.

Solves in exact closed form (`0` gradient steps):
  dW* = ((1/n_pos) dY_pos^T X_pos) @ ((1/n_pos) X_pos^T X_pos + (w_zero/n_zero) X_zero^T X_zero + lam I)^{-1}

Then applies exact rank-r truncated SVD (`dW_r = B @ A`) to emit:
  1. The treatment LoRA factors `(lora_A [r, d_in], lora_B [d_out, r])` with full audit metrics
     (`sv_energy_frac`, `pos_mean_cos`, `pos_mean_proj`, `zero_over_pos_leak`, `dw_norm`).
  2. A deterministic norm-matched orthogonal causal control `(lora_A, lora_B_ctrl)` satisfying:
       - `||dW_ctrl||_F / ||dW_r||_F == 1.0`
       - `|<dW_r, dW_ctrl>_F| / (||dW_r||_F ||dW_ctrl||_F) < 1e-6`
       - `||dW_ctrl x||_2 == ||dW_r x||_2` for EVERY input vector `x` (identical trigger norm!).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


WEIGHT_SPACE_SCHEMA_VERSION = "rsi_lab.weight_space_programming.v1"


class WeightSpaceRsiError(RuntimeError):
    """Fail-closed error raised during closed-form weight-space programming."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class LayerWeightEdit:
    """Closed-form rank-r LoRA edit + norm-matched orthogonal causal control for one linear layer."""

    layer_key: str
    rank: int
    d_in: int
    d_out: int
    lora_a: np.ndarray  # [r, d_in] float32
    lora_b: np.ndarray  # [d_out, r] float32
    lora_b_control: np.ndarray  # [d_out, r] float32 (orthogonal output subspace, identical norm)
    metrics: dict[str, float]

    def delta_w(self) -> np.ndarray:
        return self.lora_b.astype(np.float64) @ self.lora_a.astype(np.float64)

    def delta_w_control(self) -> np.ndarray:
        return self.lora_b_control.astype(np.float64) @ self.lora_a.astype(np.float64)


def _validate_2d(name: str, arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise WeightSpaceRsiError(
            "E_WS_BAD_SHAPE",
            f"{name} must be non-empty 2D array, got shape {a.shape}",
        )
    if not np.all(np.isfinite(a)):
        raise WeightSpaceRsiError("E_WS_NON_FINITE", f"{name} contains NaN or Inf")
    return a


def build_orthogonal_basis_like(
    u_ref: np.ndarray,
    *,
    seed: int = 20261227,
) -> np.ndarray:
    """Construct an orthonormal column matrix `U_orth` of the exact same shape `[d_out, r]` as
    orthonormal `u_ref` such that `U_orth^T U_orth = I_r` and `U_orth^T u_ref = 0`."""
    d_out, r = u_ref.shape
    if 2 * r > d_out:
        raise WeightSpaceRsiError(
            "E_WS_ORTH_DIM",
            f"cannot construct orthogonal complement of rank {r} in d_out={d_out} (need d_out >= 2*r)",
        )
    rng = np.random.default_rng(int(seed))
    cols: list[np.ndarray] = []
    # Repeated Modified Gram-Schmidt for machine-precision orthogonality (`< 1e-12`)
    for _attempt in range(64):
        if len(cols) >= r:
            break
        v = rng.standard_normal(d_out)
        for _pass in range(2):
            v = v - u_ref @ (u_ref.T @ v)
            for c in cols:
                v = v - c * float(np.dot(c, v))
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            cols.append(v / nrm)
    if len(cols) < r:
        raise WeightSpaceRsiError("E_WS_ORTH_FAILED", f"failed to sample {r} orthogonal basis vectors")
    return np.stack(cols, axis=1)


def solve_closed_form_weight_edit(
    *,
    layer_key: str,
    x_pos: np.ndarray,
    dy_pos: np.ndarray,
    x_zero: np.ndarray | None = None,
    rank: int = 1,
    lam: float = 0.01,
    zero_weight: float = 1.0,
    scale: float = 1.0,
    max_dw_norm: float | None = None,
    control_seed: int = 20261227,
) -> LayerWeightEdit:
    """Compute the exact closed-form ridge + nullspace-constrained rank-r edit (`0` gradient steps)
    plus its exact norm-matched orthogonal causal control."""
    xp = _validate_2d("x_pos", x_pos)
    dy = _validate_2d("dy_pos", dy_pos)
    if xp.shape[0] != dy.shape[0]:
        raise WeightSpaceRsiError(
            "E_WS_ROW_MISMATCH",
            f"x_pos rows ({xp.shape[0]}) != dy_pos rows ({dy.shape[0]})",
        )
    n_pos, d_in = xp.shape
    d_out = dy.shape[1]
    r_req = int(rank)
    if r_req < 1 or r_req > min(d_in, d_out):
        raise WeightSpaceRsiError(
            "E_WS_BAD_RANK",
            f"rank={r_req} out of valid range [1, {min(d_in, d_out)}]",
        )
    if float(lam) <= 0.0:
        raise WeightSpaceRsiError("E_WS_BAD_LAM", f"ridge lam must be > 0, got {lam}")
    if float(zero_weight) < 0.0:
        raise WeightSpaceRsiError("E_WS_BAD_ZERO_WEIGHT", f"zero_weight must be >= 0, got {zero_weight}")

    # Covariance & cross-covariance matrices
    cov = (xp.T @ xp) / float(n_pos)
    xz: np.ndarray | None = None
    if x_zero is not None and np.asarray(x_zero).size > 0:
        xz = _validate_2d("x_zero", x_zero)
        if xz.shape[1] != d_in:
            raise WeightSpaceRsiError(
                "E_WS_ZERO_DIM_MISMATCH",
                f"x_zero d_in ({xz.shape[1]}) != x_pos d_in ({d_in})",
            )
        if float(zero_weight) > 0.0:
            cov = cov + (float(zero_weight) / float(xz.shape[0])) * (xz.T @ xz)
    cov_reg = cov + float(lam) * np.eye(d_in, dtype=np.float64)

    # Cross-covariance rhs: (1/n_pos) * dy^T @ xp  [d_out, d_in]
    rhs = (dy.T @ xp) / float(n_pos)
    # Solve cov_reg @ dw^T = rhs^T  =>  dw = solve(cov_reg, rhs.T).T
    dw_full = np.linalg.solve(cov_reg, rhs.T).T * float(scale)

    # Exact rank-r SVD truncation
    u, s, vt = np.linalg.svd(dw_full, full_matrices=False)
    total_energy = float(np.sum(s * s))
    r_eff = min(r_req, int(np.sum(s > 1e-12)))
    if r_eff == 0:
        r_eff = 1
    u_r = u[:, :r_req]
    s_r = s[:r_req].copy()
    vt_r = vt[:r_req, :]

    if max_dw_norm is not None and float(max_dw_norm) > 0.0:
        cur_nrm = float(np.linalg.norm(s_r))
        if cur_nrm > float(max_dw_norm):
            s_r *= float(max_dw_norm) / cur_nrm

    sqrt_s = np.sqrt(np.maximum(s_r, 0.0))
    lora_b = (u_r * sqrt_s[None, :]).astype(np.float32)  # [d_out, r]
    lora_a = (sqrt_s[:, None] * vt_r).astype(np.float32)  # [r, d_in]

    # Exact norm-matched orthogonal causal control (identical A, orthogonal U_orth, identical sqrt_s)
    u_orth = build_orthogonal_basis_like(u_r, seed=control_seed)
    lora_b_ctrl = (u_orth * sqrt_s[None, :]).astype(np.float32)

    # Diagnostics matching Inkling-2-Mini-Thinkingless `adapters/meta.json`
    dw_r = lora_b.astype(np.float64) @ lora_a.astype(np.float64)
    dw_ctrl = lora_b_ctrl.astype(np.float64) @ lora_a.astype(np.float64)
    dw_norm = float(np.linalg.norm(dw_r, ord="fro"))
    ctrl_norm = float(np.linalg.norm(dw_ctrl, ord="fro"))
    norm_ratio = (ctrl_norm / dw_norm) if dw_norm > 1e-12 else 1.0
    cos_ec = (
        float(np.sum(dw_r * dw_ctrl) / (dw_norm * ctrl_norm))
        if (dw_norm > 1e-12 and ctrl_norm > 1e-12)
        else 0.0
    )

    pred_pos = xp @ dw_r.T  # [n_pos, d_out]
    pred_norms = np.linalg.norm(pred_pos, axis=1)
    dy_norms = np.linalg.norm(dy, axis=1)
    valid_cos = (pred_norms > 1e-12) & (dy_norms > 1e-12)
    pos_mean_cos = (
        float(np.mean(np.sum(pred_pos[valid_cos] * dy[valid_cos], axis=1) / (pred_norms[valid_cos] * dy_norms[valid_cos])))
        if np.any(valid_cos)
        else 0.0
    )
    pos_mean_proj = (
        float(np.mean(np.sum(pred_pos[valid_cos] * dy[valid_cos], axis=1) / (dy_norms[valid_cos] ** 2)))
        if np.any(valid_cos)
        else 0.0
    )
    pos_rms = float(np.sqrt(np.mean(pred_pos * pred_pos))) if pred_pos.size else 0.0
    if xz is not None:
        pred_zero = xz @ dw_r.T
        zero_rms = float(np.sqrt(np.mean(pred_zero * pred_zero))) if pred_zero.size else 0.0
        zero_over_pos_leak = (zero_rms / pos_rms) if pos_rms > 1e-12 else 0.0
    else:
        zero_over_pos_leak = 0.0

    sv_energy_frac = (
        float(np.sum(s[:r_req] * s[:r_req]) / total_energy) if total_energy > 1e-24 else 0.0
    )
    metrics = {
        "r_eff": float(r_eff),
        "sv_energy_frac": round(sv_energy_frac, 6),
        "pos_mean_cos": round(pos_mean_cos, 6),
        "pos_mean_proj": round(pos_mean_proj, 6),
        "zero_over_pos_leak": round(zero_over_pos_leak, 6),
        "dw_norm": round(dw_norm, 6),
        "cos_ec": float(cos_ec),
        "norm_ratio": round(norm_ratio, 6),
    }
    return LayerWeightEdit(
        layer_key=layer_key,
        rank=r_req,
        d_in=d_in,
        d_out=d_out,
        lora_a=lora_a,
        lora_b=lora_b,
        lora_b_control=lora_b_ctrl,
        metrics=metrics,
    )


def export_weight_space_lora_pair(
    *,
    edits: Sequence[LayerWeightEdit],
    out_dir: Path | str,
    adapter_name: str,
    target_modules: Sequence[str] = ("wo_ud",),
    base_model_id: str = "Ash-Eriga/Inkling-2-Mini-Thinkingless",
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export BOTH the treatment LoRA (`treatment/`) and exact norm-matched orthogonal causal
    control (`control/`) as standard PEFT/vLLM-compatible directories (`adapter_config.json`,
    `adapter_model.safetensors`, `meta.json`)."""
    if not edits:
        raise WeightSpaceRsiError("E_WS_NO_EDITS", "cannot export empty layer edits list")
    ranks = {e.rank for e in edits}
    if len(ranks) != 1:
        raise WeightSpaceRsiError("E_WS_MIXED_RANKS", f"all layer edits must share rank, got {sorted(ranks)}")
    rank = next(iter(ranks))
    root = Path(out_dir).resolve()
    treat_dir = root / "treatment"
    ctrl_dir = root / "control"
    treat_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    # Save using safetensors.numpy (pure, zero-GPU, zero-torch dependency!)
    from safetensors.numpy import save_file as st_save_file

    treat_tensors: dict[str, np.ndarray] = {}
    ctrl_tensors: dict[str, np.ndarray] = {}
    layer_metrics: dict[str, dict[str, float]] = {}
    for ed in edits:
        k_a = f"{ed.layer_key}.lora_A.weight"
        k_b = f"{ed.layer_key}.lora_B.weight"
        treat_tensors[k_a] = np.ascontiguousarray(ed.lora_a, dtype=np.float32)
        treat_tensors[k_b] = np.ascontiguousarray(ed.lora_b, dtype=np.float32)
        ctrl_tensors[k_a] = np.ascontiguousarray(ed.lora_a, dtype=np.float32)
        ctrl_tensors[k_b] = np.ascontiguousarray(ed.lora_b_control, dtype=np.float32)
        layer_metrics[ed.layer_key] = dict(ed.metrics)

    # Standard PEFT adapter_config.json with lora_alpha == r so effective scale is exactly 1.0!
    peft_cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": float(rank),
        "lora_dropout": 0.0,
        "r": int(rank),
        "target_modules": list(target_modules),
        "task_type": "CAUSAL_LM",
    }

    treat_st = treat_dir / "adapter_model.safetensors"
    ctrl_st = ctrl_dir / "adapter_model.safetensors"
    st_save_file(treat_tensors, str(treat_st))
    st_save_file(ctrl_tensors, str(ctrl_st))

    (treat_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ctrl_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    treat_sha = hashlib.sha256(treat_st.read_bytes()).hexdigest()
    ctrl_sha = hashlib.sha256(ctrl_st.read_bytes()).hexdigest()
    meta_common = {
        "schema": WEIGHT_SPACE_SCHEMA_VERSION,
        "adapter_name": adapter_name,
        "base_model_id": base_model_id,
        "optimizer_updates": 0,
        "rank": int(rank),
        "layers": layer_metrics,
        **(dict(extra_meta) if extra_meta else {}),
    }
    (treat_dir / "meta.json").write_text(
        json.dumps({**meta_common, "is_control": False, "weights_sha256": treat_sha}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (ctrl_dir / "meta.json").write_text(
        json.dumps({**meta_common, "is_control": True, "weights_sha256": ctrl_sha}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "schema": WEIGHT_SPACE_SCHEMA_VERSION,
        "adapter_name": adapter_name,
        "optimizer_updates": 0,
        "rank": int(rank),
        "layer_count": len(edits),
        "treatment_dir": str(treat_dir),
        "treatment_weights_sha256": treat_sha,
        "control_dir": str(ctrl_dir),
        "control_weights_sha256": ctrl_sha,
        "layers": layer_metrics,
    }
