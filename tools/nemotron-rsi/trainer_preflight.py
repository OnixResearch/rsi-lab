# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shift-Left Trainer Preflight: 4-Layer NemotronH Wrapper Contract & 1-Step Budget Gate.

Functional Core / Imperative Shell (`AGENTS.md §8`) module providing:
  1. `project_training_budget`: pure-core physics projection checking Node 6 wall-clock
     timeout, cumulative DEV cap (`node5_est_secs + projected_node6_secs`), and peak VRAM
     headroom with explicit safety margin and typed `PreflightVerdict`.
  2. `select_longest_preflight_rows`: selects the worst-case longest DEV rows (strictly
     preferring rows with valid `orpo_rejected` negatives attached) so a 1-step preflight
     stress-tests worst-case sequence length, ORPO 2-pass compute, and peak VRAM.
  3. `audit_nemotron_mamba_lora_wrapper_contract`: audits the REAL `routed_skill_trainer.py`
     functions (`resolve_locked_peft_targets`, `MODEL_ARCH_NEMOTRON_FULL`,
     `target_modules_for_arch`) and AST-extracted `_PEFTLoRALinear` class against a synthetic
     4-layer NemotronH hybrid model (Attention `q/k/v/o_proj`, Shared-MoE
     `shared_experts.{up,down}_proj`, Mamba-2 `out_proj` read via direct `.weight`/`.bias`),
     verifying target matching, exact Step-0 parity (`0.0`), effective weight formula, and
     analytical-vs-finite-difference gradients into both `lora_a` and `lora_b`. Runs natively
     with PyTorch (Spark 2 container) OR pure stdlib + NumPy reverse-mode autograd (host CPU).
  4. `run_preflight_1step_for_manifest`: Spark-2 container entrypoint that runs the wrapper
     contract audit, builds a temporary 1-step single-job manifest from the longest real DEV
     rows, invokes `routed_skill_trainer._ResidentTrainerSession`, measures `load_secs`,
     `ref_pass_secs`, `measured_step_secs`, and `peak_vram_gb`, evaluates
     `project_training_budget`, atomically writes a receipt JSON, and exits 0 (`PASS`) or
     2 (fail-closed).
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import routed_skill_trainer as rst  # noqa: E402

SCHEMA_PREFLIGHT_RECEIPT = "nemotron_routed_skill.trainer_preflight_receipt.v1"
_FORBIDDEN_DEV_SPLITS: frozenset[str] = frozenset({"eval", "val", "lockbox", "heldout", "anchor"})


class PreflightVerdict(str, Enum):
    """Fail-closed verdict emitted by trainer preflight gates."""

    PASS = "PASS"
    FAIL_TIMEOUT_RISK = "FAIL_TIMEOUT_RISK"
    FAIL_VRAM_RISK = "FAIL_VRAM_RISK"
    FAIL_CONTRACT_DEFECT = "FAIL_CONTRACT_DEFECT"


class TrainerPreflightError(RuntimeError):
    """Typed fail-closed error for invalid preflight inputs or harness invariants."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Functional Core: Physics Budget Projection & Worst-Case Row Selection
# ---------------------------------------------------------------------------


def _require_finite_non_negative(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise TrainerPreflightError(
            "E_INVALID_BUDGET_INPUT",
            f"{name} must be finite and >= 0.0, got {value!r}",
        )
    return fval


def _require_finite_positive(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise TrainerPreflightError(
            "E_INVALID_BUDGET_INPUT",
            f"{name} must be finite and > 0.0, got {value!r}",
        )
    return fval


def project_training_budget(
    *,
    load_secs: float,
    ref_pass_secs: float,
    measured_step_secs: float,
    n_unique_ref_rows: int,
    total_steps: int,
    orpo_active_steps: int,
    orpo_step_overhead_factor: float = 0.65,
    surgery_sweep_secs: float = 120.0,
    node6_timeout_secs: float = 6000.0,
    dev_cap_secs: float = 7200.0,
    node5_est_secs: float = 850.0,
    peak_vram_gb: float = 0.0,
    max_vram_gb: float = 110.0,
    safety_margin: float = 0.90,
) -> dict[str, Any]:
    """Pure-core physics projection for single-load multi-job LoRA training + DEV cap + VRAM.

    Time model:
        effective_steps = total_steps + orpo_active_steps * orpo_step_overhead_factor
        ref_total_secs  = n_unique_ref_rows * ref_pass_secs
        step_secs_total = effective_steps * measured_step_secs
        projected_node6 = load_secs + ref_total_secs + step_secs_total + surgery_sweep_secs
        projected_dev   = projected_node6 + node5_est_secs

    Safety caps:
        effective_node6_cap = node6_timeout_secs * safety_margin
        effective_dev_cap   = dev_cap_secs * safety_margin
        vram_headroom_gb    = max_vram_gb - peak_vram_gb
    """
    load_s = _require_finite_non_negative("load_secs", load_secs)
    ref_s = _require_finite_non_negative("ref_pass_secs", ref_pass_secs)
    step_s = _require_finite_non_negative("measured_step_secs", measured_step_secs)
    orpo_oh = _require_finite_non_negative("orpo_step_overhead_factor", orpo_step_overhead_factor)
    surg_s = _require_finite_non_negative("surgery_sweep_secs", surgery_sweep_secs)
    node5_s = _require_finite_non_negative("node5_est_secs", node5_est_secs)
    vram_gb = _require_finite_non_negative("peak_vram_gb", peak_vram_gb)

    node6_lim = _require_finite_positive("node6_timeout_secs", node6_timeout_secs)
    dev_lim = _require_finite_positive("dev_cap_secs", dev_cap_secs)
    vram_lim = _require_finite_positive("max_vram_gb", max_vram_gb)
    margin = _require_finite_positive("safety_margin", safety_margin)
    if margin > 1.0:
        raise TrainerPreflightError(
            "E_INVALID_BUDGET_INPUT",
            f"safety_margin must be in (0.0, 1.0], got {safety_margin!r}",
        )

    n_ref = int(n_unique_ref_rows)
    n_steps = int(total_steps)
    n_orpo = int(orpo_active_steps)
    if n_ref < 0 or n_steps < 0 or n_orpo < 0:
        raise TrainerPreflightError(
            "E_INVALID_BUDGET_INPUT",
            f"Step/row counts must be >= 0 (got n_unique_ref_rows={n_ref}, "
            f"total_steps={n_steps}, orpo_active_steps={n_orpo})",
        )
    if n_orpo > n_steps:
        raise TrainerPreflightError(
            "E_INVALID_BUDGET_INPUT",
            f"orpo_active_steps ({n_orpo}) cannot exceed total_steps ({n_steps})",
        )

    effective_steps = float(n_steps) + float(n_orpo) * orpo_oh
    ref_total_secs = float(n_ref) * ref_s
    step_compute_secs = effective_steps * step_s
    projected_node6_secs = load_s + ref_total_secs + step_compute_secs + surg_s
    projected_dev_secs = projected_node6_secs + node5_s

    effective_node6_cap = node6_lim * margin
    effective_dev_cap = dev_lim * margin
    margin_node6_secs = effective_node6_cap - projected_node6_secs
    margin_dev_secs = effective_dev_cap - projected_dev_secs
    vram_headroom_gb = vram_lim - vram_gb

    error_codes: list[str] = []
    if vram_headroom_gb < 0.0:
        error_codes.append("E_VRAM_LIMIT_EXCEEDED")
    if margin_node6_secs < 0.0:
        error_codes.append("E_NODE6_TIMEOUT_RISK")
    if margin_dev_secs < 0.0:
        error_codes.append("E_DEV_CAP_TIMEOUT_RISK")

    if "E_VRAM_LIMIT_EXCEEDED" in error_codes:
        verdict = PreflightVerdict.FAIL_VRAM_RISK
    elif error_codes:
        verdict = PreflightVerdict.FAIL_TIMEOUT_RISK
    else:
        verdict = PreflightVerdict.PASS

    return {
        "verdict": verdict.value,
        "projected_node6_secs": round(projected_node6_secs, 3),
        "projected_dev_secs": round(projected_dev_secs, 3),
        "margin_node6_secs": round(margin_node6_secs, 3),
        "margin_dev_secs": round(margin_dev_secs, 3),
        "vram_headroom_gb": round(vram_headroom_gb, 3),
        "error_codes": error_codes,
        "effective_steps": round(effective_steps, 3),
        "ref_total_secs": round(ref_total_secs, 3),
        "step_compute_secs": round(step_compute_secs, 3),
        "effective_node6_cap_secs": round(effective_node6_cap, 3),
        "effective_dev_cap_secs": round(effective_dev_cap, 3),
        "raw_margin_node6_secs": round(node6_lim - projected_node6_secs, 3),
        "raw_margin_dev_secs": round(dev_lim - projected_dev_secs, 3),
        "peak_vram_gb": round(vram_gb, 3),
        "max_vram_gb": round(vram_lim, 3),
        "safety_margin": round(margin, 4),
    }


def _extract_orpo_rejected(rec: Mapping[str, Any]) -> str:
    comp = str(rec.get("completion", ""))
    rej_raw = str(rec.get("orpo_rejected") or rec.get("turn0_rejected") or "").strip()
    if not rej_raw:
        return ""
    norm = rst._normalize_rejected_completion(comp, rej_raw)
    if not norm or norm == comp.strip():
        return ""
    return norm


def _row_stress_key(rec: Mapping[str, Any], row_index: int) -> tuple[int, int, int, int, str, int]:
    sys_p = str(rec.get("system_prompt") or "")
    prompt = str(rec.get("prompt") or "")
    comp = str(rec.get("completion") or "")
    rej = _extract_orpo_rejected(rec)
    has_orpo = 1 if rej else 0
    pos_chars = len(sys_p) + len(prompt) + len(comp)
    rej_chars = (len(sys_p) + len(prompt) + len(rej)) if has_orpo else 0
    peak_chars = max(pos_chars, rej_chars)
    total_chars = pos_chars + rej_chars
    return (has_orpo, peak_chars, total_chars, pos_chars, str(rec.get("task_id") or ""), -row_index)


def select_longest_preflight_rows(
    sft_jsonl_paths: Sequence[str | Path] | str | Path,
    *,
    n_rows: int = 2,
) -> list[dict[str, Any]]:
    """Select the `n_rows` longest real DEV rows, strictly preferring rows with `orpo_rejected`."""
    if int(n_rows) <= 0:
        raise TrainerPreflightError("E_INVALID_PREFLIGHT_N_ROWS", f"n_rows must be >= 1, got {n_rows}")

    paths: list[Path] = (
        [Path(sft_jsonl_paths)]
        if isinstance(sft_jsonl_paths, (str, Path))
        else [Path(p) for p in sft_jsonl_paths]
    )
    if not paths:
        raise TrainerPreflightError("E_PREFLIGHT_NO_PATHS", "No SFT JSONL paths supplied")

    candidates: list[tuple[tuple[int, int, int, int, str, int], dict[str, Any]]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    row_idx = 0
    for fp in paths:
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            rec = json.loads(line_s)
            if not isinstance(rec, Mapping):
                continue
            split_v = str(rec.get("split") or "").strip().lower()
            if split_v in _FORBIDDEN_DEV_SPLITS:
                raise TrainerPreflightError(
                    "E_PREFLIGHT_FORBIDDEN_SPLIT",
                    f"Refusing non-DEV split={split_v!r} in {fp}",
                )
            prompt = str(rec.get("prompt") or "")
            comp = str(rec.get("completion") or "")
            if not prompt.strip() or not comp.strip():
                continue
            sys_p = str(rec.get("system_prompt") or "")
            rej = _extract_orpo_rejected(rec)
            dedup_key = (sys_p, prompt, comp, rej)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            candidates.append((_row_stress_key(rec, row_idx), dict(rec)))
            row_idx += 1

    if not candidates:
        raise TrainerPreflightError(
            "E_PREFLIGHT_NO_ROWS",
            f"Found 0 valid DEV training rows across {[str(p) for p in paths]}",
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in candidates[: int(n_rows)]]


def _resolve_manifest_path(raw_path: str, base_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_file() or base_dir is None:
        return p
    rel_candidate = base_dir / p.name
    if rel_candidate.is_file():
        return rel_candidate
    return p


def summarize_manifest_workload(
    manifest: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute exact step counts, ORPO-active steps, and unique ref-cache rows from a manifest."""
    jobs = list(manifest.get("jobs") or [])
    if not jobs:
        raise TrainerPreflightError("E_PREFLIGHT_EMPTY_MANIFEST", "Manifest contains 0 jobs")

    grad_accum = max(1, int(manifest.get("grad_accum", 2)))
    max_epochs = float(manifest.get("max_epochs", 2.0))
    orpo_lambda = max(0.0, float(manifest.get("orpo_lambda", 0.0)))
    default_sys = str(manifest.get("system_prompt", ""))
    kl_anchor_init = bool(manifest.get("kl_anchor_init_adapter", False))
    enable_surgery = bool(manifest.get("weight_surgery_sweep", False))
    enable_probe = bool(manifest.get("enable_logit_margin_probe", False))

    total_steps = 0
    orpo_active_steps = 0
    unique_ref_keys: set[tuple[str, str, str, str]] = set()
    non_placebo_sft_paths: list[Path] = []
    all_sft_paths: list[Path] = []
    surgery_job_count = 0
    per_job: list[dict[str, Any]] = []

    for job in jobs:
        job_name = str(job.get("adapter_name", "unnamed"))
        placebo = bool(job.get("placebo_shuffled", False))
        pos_path = _resolve_manifest_path(str(job.get("sft_jsonl", "")), base_dir)
        rep_path = _resolve_manifest_path(str(job.get("replay_jsonl", "")), base_dir)
        all_sft_paths.append(pos_path)
        if not placebo:
            non_placebo_sft_paths.append(pos_path)

        pos_rows = (
            [json.loads(ln) for ln in pos_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if pos_path.is_file()
            else []
        )
        rep_rows = (
            [json.loads(ln) for ln in rep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rep_path.is_file()
            else []
        )
        req_steps = int(job.get("max_steps", 20))
        cap_by_pos_only = bool(job.get("cap_steps_by_pos_only", False))
        unique_ids = {str(r.get("task_id", i)) for i, r in enumerate(pos_rows + rep_rows)}
        pos_unique_ids = {str(r.get("task_id", i)) for i, r in enumerate(pos_rows)}
        eff_steps = rst.compute_dynamic_step_cap(
            requested_steps=req_steps,
            n_unique_samples=len(pos_unique_ids) if cap_by_pos_only else len(unique_ids),
            grad_accum=grad_accum,
            max_epochs=max_epochs,
            n_pos_samples=len(pos_rows),
            has_replay=False if cap_by_pos_only else (len(rep_rows) > 0),
        )
        if not pos_rows or eff_steps <= 0:
            per_job.append(
                {"adapter_name": job_name, "effective_steps": 0, "orpo_active": False, "skipped": True}
            )
            continue

        total_steps += eff_steps
        has_orpo_rows = any(bool(_extract_orpo_rejected(r)) for r in pos_rows)
        job_orpo_active = bool(orpo_lambda > 0.0 and not placebo and has_orpo_rows)
        if job_orpo_active:
            orpo_active_steps += eff_steps
        if (enable_surgery or enable_probe) and not placebo:
            surgery_job_count += 1

        has_init = bool(job.get("init_adapter_dir") or job.get("init_adapter_blend"))
        anchor_tag = f"init:{job_name}" if (kl_anchor_init and has_init) else "base"
        for rec in pos_rows + rep_rows:
            row_sys = rst._resolve_row_system_prompt(rec, default_sys)
            unique_ref_keys.add((anchor_tag, row_sys, str(rec.get("prompt", "")), str(rec.get("completion", ""))))

        per_job.append(
            {
                "adapter_name": job_name,
                "requested_steps": req_steps,
                "effective_steps": eff_steps,
                "orpo_active": job_orpo_active,
                "placebo_shuffled": placebo,
                "n_pos": len(pos_rows),
                "n_replay": len(rep_rows),
            }
        )

    return {
        "total_steps": total_steps,
        "orpo_active_steps": orpo_active_steps,
        "n_unique_ref_rows": len(unique_ref_keys),
        "sft_jsonl_paths": [str(p) for p in (non_placebo_sft_paths or all_sft_paths)],
        "surgery_job_count": surgery_job_count,
        "per_job": per_job,
    }


def build_1step_preflight_manifest(
    source_manifest: Mapping[str, Any],
    preflight_rows: Sequence[Mapping[str, Any]],
    *,
    work_dir: Path,
) -> dict[str, Any]:
    """Construct a temporary 1-step single-job manifest preserving exact model/ORPO settings."""
    if not preflight_rows:
        raise TrainerPreflightError("E_PREFLIGHT_NO_ROWS", "Cannot build 1-step manifest with 0 rows")

    work_dir.mkdir(parents=True, exist_ok=True)
    sft_path = work_dir / "preflight_sft.jsonl"
    replay_path = work_dir / "preflight_replay.jsonl"
    out_adapter_dir = work_dir / "preflight_adapter"
    out_receipt = work_dir / "preflight_train_receipt.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for row in preflight_rows:
            fh.write(json.dumps(dict(row), sort_keys=True) + "\n")
    replay_path.write_text("", encoding="utf-8")

    src_jobs = list(source_manifest.get("jobs") or [])
    template_job = next((j for j in src_jobs if not bool(j.get("placebo_shuffled", False))), src_jobs[0] if src_jobs else {})

    job_spec: dict[str, Any] = {
        "job_id": "preflight_1step",
        "adapter_name": "preflight_1step",
        "out_adapter_dir": str(out_adapter_dir),
        "sft_jsonl": str(sft_path),
        "replay_jsonl": str(replay_path),
        "max_steps": 1,
        "cap_steps_by_pos_only": False,
        "learning_rate": float(template_job.get("learning_rate", source_manifest.get("learning_rate", 1.5e-4))),
        "seed": int(template_job.get("seed", 20270101)),
        "placebo_shuffled": False,
    }
    if template_job.get("init_adapter_dir"):
        job_spec["init_adapter_dir"] = str(template_job["init_adapter_dir"])
    if template_job.get("init_adapter_blend"):
        job_spec["init_adapter_blend"] = list(template_job["init_adapter_blend"])
    if "last_sixth_lr_scale" in template_job:
        job_spec["last_sixth_lr_scale"] = float(template_job["last_sixth_lr_scale"])

    preflight_manifest = dict(source_manifest)
    preflight_manifest.update(
        {
            "out_receipt": str(out_receipt),
            "max_epochs": max(2.0, float(source_manifest.get("max_epochs", 2.0))),
            "enable_logit_margin_probe": False,
            "weight_surgery_sweep": False,
            "jobs": [job_spec],
        }
    )
    return preflight_manifest


# ---------------------------------------------------------------------------
# Minimal NumPy Reverse-Mode Autograd Backend (Host CPU Parity w/ PyTorch)
# ---------------------------------------------------------------------------


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    out = grad
    while out.ndim > len(target_shape):
        out = out.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and out.shape[axis] != 1:
            out = out.sum(axis=axis, keepdims=True)
    return out


class _MiniAutogradBackend:
    """Self-contained PyTorch-compatible reverse-mode autograd backend built purely on NumPy.

    Enables executing the EXACT AST-extracted `_PEFTLoRALinear` class from
    `routed_skill_trainer.py` on CPU-only hosts without PyTorch installed.
    """

    def __init__(self) -> None:
        self.name = "numpy_autograd"
        self._grad_enabled = True
        backend = self

        class _Tensor:
            def __init__(
                self,
                data: Any,
                *,
                requires_grad: bool = False,
                dtype: Any = np.float32,
                _children: tuple[Any, ...] = (),
                _backward: Callable[[], None] | None = None,
            ) -> None:
                arr = np.asarray(data, dtype=dtype)
                self.data: np.ndarray = arr.copy()
                self.requires_grad = bool(requires_grad)
                self.grad: _Tensor | None = None
                self._children = _children
                self._backward = _backward

            @property
            def shape(self) -> tuple[int, ...]:
                return self.data.shape

            @property
            def dtype(self) -> np.dtype[Any]:
                return self.data.dtype

            @property
            def device(self) -> str:
                return "cpu"

            def detach(self) -> _Tensor:
                return _Tensor(self.data, requires_grad=False, dtype=self.data.dtype)

            def numpy(self) -> np.ndarray:
                return self.data.copy()

            def item(self) -> float:
                return float(self.data.item())

            def float(self) -> _Tensor:
                return self.to(np.float32)

            def to(self, target: Any = None, *, device: Any = None, dtype: Any = None) -> _Tensor:
                t = dtype if dtype is not None else target
                if t == "cpu" or t is None:
                    return self
                dt = np.dtype(t)
                if dt == self.data.dtype:
                    return self
                req = bool(backend._grad_enabled and self.requires_grad)
                out = _Tensor(self.data.astype(dt), requires_grad=req, dtype=dt, _children=(self,) if req else ())
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        g = out.grad.data.astype(self.data.dtype)
                        self._accum_grad(g)
                    out._backward = _bw
                return out

            def copy_(self, other: Any) -> _Tensor:
                src = other.data if isinstance(other, _Tensor) else np.asarray(other)
                self.data[...] = src.astype(self.data.dtype, copy=False)
                return self

            def zero_(self) -> _Tensor:
                self.data.fill(0)
                return self

            def _accum_grad(self, g: np.ndarray) -> None:
                g_cast = np.asarray(g, dtype=self.data.dtype)
                if self.grad is None:
                    self.grad = _Tensor(g_cast, requires_grad=False, dtype=self.data.dtype)
                else:
                    self.grad.data = self.grad.data + g_cast

            def transpose(self, dim0: int, dim1: int) -> _Tensor:
                req = bool(backend._grad_enabled and self.requires_grad)
                out = _Tensor(
                    np.swapaxes(self.data, dim0, dim1),
                    requires_grad=req,
                    dtype=self.data.dtype,
                    _children=(self,) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        self._accum_grad(np.swapaxes(out.grad.data, dim0, dim1))
                    out._backward = _bw
                return out

            def __add__(self, other: Any) -> _Tensor:
                rhs = other if isinstance(other, _Tensor) else _Tensor(other, dtype=self.data.dtype)
                req = bool(backend._grad_enabled and (self.requires_grad or rhs.requires_grad))
                out = _Tensor(
                    self.data + rhs.data,
                    requires_grad=req,
                    dtype=np.result_type(self.data.dtype, rhs.data.dtype),
                    _children=(self, rhs) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        if self.requires_grad:
                            self._accum_grad(_unbroadcast(out.grad.data, self.shape))
                        if rhs.requires_grad:
                            rhs._accum_grad(_unbroadcast(out.grad.data, rhs.shape))
                    out._backward = _bw
                return out

            def __radd__(self, other: Any) -> _Tensor:
                return self.__add__(other)

            def __sub__(self, other: Any) -> _Tensor:
                rhs = other if isinstance(other, _Tensor) else _Tensor(other, dtype=self.data.dtype)
                req = bool(backend._grad_enabled and (self.requires_grad or rhs.requires_grad))
                out = _Tensor(
                    self.data - rhs.data,
                    requires_grad=req,
                    dtype=np.result_type(self.data.dtype, rhs.data.dtype),
                    _children=(self, rhs) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        if self.requires_grad:
                            self._accum_grad(_unbroadcast(out.grad.data, self.shape))
                        if rhs.requires_grad:
                            rhs._accum_grad(_unbroadcast(-out.grad.data, rhs.shape))
                    out._backward = _bw
                return out

            def __mul__(self, other: Any) -> _Tensor:
                rhs = other if isinstance(other, _Tensor) else _Tensor(other, dtype=self.data.dtype)
                req = bool(backend._grad_enabled and (self.requires_grad or rhs.requires_grad))
                out = _Tensor(
                    self.data * rhs.data,
                    requires_grad=req,
                    dtype=np.result_type(self.data.dtype, rhs.data.dtype),
                    _children=(self, rhs) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        if self.requires_grad:
                            self._accum_grad(_unbroadcast(out.grad.data * rhs.data, self.shape))
                        if rhs.requires_grad:
                            rhs._accum_grad(_unbroadcast(out.grad.data * self.data, rhs.shape))
                    out._backward = _bw
                return out

            def __rmul__(self, other: Any) -> _Tensor:
                return self.__mul__(other)

            def __matmul__(self, other: _Tensor) -> _Tensor:
                req = bool(backend._grad_enabled and (self.requires_grad or other.requires_grad))
                out = _Tensor(
                    self.data @ other.data,
                    requires_grad=req,
                    dtype=np.result_type(self.data.dtype, other.data.dtype),
                    _children=(self, other) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        g = out.grad.data
                        if self.requires_grad:
                            ga = g @ np.swapaxes(other.data, -1, -2)
                            self._accum_grad(_unbroadcast(ga, self.shape))
                        if other.requires_grad:
                            gb = np.swapaxes(self.data, -1, -2) @ g
                            other._accum_grad(_unbroadcast(gb, other.shape))
                    out._backward = _bw
                return out

            def __getitem__(self, idx: Any) -> _Tensor:
                req = bool(backend._grad_enabled and self.requires_grad)
                out = _Tensor(
                    self.data[idx],
                    requires_grad=req,
                    dtype=self.data.dtype,
                    _children=(self,) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        full = np.zeros_like(self.data)
                        np.add.at(full, idx, out.grad.data)
                        self._accum_grad(full)
                    out._backward = _bw
                return out

            def mean(self) -> _Tensor:
                req = bool(backend._grad_enabled and self.requires_grad)
                n_elem = max(1, int(self.data.size))
                out = _Tensor(
                    np.asarray(np.mean(self.data), dtype=self.data.dtype),
                    requires_grad=req,
                    dtype=self.data.dtype,
                    _children=(self,) if req else (),
                )
                if req:
                    def _bw() -> None:
                        if out.grad is None:
                            return
                        self._accum_grad(np.full_like(self.data, float(out.grad.data) / float(n_elem)))
                    out._backward = _bw
                return out

            def backward(self) -> None:
                topo: list[_Tensor] = []
                visited: set[int] = set()

                def _build(v: _Tensor) -> None:
                    vid = id(v)
                    if vid in visited:
                        return
                    visited.add(vid)
                    for ch in v._children:
                        _build(ch)
                    topo.append(v)

                _build(self)
                self.grad = _Tensor(np.ones_like(self.data), requires_grad=False, dtype=self.data.dtype)
                for node in reversed(topo):
                    if node._backward is not None:
                        node._backward()

        class _Parameter(_Tensor):
            def __init__(self, data: Any, requires_grad: bool = True) -> None:
                if isinstance(data, _Tensor):
                    super().__init__(data.data, requires_grad=requires_grad, dtype=data.data.dtype)
                else:
                    super().__init__(data, requires_grad=requires_grad, dtype=np.float32)

        class _Module:
            def __init__(self) -> None:
                object.__setattr__(self, "_modules", {})
                object.__setattr__(self, "_parameters", {})

            def __setattr__(self, name: str, value: Any) -> None:
                mods = self.__dict__.get("_modules")
                params = self.__dict__.get("_parameters")
                if mods is not None and params is not None:
                    if isinstance(value, _Module):
                        params.pop(name, None)
                        mods[name] = value
                    elif isinstance(value, _Parameter):
                        mods.pop(name, None)
                        params[name] = value
                    else:
                        mods.pop(name, None)
                        params.pop(name, None)
                object.__setattr__(self, name, value)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.forward(*args, **kwargs)

            def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, _Parameter]]:
                for pname, p in self._parameters.items():
                    yield (f"{prefix}.{pname}" if prefix else pname), p
                for mname, mod in self._modules.items():
                    sub_prefix = f"{prefix}.{mname}" if prefix else mname
                    yield from mod.named_parameters(prefix=sub_prefix)

            def get_submodule(self, target: str) -> _Module:
                if not target:
                    return self
                cur: Any = self
                for part in target.split("."):
                    if isinstance(cur, _ModuleDict):
                        cur = cur[part]
                    elif isinstance(cur, _ModuleList):
                        cur = cur[int(part)]
                    else:
                        cur = getattr(cur, part)
                return cur

        class _ModuleDict(_Module):
            def __init__(self, mapping: Mapping[str, _Module]) -> None:
                super().__init__()
                for k, v in mapping.items():
                    self._modules[str(k)] = v

            def __getitem__(self, key: str) -> _Module:
                return self._modules[str(key)]

            def values(self) -> Any:
                return self._modules.values()

        class _ModuleList(_Module):
            def __init__(self, modules: Sequence[_Module]) -> None:
                super().__init__()
                for idx, mod in enumerate(modules):
                    self._modules[str(idx)] = mod

            def __getitem__(self, idx: int) -> _Module:
                return self._modules[str(idx)]

        class _Linear(_Module):
            def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
                super().__init__()
                self.in_features = int(in_features)
                self.out_features = int(out_features)
                self.weight = _Parameter(np.zeros((out_features, in_features), dtype=np.float32), requires_grad=True)
                self.bias = _Parameter(np.zeros((out_features,), dtype=np.float32), requires_grad=True) if bias else None

            def forward(self, x: _Tensor) -> _Tensor:
                return _f_linear(x, self.weight, self.bias)

        def _f_linear(x: _Tensor, weight: _Tensor, bias: _Tensor | None = None) -> _Tensor:
            out = x @ weight.transpose(-2, -1)
            if bias is not None:
                out = out + bias
            return out

        def _tanh(x: _Tensor) -> _Tensor:
            t_val = np.tanh(x.data)
            req = bool(backend._grad_enabled and x.requires_grad)
            out = _Tensor(t_val, requires_grad=req, dtype=x.data.dtype, _children=(x,) if req else ())
            if req:
                def _bw() -> None:
                    if out.grad is None:
                        return
                    x._accum_grad(out.grad.data * (1.0 - t_val * t_val))
                out._backward = _bw
            return out

        class _Generator:
            def __init__(self, device: str = "cpu") -> None:
                self.device = device
                self._rng = np.random.default_rng(0)

            def manual_seed(self, seed: int) -> _Generator:
                self._rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
                return self

        class _NNInit:
            @staticmethod
            def kaiming_uniform_(tensor: _Tensor, a: float = 0.0, generator: _Generator | None = None) -> _Tensor:
                fan_in = int(tensor.shape[1]) if len(tensor.shape) >= 2 else int(tensor.shape[0])
                gain = math.sqrt(2.0 / (1.0 + float(a) * float(a)))
                bound = math.sqrt(3.0) * gain / math.sqrt(max(1, fan_in))
                rng = generator._rng if generator is not None else np.random.default_rng(42)
                vals = rng.uniform(-bound, bound, size=tensor.shape).astype(tensor.data.dtype)
                tensor.data[...] = vals
                return tensor

        class _FNamespace:
            linear = staticmethod(_f_linear)

        class _NNNamespace:
            Module = _Module
            ModuleDict = _ModuleDict
            ModuleList = _ModuleList
            Parameter = _Parameter
            Linear = _Linear
            init = _NNInit

        class _TorchNamespace:
            float32 = np.float32
            float64 = np.float64
            Tensor = _Tensor
            Generator = _Generator

            @staticmethod
            def empty(shape: Sequence[int], device: str = "cpu", dtype: Any = np.float32) -> _Tensor:
                return _Tensor(np.zeros(tuple(shape), dtype=dtype), requires_grad=False, dtype=dtype)

            @staticmethod
            def zeros(shape: Sequence[int], device: str = "cpu", dtype: Any = np.float32) -> _Tensor:
                return _Tensor(np.zeros(tuple(shape), dtype=dtype), requires_grad=False, dtype=dtype)

            @staticmethod
            def tensor(data: Any, dtype: Any = np.float32) -> _Tensor:
                return _Tensor(np.asarray(data, dtype=dtype), requires_grad=False, dtype=dtype)

            @staticmethod
            def tanh(x: _Tensor) -> _Tensor:
                return _tanh(x)

            @staticmethod
            @contextmanager
            def no_grad() -> Iterator[None]:
                prev = backend._grad_enabled
                backend._grad_enabled = False
                try:
                    yield
                finally:
                    backend._grad_enabled = prev

        self.torch = _TorchNamespace
        self.nn = _NNNamespace
        self.F = _FNamespace


class _TorchBackend:
    """Wrapper presenting real PyTorch with the same interface as `_MiniAutogradBackend`."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self.name = "torch"
        self.torch = torch
        self.nn = nn
        self.F = F


def _select_autograd_backend(*, force_numpy_autograd: bool = False) -> Any:
    if not force_numpy_autograd:
        try:
            return _TorchBackend()
        except ImportError:
            pass
    return _MiniAutogradBackend()


# ---------------------------------------------------------------------------
# Functional Core: Synthetic 4-Layer NemotronH Hybrid Model & Contract Audit
# ---------------------------------------------------------------------------


def _extract_real_peft_lora_linear_class(
    *,
    backend: Any,
    trainer_source: str | None = None,
) -> tuple[type[Any] | None, dict[str, Any]]:
    """Extract and compile the REAL `_PEFTLoRALinear` class AST from `routed_skill_trainer.py`."""
    src_path = _THIS_DIR / "routed_skill_trainer.py"
    src_text = src_path.read_text(encoding="utf-8") if trainer_source is None else str(trainer_source)
    tree = ast.parse(src_text, filename=str(src_path))

    class_node: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_PEFTLoRALinear":
            class_node = node
            break

    if class_node is None:
        return None, {"found": False, "has_weight_property_ast": False, "has_bias_property_ast": False}

    def _has_property_method(cls_ast: ast.ClassDef, method_name: str) -> bool:
        for stmt in cls_ast.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == method_name:
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id == "property":
                        return True
        return False

    ast_meta = {
        "found": True,
        "has_weight_property_ast": _has_property_method(class_node, "weight"),
        "has_bias_property_ast": _has_property_method(class_node, "bias"),
    }
    future_import = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations", asname=None)],
        level=0,
    )
    mod_ast = ast.Module(body=[future_import, class_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, Any] = {
        "Any": Any,
        "math": math,
        "torch": backend.torch,
        "nn": backend.nn,
        "F": backend.F,
    }
    exec(compile(mod_ast, filename="routed_skill_trainer.py::_PEFTLoRALinear", mode="exec"), ns)
    return ns["_PEFTLoRALinear"], ast_meta


def _tensor_to_np(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        arr = val.detach()
        if hasattr(arr, "cpu"):
            arr = arr.cpu()
        return np.asarray(arr.float().numpy() if hasattr(arr, "float") else arr.numpy(), dtype=np.float64)
    return np.asarray(val, dtype=np.float64)


def _set_linear_weights_deterministic(linear_mod: Any, rng: np.random.Generator, backend: Any, scale: float = 0.25) -> None:
    w_shape = tuple(linear_mod.weight.shape)
    w_vals = rng.normal(0.0, scale, size=w_shape).astype(np.float32)
    with backend.torch.no_grad():
        linear_mod.weight.copy_(backend.torch.tensor(w_vals, dtype=backend.torch.float32))
        if getattr(linear_mod, "bias", None) is not None:
            b_vals = rng.normal(0.0, scale * 0.5, size=tuple(linear_mod.bias.shape)).astype(np.float32)
            linear_mod.bias.copy_(backend.torch.tensor(b_vals, dtype=backend.torch.float32))


def _build_synthetic_4layer_nemotron_hybrid(backend: Any, *, hidden_dim: int = 8, vocab_dim: int = 6, seed: int = 20270102) -> Any:
    """Build a 4-layer NemotronH hybrid model matching real 52-layer module paths.

    Layers (all valid IDs in `FULL_NEMOTRON_*_LAYERS`):
      - `backbone.layers.0.mixer`: Mamba-2 (`in_proj` skipped; `out_proj` with bias=True read via
        DIRECT `self.out_proj.weight` & `self.out_proj.bias` exactly like HF `NemotronHMamba2Mixer`)
      - `backbone.layers.1.mixer`: MoE (`gate` + `experts.0.{up,down}_proj` skipped;
        `shared_experts.{up,down}_proj` matched)
      - `backbone.layers.2.mixer`: Mamba-2 (`in_proj` skipped; `out_proj` with bias=False read via
        DIRECT `self.out_proj.weight` & `self.out_proj.bias`)
      - `backbone.layers.5.mixer`: Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj` matched)
      - `mtp.layers.0.mixer.out_proj`, `mtp.layers.5.mixer.q_proj`, `lm_head`: decoys (skipped)
    """
    nn = backend.nn
    F = backend.F
    torch = backend.torch
    rng = np.random.default_rng(seed)

    class _Mamba2Mixer(nn.Module):
        def __init__(self, d_model: int, *, out_bias: bool) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=out_bias)
            _set_linear_weights_deterministic(self.in_proj, rng, backend)
            _set_linear_weights_deterministic(self.out_proj, rng, backend)

        def forward(self, x: Any) -> Any:
            h = torch.tanh(self.in_proj(x))
            # Exact HF NemotronHMamba2Mixer contract: direct `.weight` and `.bias` read!
            out = F.linear(h, self.out_proj.weight, self.out_proj.bias)
            return x + out * 0.5

    class _ExpertMLP(nn.Module):
        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=False)
            _set_linear_weights_deterministic(self.up_proj, rng, backend)
            _set_linear_weights_deterministic(self.down_proj, rng, backend)

        def forward(self, x: Any) -> Any:
            return self.down_proj(torch.tanh(self.up_proj(x)))

    class _MoEMixer(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.gate = nn.Linear(d_model, 2, bias=False)
            self.experts = nn.ModuleList([_ExpertMLP(d_model, d_model + 4)])
            self.shared_experts = _ExpertMLP(d_model, d_model + 4)
            _set_linear_weights_deterministic(self.gate, rng, backend)

        def forward(self, x: Any) -> Any:
            gate_w = 0.5 + torch.tanh(self.gate(x)[..., :1]) * 0.1
            routed = self.experts[0](x) * gate_w
            shared = self.shared_experts(x)
            return x + routed * 0.25 + shared * 0.5

    class _AttentionMixer(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.d_model = d_model
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                _set_linear_weights_deterministic(proj, rng, backend)

        def forward(self, x: Any) -> Any:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            t_len = max(1, int(x.shape[1]))
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.d_model)))
            attn_w = (1.0 + torch.tanh(scores) * 0.5) * (1.0 / float(t_len))
            ctx = attn_w @ v
            return x + self.o_proj(ctx) * 0.5

    class _DecoderBlock(nn.Module):
        def __init__(self, mixer: Any) -> None:
            super().__init__()
            self.mixer = mixer

        def forward(self, x: Any) -> Any:
            return self.mixer(x)

    class _Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict(
                {
                    "0": _DecoderBlock(_Mamba2Mixer(hidden_dim, out_bias=True)),
                    "1": _DecoderBlock(_MoEMixer(hidden_dim)),
                    "2": _DecoderBlock(_Mamba2Mixer(hidden_dim, out_bias=False)),
                    "5": _DecoderBlock(_AttentionMixer(hidden_dim)),
                }
            )
            self._order = ("0", "1", "2", "5")

        def forward(self, x: Any) -> Any:
            h = x
            for lid in self._order:
                h = self.layers[lid](h)
            return h

    class _MTPDecoy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict(
                {
                    "0": _DecoderBlock(_Mamba2Mixer(hidden_dim, out_bias=False)),
                    "5": _DecoderBlock(_AttentionMixer(hidden_dim)),
                }
            )

    class _SyntheticNemotronH(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _Backbone()
            self.mtp = _MTPDecoy()
            self.lm_head = nn.Linear(hidden_dim, vocab_dim, bias=False)
            _set_linear_weights_deterministic(self.lm_head, rng, backend)

        def forward(self, x: Any) -> Any:
            return self.lm_head(self.backbone(x))

    return _SyntheticNemotronH()


def audit_nemotron_mamba_lora_wrapper_contract(
    *,
    trainer_source: str | None = None,
    wrapper_cls: type[Any] | None = None,
    force_numpy_autograd: bool = False,
    rank: int = 2,
    lora_alpha: float = 4.0,
) -> dict[str, Any]:
    """Audit real `routed_skill_trainer.py` NemotronH Mamba/MoE/Attn LoRA wrapper contract.

    Verifies against a synthetic 4-layer Nemotron hybrid model:
      (a) Exact target matching via `resolve_locked_peft_targets(..., MODEL_ARCH_NEMOTRON_FULL)`
          and `target_modules_for_arch(MODEL_ARCH_NEMOTRON_FULL)` (skipping `in_proj`,
          `.experts.`, `mtp.`, `lm_head`).
      (b) Exact Step-0 parity (`lora_enabled=False` vs `lora_b == 0` -> `max_abs_diff == 0.0`).
      (c) Exact effective weight `base.weight + (lora_b @ lora_a) * alpha_scale`, `.bias`
          forwarding, AND central finite-difference numerical gradient verification proving
          exact non-zero gradients flow into BOTH `lora_a` and `lora_b` through direct
          `out_proj.weight` reads (as used by HF `NemotronHMamba2Mixer.forward`).
    """
    backend = _select_autograd_backend(force_numpy_autograd=force_numpy_autograd)
    torch = backend.torch
    error_codes: list[str] = []
    details: list[str] = []
    checks: dict[str, bool] = {
        "target_matching": False,
        "wrapper_properties": False,
        "step0_parity": False,
        "effective_weight": False,
        "mamba_weight_grad_check": False,
        "finite_diff_grad_match": False,
    }

    if wrapper_cls is None:
        extracted_cls, ast_meta = _extract_real_peft_lora_linear_class(
            backend=backend, trainer_source=trainer_source
        )
        if extracted_cls is None:
            error_codes.append("E_WRAPPER_CLASS_MISSING")
            details.append("Could not find `class _PEFTLoRALinear` in routed_skill_trainer.py")
            return {
                "verdict": PreflightVerdict.FAIL_CONTRACT_DEFECT.value,
                "passed": False,
                "backend": backend.name,
                "model_arch": rst.MODEL_ARCH_NEMOTRON_FULL,
                "matched_modules": [],
                "skipped_decoy_modules": [],
                "step0_max_abs_diff": None,
                "effective_weight_max_abs_diff": None,
                "mamba_lora_a_grad_norm": 0.0,
                "mamba_lora_b_grad_norm": 0.0,
                "finite_diff_max_rel_err": None,
                "finite_diff_max_abs_err": None,
                "ast_meta": ast_meta,
                "checks": checks,
                "error_codes": error_codes,
                "details": details,
            }
        peft_cls = extracted_cls
    else:
        peft_cls = wrapper_cls
        ast_meta = {"found": True, "injected_wrapper_cls": True}

    model = _build_synthetic_4layer_nemotron_hybrid(backend)
    for _name, param in model.named_parameters():
        param.requires_grad = False

    # (a) Exact target matching against REAL routed_skill_trainer functions
    all_param_names = [n for n, _ in model.named_parameters()]
    matched = rst.resolve_locked_peft_targets(
        all_param_names,
        shared_experts_only=False,
        model_arch=rst.MODEL_ARCH_NEMOTRON_FULL,
    )
    expected_matched = sorted(
        [
            "backbone.layers.0.mixer.out_proj",
            "backbone.layers.1.mixer.shared_experts.down_proj",
            "backbone.layers.1.mixer.shared_experts.up_proj",
            "backbone.layers.2.mixer.out_proj",
            "backbone.layers.5.mixer.k_proj",
            "backbone.layers.5.mixer.o_proj",
            "backbone.layers.5.mixer.q_proj",
            "backbone.layers.5.mixer.v_proj",
        ]
    )
    expected_target_leafs = set(rst.target_modules_for_arch(rst.MODEL_ARCH_NEMOTRON_FULL))
    matched_leafs = {m.rsplit(".", 1)[-1] for m in matched}
    forbidden_hits = [
        m for m in matched if ("in_proj" in m or ".experts." in m or m.startswith("mtp.") or m == "lm_head")
    ]
    skipped_decoys = sorted(
        {
            p[: -len(".weight")]
            for p in all_param_names
            if p.endswith(".weight") and p[: -len(".weight")] not in set(matched)
        }
    )

    if matched == expected_matched and matched_leafs == expected_target_leafs and not forbidden_hits:
        checks["target_matching"] = True
    else:
        error_codes.append("E_TARGET_MATCHING_MISMATCH")
        details.append(
            f"matched={matched} expected={expected_matched} forbidden_hits={forbidden_hits} "
            f"leafs={sorted(matched_leafs)} expected_leafs={sorted(expected_target_leafs)}"
        )

    # Install REAL _PEFTLoRALinear wrappers on matched modules
    alpha_scale = float(lora_alpha) / float(max(1, int(rank)))
    wrappers: dict[str, Any] = {}
    for mod_name in matched:
        parts = mod_name.rsplit(".", 1)
        parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
        attr = parts[-1]
        base_mod = getattr(parent, attr)
        wr = peft_cls(base_mod, int(rank), alpha_scale)
        setattr(parent, attr, wr)
        wrappers[mod_name] = wr

    mamba_mod_names = ("backbone.layers.0.mixer.out_proj", "backbone.layers.2.mixer.out_proj")

    # Verify `.weight` and `.bias` properties exist and forward base bias cleanly
    props_ok = True
    for mod_name, wr in wrappers.items():
        if not hasattr(wr, "weight"):
            props_ok = False
            error_codes.append("E_WRAPPER_MISSING_WEIGHT_PROPERTY")
            details.append(f"Wrapper for {mod_name} is missing `.weight` property")
            break
        if not hasattr(wr, "bias"):
            props_ok = False
            error_codes.append("E_WRAPPER_MISSING_BIAS_PROPERTY")
            details.append(f"Wrapper for {mod_name} is missing `.bias` property")
            break
    if props_ok:
        b0 = wrappers["backbone.layers.0.mixer.out_proj"].bias
        b2 = wrappers["backbone.layers.2.mixer.out_proj"].bias
        if b0 is None or b2 is not None:
            props_ok = False
            error_codes.append("E_WRAPPER_BIAS_FORWARDING_DEFECT")
            details.append(f"Expected layer-0 bias non-None and layer-2 bias None, got {type(b0)} / {type(b2)}")
    checks["wrapper_properties"] = props_ok

    def _finish_early(step0_diff: float | None = None, eff_w_diff: float | None = None) -> dict[str, Any]:
        return {
            "verdict": PreflightVerdict.FAIL_CONTRACT_DEFECT.value,
            "passed": False,
            "backend": backend.name,
            "model_arch": rst.MODEL_ARCH_NEMOTRON_FULL,
            "matched_modules": matched,
            "skipped_decoy_modules": skipped_decoys,
            "step0_max_abs_diff": step0_diff,
            "effective_weight_max_abs_diff": eff_w_diff,
            "mamba_lora_a_grad_norm": 0.0,
            "mamba_lora_b_grad_norm": 0.0,
            "finite_diff_max_rel_err": None,
            "finite_diff_max_abs_err": None,
            "ast_meta": ast_meta,
            "checks": checks,
            "error_codes": sorted(set(error_codes)),
            "details": details,
        }

    if not props_ok:
        return _finish_early()

    # Deterministic input & target tensors
    rng_io = np.random.default_rng(777)
    x_in = torch.tensor(rng_io.normal(0.0, 0.6, size=(2, 3, 8)).astype(np.float32), dtype=torch.float32)
    y_tgt = torch.tensor(rng_io.normal(0.0, 0.5, size=(2, 3, 6)).astype(np.float32), dtype=torch.float32)

    # (b) Exact Step-0 parity: lora_enabled=False vs lora_enabled=True with lora_b == 0 -> exact 0.0
    try:
        with torch.no_grad():
            for wr in wrappers.values():
                wr.lora_enabled = False
            out_disabled = _tensor_to_np(model(x_in))
            for wr in wrappers.values():
                wr.lora_enabled = True
            out_step0 = _tensor_to_np(model(x_in))
        step0_diff = float(np.max(np.abs(out_step0 - out_disabled)))
    except Exception as exc:  # noqa: BLE001
        error_codes.append("E_STEP0_FORWARD_FAILED")
        details.append(f"Step-0 forward raised {type(exc).__name__}: {exc}")
        return _finish_early()

    # Populate deterministic non-zero lora_a & lora_b on all wrapped modules
    rng_lora = np.random.default_rng(2027)
    with torch.no_grad():
        for wr in wrappers.values():
            a_vals = rng_lora.normal(0.0, 0.35, size=tuple(wr.lora_a.shape)).astype(np.float32)
            b_vals = rng_lora.normal(0.0, 0.35, size=tuple(wr.lora_b.shape)).astype(np.float32)
            wr.lora_a.copy_(torch.tensor(a_vals, dtype=torch.float32))
            wr.lora_b.copy_(torch.tensor(b_vals, dtype=torch.float32))
        # Verify lora_enabled=False still yields exact 0.0 diff even when lora_b != 0
        for wr in wrappers.values():
            wr.lora_enabled = False
        out_disabled_nonzero = _tensor_to_np(model(x_in))
        disabled_diff = float(np.max(np.abs(out_disabled_nonzero - out_disabled)))
        for wr in wrappers.values():
            wr.lora_enabled = True

    step0_max_diff = max(step0_diff, disabled_diff)
    if step0_max_diff == 0.0:
        checks["step0_parity"] = True
    else:
        error_codes.append("E_STEP0_PARITY_VIOLATION")
        details.append(f"Expected exact 0.0 Step-0/disabled diff, got {step0_max_diff:.6e}")

    # (c.1) Exact effective weight formula: base.weight + (lora_b @ lora_a) * alpha_scale
    eff_weight_diffs: list[float] = []
    weight_ignores_lora = False
    for mod_name, wr in wrappers.items():
        wr.lora_enabled = False
        w_off = _tensor_to_np(wr.weight)
        w_base = _tensor_to_np(wr.base.weight)
        off_diff = float(np.max(np.abs(w_off - w_base)))
        if off_diff != 0.0:
            error_codes.append("E_WEIGHT_PROPERTY_DISABLED_MISMATCH")
            details.append(f"{mod_name}: lora_enabled=False weight diff={off_diff:.6e}")

        wr.lora_enabled = True
        w_on = _tensor_to_np(wr.weight)
        a_np = _tensor_to_np(wr.lora_a)
        b_np = _tensor_to_np(wr.lora_b)
        expected_delta = (b_np @ a_np) * alpha_scale
        expected_w = w_base + expected_delta
        eff_diff = float(np.max(np.abs(w_on - expected_w)))
        delta_applied = float(np.max(np.abs(w_on - w_base)))
        delta_expected_norm = float(np.max(np.abs(expected_delta)))
        eff_weight_diffs.append(eff_diff)
        if delta_expected_norm > 1e-4 and delta_applied <= 1e-7:
            weight_ignores_lora = True
            details.append(f"{mod_name}: `.weight` ignores LoRA delta (applied={delta_applied:.3e})")

    max_eff_w_diff = max(eff_weight_diffs) if eff_weight_diffs else 0.0
    if weight_ignores_lora:
        error_codes.append("E_WEIGHT_PROPERTY_IGNORES_LORA")
    elif max_eff_w_diff <= 1e-5 and "E_WEIGHT_PROPERTY_DISABLED_MISMATCH" not in error_codes:
        checks["effective_weight"] = True
    else:
        error_codes.append("E_EFFECTIVE_WEIGHT_MISMATCH")
        details.append(f"Effective weight max_abs_diff={max_eff_w_diff:.6e} > 1e-5")

    # (c.2) Forward + backward autograd through direct Mamba `out_proj.weight` reads
    def _clear_grads() -> None:
        for wr in wrappers.values():
            wr.lora_a.grad = None
            wr.lora_b.grad = None

    def _compute_loss() -> Any:
        out = model(x_in)
        diff = out - y_tgt
        return (diff * diff).mean() * 0.5

    _clear_grads()
    loss = _compute_loss()
    loss.backward()

    mamba_a_norms: list[float] = []
    mamba_b_norms: list[float] = []
    grad_ok = True
    for mod_name in matched:
        wr = wrappers[mod_name]
        ga = wr.lora_a.grad
        gb = wr.lora_b.grad
        if ga is None or gb is None:
            grad_ok = False
            error_codes.append("E_MAMBA_DIRECT_WEIGHT_GRAD_DEFECT")
            details.append(f"{mod_name}: missing gradient (lora_a.grad={ga is not None}, lora_b.grad={gb is not None})")
            continue
        ga_np = _tensor_to_np(ga)
        gb_np = _tensor_to_np(gb)
        na = float(np.linalg.norm(ga_np))
        nb = float(np.linalg.norm(gb_np))
        if mod_name in mamba_mod_names:
            mamba_a_norms.append(na)
            mamba_b_norms.append(nb)
        if not (math.isfinite(na) and math.isfinite(nb) and na > 1e-6 and nb > 1e-6):
            grad_ok = False
            error_codes.append("E_MAMBA_DIRECT_WEIGHT_GRAD_DEFECT")
            details.append(f"{mod_name}: degenerate grad norms lora_a={na:.3e} lora_b={nb:.3e}")
    checks["mamba_weight_grad_check"] = grad_ok

    # (c.3) Central finite-difference numerical gradient verification on Mamba `out_proj` lora_a & lora_b
    eps = 2e-3
    max_rel_err = 0.0
    max_abs_err = 0.0
    fd_checked = 0
    if grad_ok:
        saved_grads = {
            m: (_tensor_to_np(wrappers[m].lora_a.grad).copy(), _tensor_to_np(wrappers[m].lora_b.grad).copy())
            for m in mamba_mod_names
        }
        with torch.no_grad():
            for mod_name in mamba_mod_names:
                wr = wrappers[mod_name]
                ga_saved, gb_saved = saved_grads[mod_name]
                for pname, param, anal_grad in (
                    ("lora_a", wr.lora_a, ga_saved),
                    ("lora_b", wr.lora_b, gb_saved),
                ):
                    rows_p, cols_p = int(param.shape[0]), int(param.shape[1])
                    probe_coords = [
                        (0, 0),
                        (rows_p - 1, cols_p - 1),
                        (rows_p // 2, cols_p // 2),
                    ]
                    seen_coords: set[tuple[int, int]] = set()
                    for r_i, c_i in probe_coords:
                        if (r_i, c_i) in seen_coords:
                            continue
                        seen_coords.add((r_i, c_i))
                        base_arr = _tensor_to_np(param).astype(np.float32)
                        orig_val = float(base_arr[r_i, c_i])

                        plus_arr = base_arr.copy()
                        plus_arr[r_i, c_i] = np.float32(orig_val + eps)
                        param.copy_(torch.tensor(plus_arr, dtype=torch.float32))
                        l_plus = float(_compute_loss().item())

                        minus_arr = base_arr.copy()
                        minus_arr[r_i, c_i] = np.float32(orig_val - eps)
                        param.copy_(torch.tensor(minus_arr, dtype=torch.float32))
                        l_minus = float(_compute_loss().item())

                        param.copy_(torch.tensor(base_arr, dtype=torch.float32))

                        num_grad = (l_plus - l_minus) / (2.0 * eps)
                        ana_grad = float(anal_grad[r_i, c_i])
                        abs_err = abs(num_grad - ana_grad)
                        denom = max(1e-4, abs(num_grad), abs(ana_grad))
                        rel_err = abs_err / denom
                        max_abs_err = max(max_abs_err, abs_err)
                        max_rel_err = max(max_rel_err, rel_err)
                        fd_checked += 1
                        if abs_err > 5e-4 and rel_err > 2.5e-2:
                            details.append(
                                f"{mod_name}.{pname}[{r_i},{c_i}]: autograd={ana_grad:.6e} "
                                f"fd={num_grad:.6e} rel_err={rel_err:.4e}"
                            )
        if fd_checked > 0 and max_rel_err <= 2.5e-2:
            checks["finite_diff_grad_match"] = True
        else:
            error_codes.append("E_FINITE_DIFF_GRAD_MISMATCH")

    all_passed = all(checks.values()) and not error_codes
    verdict = PreflightVerdict.PASS if all_passed else PreflightVerdict.FAIL_CONTRACT_DEFECT
    return {
        "verdict": verdict.value,
        "passed": all_passed,
        "backend": backend.name,
        "model_arch": rst.MODEL_ARCH_NEMOTRON_FULL,
        "matched_modules": matched,
        "skipped_decoy_modules": skipped_decoys,
        "step0_max_abs_diff": round(step0_max_diff, 10),
        "effective_weight_max_abs_diff": round(max_eff_w_diff, 10),
        "mamba_lora_a_grad_norm": round(min(mamba_a_norms), 8) if mamba_a_norms else 0.0,
        "mamba_lora_b_grad_norm": round(min(mamba_b_norms), 8) if mamba_b_norms else 0.0,
        "finite_diff_max_rel_err": round(max_rel_err, 8) if fd_checked > 0 else None,
        "finite_diff_max_abs_err": round(max_abs_err, 8) if fd_checked > 0 else None,
        "finite_diff_coords_checked": fd_checked,
        "ast_meta": ast_meta,
        "checks": checks,
        "error_codes": sorted(set(error_codes)),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Imperative Shell: Spark-2 1-Step Measured Timing & VRAM Preflight Entrypoint
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o644)
    except OSError:
        pass
    os.replace(tmp, path)


def _measure_ref_pass_and_prime_cache(
    session: Any,
    preflight_rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> float:
    """Measure per-row reference logprob forward latency and warm `session.ref_cache`."""
    torch = session._torch
    model_arch = str(manifest.get("model_arch", rst.MODEL_ARCH_NEMOTRON))
    max_seq_len = int(manifest.get("max_seq_len", 4096))
    fail_on_truncate = bool(manifest.get("fail_on_truncate", True))
    default_sys = str(manifest.get("system_prompt", ""))
    use_chat_template = bool(manifest.get("use_chat_template", model_arch == rst.MODEL_ARCH_QWEN4))

    session.model.eval()
    timings: list[float] = []
    for rec in preflight_rows:
        row_sys = rst._resolve_row_system_prompt(rec, default_sys)
        p_text = str(rec.get("prompt", ""))
        c_text = str(rec.get("completion", ""))
        cache_key = hashlib.sha256(
            f"base\0{row_sys}\0{int(use_chat_template)}\0{max_seq_len}\0{p_text}\0{c_text}".encode("utf-8")
        ).hexdigest()
        full_ids_cpu, p_len = rst.tokenize_training_pair(
            session.tokenizer,
            p_text,
            c_text,
            max_seq_len=max_seq_len,
            model_arch=model_arch,
            system_prompt=row_sys,
            use_chat_template=use_chat_template,
        )
        if full_ids_cpu.shape[1] >= max_seq_len:
            if fail_on_truncate:
                raise rst.RoutedSkillTrainError(
                    "VOID_TRAJ_TRUNCATED",
                    f"Preflight row length {int(full_ids_cpu.shape[1])} >= max_seq_len={max_seq_len}",
                )
            continue

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            session._set_lora_enabled(False)
            dev_ids = full_ids_cpu.to(session.model.device)
            lp_ref_dev = session._seq_logprobs(dev_ids, p_len)
            lp_ref = lp_ref_dev.cpu()
            del lp_ref_dev, dev_ids
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        timings.append(time.perf_counter() - t0)
        if lp_ref.numel() > 0:
            session.ref_cache[cache_key] = (full_ids_cpu, p_len, lp_ref)

    if not timings:
        raise TrainerPreflightError("E_PREFLIGHT_NO_REF_ROWS", "0 valid preflight rows survived ref pass")
    return sum(timings) / float(len(timings))


def run_preflight_1step_for_manifest(
    manifest_path: str | Path,
    out_receipt_path: str | Path,
    *,
    node6_timeout_secs: float = 6000.0,
    dev_cap_secs: float = 7200.0,
    node5_est_secs: float = 850.0,
    max_vram_gb: float = 110.0,
    safety_margin: float = 0.90,
    orpo_step_overhead_factor: float = 0.65,
    surgery_sweep_secs: float | None = None,
    session_factory: Callable[..., Any] | None = None,
) -> int:
    """Spark-2 container 1-step measured timing/VRAM preflight gate.

    Returns exit code `0` strictly on `PreflightVerdict.PASS`, or `2` fail-closed on any
    timeout risk, VRAM risk, contract defect, or runtime exception.
    """
    mpath = Path(manifest_path)
    out_path = Path(out_receipt_path)

    # Gate 1: Fast (<50ms) 4-layer NemotronH wrapper contract audit BEFORE loading 30B weights
    contract_audit = audit_nemotron_mamba_lora_wrapper_contract()
    if not contract_audit.get("passed", False):
        receipt = {
            "schema": SCHEMA_PREFLIGHT_RECEIPT,
            "verdict": PreflightVerdict.FAIL_CONTRACT_DEFECT.value,
            "manifest_path": str(mpath),
            "wrapper_contract_audit": contract_audit,
            "error_codes": list(contract_audit.get("error_codes") or ["E_WRAPPER_CONTRACT_FAILED"]),
        }
        _atomic_write_json(out_path, receipt)
        return 2

    try:
        source_manifest = json.loads(mpath.read_text(encoding="utf-8"))
        workload = summarize_manifest_workload(source_manifest, base_dir=mpath.parent)
        grad_accum = max(1, int(source_manifest.get("grad_accum", 2)))
        preflight_rows = select_longest_preflight_rows(
            workload["sft_jsonl_paths"],
            n_rows=max(2, grad_accum),
        )

        with tempfile.TemporaryDirectory(prefix="trainer_preflight_1step_") as tmp_dir:
            preflight_manifest = build_1step_preflight_manifest(
                source_manifest,
                preflight_rows,
                work_dir=Path(tmp_dir),
            )
            mk_session = rst._ResidentTrainerSession if session_factory is None else session_factory
            session = mk_session(
                base_model_dir=Path(preflight_manifest["base_model_dir"]),
                model_arch=str(preflight_manifest.get("model_arch", rst.MODEL_ARCH_NEMOTRON)),
                rank=int(preflight_manifest.get("lora_rank", 16)),
                lora_alpha=float(preflight_manifest.get("lora_alpha", 32.0)),
                shared_only=bool(preflight_manifest.get("shared_experts_only", False)),
            )
            load_secs = float(session.load_secs)
            ref_pass_secs = _measure_ref_pass_and_prime_cache(session, preflight_rows, preflight_manifest)

            train_rcpt = session.run_manifest(preflight_manifest, include_load_secs=False)
            job_rcpts = list(train_rcpt.get("jobs") or [])
            if not job_rcpts or bool(job_rcpts[0].get("skipped", False)) or int(job_rcpts[0].get("executed_steps", 0)) < 1:
                raise TrainerPreflightError(
                    "E_PREFLIGHT_ZERO_STEPS",
                    f"1-step preflight executed 0 steps: {job_rcpts}",
                )
            jr0 = job_rcpts[0]
            raw_step_secs = float(jr0["elapsed_secs"])
            orpo_pairs_used = int(jr0.get("orpo_pairs_used", 0))
            orpo_frac = min(1.0, float(orpo_pairs_used) / float(grad_accum)) if orpo_pairs_used > 0 else 0.0
            measured_step_secs = raw_step_secs / (1.0 + orpo_frac * float(orpo_step_overhead_factor))

            torch_mod = getattr(session, "_torch", None)
            if torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                peak_vram_gb = float(torch_mod.cuda.max_memory_allocated()) / (1024.0**3)
            else:
                peak_vram_gb = float(jr0.get("peak_vram_gb", 0.0))

        eff_surgery_secs = (
            float(surgery_sweep_secs)
            if surgery_sweep_secs is not None
            else (120.0 if int(workload["surgery_job_count"]) > 0 else 0.0)
        )
        budget = project_training_budget(
            load_secs=load_secs,
            ref_pass_secs=ref_pass_secs,
            measured_step_secs=measured_step_secs,
            n_unique_ref_rows=int(workload["n_unique_ref_rows"]),
            total_steps=int(workload["total_steps"]),
            orpo_active_steps=int(workload["orpo_active_steps"]),
            orpo_step_overhead_factor=orpo_step_overhead_factor,
            surgery_sweep_secs=eff_surgery_secs,
            node6_timeout_secs=node6_timeout_secs,
            dev_cap_secs=dev_cap_secs,
            node5_est_secs=node5_est_secs,
            peak_vram_gb=peak_vram_gb,
            max_vram_gb=max_vram_gb,
            safety_margin=safety_margin,
        )
        receipt = {
            "schema": SCHEMA_PREFLIGHT_RECEIPT,
            "verdict": budget["verdict"],
            "manifest_path": str(mpath),
            "wrapper_contract_audit": contract_audit,
            "workload": workload,
            "measured": {
                "load_secs": round(load_secs, 3),
                "ref_pass_secs": round(ref_pass_secs, 3),
                "raw_step_secs": round(raw_step_secs, 3),
                "measured_step_secs": round(measured_step_secs, 3),
                "orpo_pairs_used": orpo_pairs_used,
                "peak_vram_gb": round(peak_vram_gb, 3),
                "step0_max_lp_diff": float(train_rcpt.get("step0_max_lp_diff", 0.0)),
                "preflight_rows_count": len(preflight_rows),
            },
            "budget": budget,
            "error_codes": list(budget["error_codes"]),
        }
        _atomic_write_json(out_path, receipt)
        return 0 if budget["verdict"] == PreflightVerdict.PASS.value else 2

    except Exception as exc:  # noqa: BLE001
        exc_msg = str(exc)
        is_oom = "out of memory" in exc_msg.lower() or "cuda" in type(exc).__name__.lower() and "oom" in exc_msg.lower()
        verdict = PreflightVerdict.FAIL_VRAM_RISK if is_oom else PreflightVerdict.FAIL_CONTRACT_DEFECT
        err_code = "E_CUDA_OOM" if is_oom else getattr(exc, "code", f"E_{type(exc).__name__}")
        receipt = {
            "schema": SCHEMA_PREFLIGHT_RECEIPT,
            "verdict": verdict.value,
            "manifest_path": str(mpath),
            "wrapper_contract_audit": contract_audit,
            "error_codes": [str(err_code)],
            "error_type": type(exc).__name__,
            "error_message": exc_msg,
        }
        _atomic_write_json(out_path, receipt)
        return 2


# ---------------------------------------------------------------------------
# Thin CLI Interface
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shift-Left Trainer Preflight: NemotronH Wrapper Contract & 1-Step Budget Gate"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_budget = sub.add_parser("check-budget", help="Run pure-core timing & VRAM budget projection")
    p_budget.add_argument("--load-secs", type=float, required=True)
    p_budget.add_argument("--ref-pass-secs", type=float, required=True)
    p_budget.add_argument("--measured-step-secs", type=float, required=True)
    p_budget.add_argument("--n-unique-ref-rows", type=int, required=True)
    p_budget.add_argument("--total-steps", type=int, required=True)
    p_budget.add_argument("--orpo-active-steps", type=int, required=True)
    p_budget.add_argument("--orpo-step-overhead-factor", type=float, default=0.65)
    p_budget.add_argument("--surgery-sweep-secs", type=float, default=120.0)
    p_budget.add_argument("--node6-timeout-secs", type=float, default=6000.0)
    p_budget.add_argument("--dev-cap-secs", type=float, default=7200.0)
    p_budget.add_argument("--node5-est-secs", type=float, default=850.0)
    p_budget.add_argument("--peak-vram-gb", type=float, default=0.0)
    p_budget.add_argument("--max-vram-gb", type=float, default=110.0)
    p_budget.add_argument("--safety-margin", type=float, default=0.90)
    p_budget.add_argument("--out", default="", help="Optional JSON receipt output path")

    p_wrap = sub.add_parser(
        "verify-wrapper-contract",
        help="Verify real routed_skill_trainer.py NemotronH Mamba/MoE/Attn LoRA wrapper contract",
    )
    p_wrap.add_argument("--force-numpy-autograd", action="store_true")
    p_wrap.add_argument("--out", default="", help="Optional JSON receipt output path")

    p_1step = sub.add_parser(
        "preflight-1step",
        help="Run Spark-2 1-step measured timing/VRAM preflight on a training manifest",
    )
    p_1step.add_argument("--manifest", required=True, help="Source multi-job training manifest JSON")
    p_1step.add_argument("--out", required=True, help="Output preflight receipt JSON path")
    p_1step.add_argument("--node6-timeout-secs", type=float, default=6000.0)
    p_1step.add_argument("--dev-cap-secs", type=float, default=7200.0)
    p_1step.add_argument("--node5-est-secs", type=float, default=850.0)
    p_1step.add_argument("--max-vram-gb", type=float, default=110.0)
    p_1step.add_argument("--safety-margin", type=float, default=0.90)
    p_1step.add_argument("--orpo-step-overhead-factor", type=float, default=0.65)
    p_1step.add_argument("--surgery-sweep-secs", type=float, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "check-budget":
        try:
            res = project_training_budget(
                load_secs=args.load_secs,
                ref_pass_secs=args.ref_pass_secs,
                measured_step_secs=args.measured_step_secs,
                n_unique_ref_rows=args.n_unique_ref_rows,
                total_steps=args.total_steps,
                orpo_active_steps=args.orpo_active_steps,
                orpo_step_overhead_factor=args.orpo_step_overhead_factor,
                surgery_sweep_secs=args.surgery_sweep_secs,
                node6_timeout_secs=args.node6_timeout_secs,
                dev_cap_secs=args.dev_cap_secs,
                node5_est_secs=args.node5_est_secs,
                peak_vram_gb=args.peak_vram_gb,
                max_vram_gb=args.max_vram_gb,
                safety_margin=args.safety_margin,
            )
        except TrainerPreflightError as exc:
            res = {
                "verdict": PreflightVerdict.FAIL_CONTRACT_DEFECT.value,
                "error_codes": [exc.code],
                "error_message": exc.message,
            }
        if args.out:
            _atomic_write_json(Path(args.out), res)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("verdict") == PreflightVerdict.PASS.value else 2

    if args.command == "verify-wrapper-contract":
        res = audit_nemotron_mamba_lora_wrapper_contract(
            force_numpy_autograd=bool(args.force_numpy_autograd),
        )
        if args.out:
            _atomic_write_json(Path(args.out), res)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("verdict") == PreflightVerdict.PASS.value else 2

    if args.command == "preflight-1step":
        rc = run_preflight_1step_for_manifest(
            args.manifest,
            args.out,
            node6_timeout_secs=args.node6_timeout_secs,
            dev_cap_secs=args.dev_cap_secs,
            node5_est_secs=args.node5_est_secs,
            max_vram_gb=args.max_vram_gb,
            safety_margin=args.safety_margin,
            orpo_step_overhead_factor=args.orpo_step_overhead_factor,
            surgery_sweep_secs=args.surgery_sweep_secs,
        )
        out_p = Path(args.out)
        if out_p.is_file():
            print(out_p.read_text(encoding="utf-8").strip())
        return rc

    raise TrainerPreflightError("E_UNKNOWN_COMMAND", f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
