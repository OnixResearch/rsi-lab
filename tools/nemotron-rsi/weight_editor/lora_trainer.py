"""Surgical GPU LoRA trainer + P_null/WiSE-FT BF16 clone compiler for Nemotron-3.5-Lightning.

Designed to run inside the vLLM/PyTorch Docker container on ``gb10-node-1`` / ``gb10-node-2``
(DGX GB10 unified memory) while remaining safely importable on CPU hosts without PyTorch
for plan verification, completion-mask testing, and schedule validation.

End-to-end execution flow:
1. Strictly validate ``EditPlan v1`` (rejecting any frozen tensor or unsafe cap).
2. Verify ``dataset_sha256`` and ``anchor_set_sha256`` against on-disk JSONL files.
3. Load ``NemotronHForCausalLM`` in BF16 with all base weights frozen and attach
   ``SurgicalLoRALinear`` adapters strictly to the authorized target modules
   (``q/k/v/o_proj``, ``mamba.out_proj/in_proj``, ``shared_experts``, and explicit
   ``experts.{id}``).
4. Capture pre-edit anchor input activations via streaming ``float64`` Gram matrices
   ``G = X^T X`` (``O(d_in^2)`` memory per target layer) for ``P_null``.
5. Train LoRA adapters with completion-only cross-entropy loss (e.g. verified
   ``noble-ssa/0`` synthesis trajectories) and cosine LR schedule with warmup.
6. Extract exact ``ΔW = (alpha / r) * (B @ A)`` in ``float64``, release the 66 GB
   model from GPU memory, apply ``P_null`` + WiSE-FT ``merge_scale`` BF16 merging,
   and materialize a zero-copy hardlinked clone via ``clone_manager.apply_shard_edits``
   ready for instant vLLM reload!
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CPU host without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from .clone_manager import apply_shard_edits, load_checkpoint_weight_map, sha256_file
    from .edit_plan import EditPlan, EditPlanValidationError, validate_edit_plan, validate_tensor_name_allowed
    from .pnull_wiseft import (
        MergeStats,
        build_pca_basis_from_gram,
        summarize_and_check_budgets,
        wiseft_merge_bf16,
    )
except ImportError:
    from clone_manager import apply_shard_edits, load_checkpoint_weight_map, sha256_file  # type: ignore[no-redef]
    from edit_plan import (  # type: ignore[no-redef]
        EditPlan,
        EditPlanValidationError,
        validate_edit_plan,
        validate_tensor_name_allowed,
    )
    from pnull_wiseft import (  # type: ignore[no-redef]
        MergeStats,
        build_pca_basis_from_gram,
        summarize_and_check_budgets,
        wiseft_merge_bf16,
    )


IGNORE_INDEX = -100


class TrainerError(RuntimeError):
    """Structured trainer failure carrying an exact error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass
class TrainConfig:
    """Hyperparameters and runtime guards for surgical GPU LoRA training."""

    epochs: int = 3
    max_steps: int | None = None
    exact_steps: int | None = None
    forbid_train_truncation: bool = False
    learning_rate: float = 2e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    max_seq_len: int = 2048
    anchor_max_seq_len: int = 512
    max_anchor_samples: int = 72
    seed: int = 42
    max_gpu_seconds: float = 1800.0
    gradient_checkpointing: bool = True
    verify_file_hashes: bool = True
    save_delta_bundle: Path | None = None
    from_delta_bundle: Path | None = None
    gram_cache_path: Path | None = None
    require_gram_cache_hit: bool = False


# ---------------------------------------------------------------------------
# Pure-Python helpers (fully unit-testable on CPU without PyTorch)
# ---------------------------------------------------------------------------

GRAM_CACHE_SCHEMA_VERSION = "pnull_gram_cache.v1"


def build_gram_cache_key_dict(
    *,
    parent_content_sha256: str,
    anchor_set_sha256: str,
    target_names: Sequence[str],
    max_anchor_samples: int,
    anchor_max_seq_len: int,
    tokenizer_chat_template_sha256: str,
) -> dict[str, Any]:
    """Build deterministic content-bound cache key for float64 P_null Gram matrices."""
    return {
        "schema_version": GRAM_CACHE_SCHEMA_VERSION,
        "parent_content_sha256": str(parent_content_sha256),
        "anchor_set_sha256": str(anchor_set_sha256),
        "target_names": sorted(str(t) for t in target_names),
        "max_anchor_samples": int(max_anchor_samples),
        "anchor_max_seq_len": int(anchor_max_seq_len),
        "tokenizer_chat_template_sha256": str(tokenizer_chat_template_sha256),
    }


def gram_cache_key_sha256(key_dict: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(key_dict, sort_keys=True).encode("utf-8")).hexdigest()


def validate_gram_cache_files(
    cache_pt_path: Path,
    expected_key: Mapping[str, Any],
    *,
    require_hit: bool,
) -> tuple[bool, Path]:
    """Fail-closed validation of tensor-only `.pt` + `.meta.json` P_null Gram cache."""
    meta_path = cache_pt_path.with_suffix(".meta.json")
    if not cache_pt_path.is_file() or not meta_path.is_file():
        if require_hit:
            raise TrainerError(
                "E_GRAM_CACHE_MISS",
                f"Required P_null Gram cache missing: pt={cache_pt_path} meta={meta_path}",
            )
        return False, meta_path
    try:
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        if require_hit:
            raise TrainerError("E_GRAM_CACHE_KEY_MISMATCH", f"Corrupt Gram cache metadata {meta_path}: {exc}") from exc
        return False, meta_path
    expected_sha = gram_cache_key_sha256(expected_key)
    stored_sha = stored.get("key_sha256")
    if stored.get("key") != dict(expected_key) or stored_sha != expected_sha:
        if require_hit:
            raise TrainerError(
                "E_GRAM_CACHE_KEY_MISMATCH",
                f"P_null Gram cache key mismatch: expected={expected_sha} stored={stored_sha}",
            )
        return False, meta_path
    return True, meta_path


def tensor_name_to_module_path(tensor_name: str) -> str:
    """Convert a ``*.weight`` tensor name into its PyTorch module path."""
    validate_tensor_name_allowed(tensor_name)
    if not tensor_name.endswith(".weight"):
        raise TrainerError("E_INVALID_TARGET_MODULE", f"Expected '.weight' suffix in '{tensor_name}'")
    return tensor_name[: -len(".weight")]


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate multiplier in ``[min_lr_ratio, 1.0]``."""
    if total_steps <= 0:
        return 1.0
    step = max(0, min(step, total_steps))
    warmup_steps = max(0, min(warmup_steps, total_steps))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(denom)
    progress = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_completion_only_labels(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    max_seq_len: int,
    *,
    eos_token_id: int | None = None,
) -> tuple[list[int], list[int]]:
    """Build ``(input_ids, labels)`` with prompt tokens masked to ``-100`` (completion-only loss).

    If ``len(prompt_ids) + len(completion_ids) > max_seq_len``, trims from the left of
    ``prompt_ids`` first so verified completion tokens (e.g. ``noble-ssa/0`` programs)
    are preserved intact.
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    p_ids = [int(x) for x in prompt_ids]
    c_ids = [int(x) for x in completion_ids]
    if eos_token_id is not None and (not c_ids or c_ids[-1] != eos_token_id):
        c_ids.append(int(eos_token_id))
    if not c_ids:
        raise TrainerError("E_EMPTY_COMPLETION", "Training record has empty completion tokens")

    if len(c_ids) >= max_seq_len:
        c_ids = c_ids[:max_seq_len]
        p_ids = []
    elif len(p_ids) + len(c_ids) > max_seq_len:
        keep_prompt = max_seq_len - len(c_ids)
        p_ids = p_ids[-keep_prompt:]

    input_ids = p_ids + c_ids
    labels = [IGNORE_INDEX] * len(p_ids) + list(c_ids)
    return input_ids, labels


def build_multiturn_completion_labels(
    segments: Sequence[tuple[Sequence[int], bool]],
    max_seq_len: int,
    *,
    eos_token_id: int | None = None,
) -> tuple[list[int], list[int]]:
    """Build causal-LM ``(input_ids, labels)`` supervising EVERY assistant turn.

    Each element of ``segments`` is ``(token_ids, supervise)``:
    - ``supervise=False``: system/user prompt & assistant-header prefix tokens (masked to ``-100``).
    - ``supervise=True``: assistant completion (+ turn-end/EOS) tokens (supervised).

    If the final non-empty segment is supervised and does not already end with
    ``eos_token_id``, ``eos_token_id`` is appended and supervised.
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")

    input_ids: list[int] = []
    labels: list[int] = []
    last_supervised = False
    for seg_ids, supervise in segments:
        ids = [int(x) for x in seg_ids]
        if not ids:
            continue
        input_ids.extend(ids)
        if supervise:
            labels.extend(ids)
            last_supervised = True
        else:
            labels.extend([IGNORE_INDEX] * len(ids))
            last_supervised = False

    if (
        eos_token_id is not None
        and last_supervised
        and (not input_ids or input_ids[-1] != int(eos_token_id))
    ):
        eos = int(eos_token_id)
        input_ids.append(eos)
        labels.append(eos)

    if not any(lbl != IGNORE_INDEX for lbl in labels):
        raise TrainerError("E_EMPTY_COMPLETION", "Multi-turn training record has 0 supervised tokens")

    if len(input_ids) > max_seq_len:
        right_lbls = labels[:max_seq_len]
        if any(lbl != IGNORE_INDEX for lbl in right_lbls):
            input_ids = input_ids[:max_seq_len]
            labels = right_lbls
        else:
            input_ids = input_ids[-max_seq_len:]
            labels = labels[-max_seq_len:]
            if not any(lbl != IGNORE_INDEX for lbl in labels):
                raise TrainerError(
                    "E_EMPTY_COMPLETION",
                    f"No supervised tokens survive max_seq_len={max_seq_len} truncation",
                )

    return input_ids, labels


def _apply_chat_template_safe(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render ``messages`` with ``enable_thinking=False``, falling back cleanly for mock tokenizers."""
    try:
        return str(
            tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL objects from ``path``."""
    p = Path(path)
    if not p.is_file():
        raise TrainerError("E_MISSING_DATASET", f"JSONL file not found: {p}")
    records: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise TrainerError(
                    "E_INVALID_JSONL", f"Invalid JSON at {p}:{line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise TrainerError("E_INVALID_JSONL", f"Expected JSON object at {p}:{line_no}")
            records.append(obj)
    if not records:
        raise TrainerError("E_EMPTY_DATASET", f"JSONL file contains 0 records: {p}")
    return records


def verify_plan_inputs(
    edit_plan: EditPlan,
    parent_dir: str | Path,
    dataset_path: str | Path,
    anchor_path: str | Path,
    *,
    verify_file_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed preflight verification of plan, checkpoint index, dataset, and anchors."""
    resolved_targets = validate_edit_plan(edit_plan)
    weight_map, all_shards, index_sha = load_checkpoint_weight_map(parent_dir)

    missing_targets = [t for t in resolved_targets if t not in weight_map]
    if missing_targets:
        raise TrainerError(
            "E_UNKNOWN_TENSOR",
            f"EditPlan target tensor(s) missing from checkpoint index: {missing_targets[:5]}",
        )

    ds_sha = sha256_file(dataset_path)
    anc_sha = sha256_file(anchor_path)
    if verify_file_hashes:
        if ds_sha != edit_plan.dataset_sha256:
            raise TrainerError(
                "E_DATASET_HASH_MISMATCH",
                f"dataset sha256={ds_sha} != EditPlan.dataset_sha256={edit_plan.dataset_sha256}",
            )
        if anc_sha != edit_plan.anchor_set_sha256:
            raise TrainerError(
                "E_ANCHOR_HASH_MISMATCH",
                f"anchor sha256={anc_sha} != EditPlan.anchor_set_sha256={edit_plan.anchor_set_sha256}",
            )

    touched_shards = sorted({weight_map[t] for t in resolved_targets})
    return {
        "plan_id": edit_plan.plan_id,
        "edit_plan_sha256": edit_plan.sha256(),
        "parent_index_sha256": index_sha,
        "dataset_sha256": ds_sha,
        "anchor_set_sha256": anc_sha,
        "resolved_target_tensors": resolved_targets,
        "touched_shards": touched_shards,
        "total_shards": len(all_shards),
    }


# ---------------------------------------------------------------------------
# PyTorch Surgical LoRA Module & GPU Training Pipeline
# ---------------------------------------------------------------------------

if nn is not None:

    class SurgicalLoRALinear(nn.Module):
        """Lightweight LoRA wrapper around any frozen ``nn.Linear`` (Attention/Mamba/MoE/Expert).

        Produces exact ``ΔW = (alpha / rank) * (B @ A)`` in ``float64`` without requiring
        external PEFT support for custom NemotronH MoE expert modules.
        """

        def __init__(
            self,
            base_layer: nn.Linear,
            *,
            rank: int,
            alpha: float,
            tensor_name: str,
        ) -> None:
            super().__init__()
            self.base_layer = base_layer
            self.tensor_name = tensor_name
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)
            self.lora_enabled = True

            # Strictly freeze base weights.
            for p in self.base_layer.parameters():
                p.requires_grad_(False)

            in_features = int(base_layer.in_features)
            out_features = int(base_layer.out_features)
            device = base_layer.weight.device

            self.lora_A = nn.Parameter(
                torch.empty((self.rank, in_features), dtype=torch.float32, device=device)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((out_features, self.rank), dtype=torch.float32, device=device)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

            # Optional streaming Gram accumulator for P_null anchor capture.
            self._capture_gram = False
            self._gram_sum: torch.Tensor | None = None
            self._gram_tokens = 0

        def enable_gram_capture(self, enabled: bool) -> None:
            self._capture_gram = enabled
            if enabled and self._gram_sum is None:
                in_features = int(self.base_layer.in_features)
                self._gram_sum = torch.zeros(
                    (in_features, in_features), dtype=torch.float64, device="cpu"
                )
                self._gram_tokens = 0

        def get_gram_matrix(self) -> torch.Tensor | None:
            return self._gram_sum

        @property
        def weight(self) -> torch.Tensor:
            """Expose effective weight (base + LoRA delta) for fused kernels like Mamba-2."""
            w = self.base_layer.weight
            if not self.lora_enabled:
                return w
            delta = (self.lora_B @ self.lora_A) * self.scaling
            return w + delta.to(device=w.device, dtype=w.dtype)

        @property
        def bias(self) -> torch.Tensor | None:
            return self.base_layer.bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self._capture_gram and self._gram_sum is not None:
                with torch.no_grad():
                    x2d = x.detach().reshape(-1, int(self.base_layer.in_features)).to(
                        dtype=torch.float64
                    )
                    gram_batch = (x2d.T @ x2d).to(device="cpu")
                    self._gram_sum += gram_batch
                    self._gram_tokens += int(x2d.shape[0])

            out = self.base_layer(x)
            if not self.lora_enabled:
                return out
            x_f32 = x.to(dtype=self.lora_A.dtype)
            delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(dtype=out.dtype)

        @torch.no_grad()
        def reset_lora_parameters(self) -> None:
            """Reset LoRA A/B adapters to fresh initial state under active torch RNG."""
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            self.lora_B.zero_()

        @torch.no_grad()
        def extract_delta_w_f64_cpu(self) -> torch.Tensor:
            """Extract exact ``ΔW = (alpha / r) * (B @ A)`` in float64 on CPU."""
            a = self.lora_A.detach().to(device="cpu", dtype=torch.float64)
            b = self.lora_B.detach().to(device="cpu", dtype=torch.float64)
            return (b @ a) * self.scaling

        @torch.no_grad()
        def extract_base_weight_bf16_cpu(self) -> torch.Tensor:
            """Extract frozen base weight in exact BF16 on CPU."""
            return self.base_layer.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


def _set_submodule(root: Any, module_path: str, replacement: Any) -> None:
    parts = module_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def attach_surgical_lora(
    model: Any,
    edit_plan: EditPlan,
) -> dict[str, Any]:
    """Freeze entire model and attach ``SurgicalLoRALinear`` strictly to ``edit_plan`` targets."""
    if torch is None or nn is None:
        raise TrainerError("E_NO_TORCH", "PyTorch is required for attach_surgical_lora")

    target_tensors = validate_edit_plan(edit_plan)
    for param in model.parameters():
        param.requires_grad_(False)

    named_modules = dict(model.named_modules())
    wrapped: dict[str, SurgicalLoRALinear] = {}

    for tensor_name in target_tensors:
        mod_path = tensor_name_to_module_path(tensor_name)
        if mod_path not in named_modules and mod_path.startswith("backbone."):
            alt_path = "model." + mod_path[len("backbone.") :]
            if alt_path in named_modules:
                mod_path = alt_path
        if mod_path not in named_modules:
            raise TrainerError(
                "E_MODULE_NOT_FOUND",
                f"Module '{mod_path}' (for tensor '{tensor_name}') not found in loaded model",
            )
        mod = named_modules[mod_path]
        if not isinstance(mod, nn.Linear):
            raise TrainerError(
                "E_NON_LINEAR_TARGET",
                f"Module '{mod_path}' is {type(mod).__name__}, expected nn.Linear",
            )
        wrapper = SurgicalLoRALinear(
            mod,
            rank=edit_plan.lora_rank,
            alpha=edit_plan.lora_alpha,
            tensor_name=tensor_name,
        )
        _set_submodule(model, mod_path, wrapper)
        wrapped[tensor_name] = wrapper

    return wrapped


def _tokenize_train_record(
    tokenizer: Any,
    record: Mapping[str, Any],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if "prompt" in record and "completion" in record:
        p_ids = tokenizer.encode(str(record["prompt"]), add_special_tokens=True)
        c_ids = tokenizer.encode(str(record["completion"]), add_special_tokens=False)
        return build_completion_only_labels(p_ids, c_ids, max_seq_len, eos_token_id=eos_id)
    if "messages" in record and isinstance(record["messages"], list) and len(record["messages"]) >= 2:
        msgs = record["messages"]
        if msgs[-1].get("role") != "assistant":
            raise TrainerError(
                "E_INVALID_RECORD", "Chat record last message must have role='assistant'"
            )
        assistant_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if len(assistant_indices) == 1:
            # Single-turn fast path: exact parity with enable_thinking=False generation prompt.
            prompt_text = _apply_chat_template_safe(
                tokenizer, msgs[:-1], add_generation_prompt=True
            )
            comp_text = str(msgs[-1].get("content", ""))
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            return build_completion_only_labels(p_ids, c_ids, max_seq_len, eos_token_id=eos_id)

        # Multi-turn path: supervise EVERY assistant turn while masking all
        # system/user turns and assistant-header prefix tokens to -100.
        segments: list[tuple[list[int], bool]] = []
        rendered_prefix = ""
        last_asst_idx = assistant_indices[-1]
        for idx in assistant_indices:
            is_last = idx == last_asst_idx
            comp_text = str(msgs[idx].get("content", ""))
            prompt_gen = _apply_chat_template_safe(
                tokenizer, msgs[:idx], add_generation_prompt=True
            )
            with_asst = _apply_chat_template_safe(
                tokenizer, msgs[: idx + 1], add_generation_prompt=False
            )

            if with_asst.startswith(prompt_gen) and prompt_gen.startswith(rendered_prefix):
                unsup_text = prompt_gen[len(rendered_prefix) :]
                sup_text = with_asst[len(prompt_gen) :]
                rendered_prefix = with_asst
            elif is_last and prompt_gen.startswith(rendered_prefix):
                # Thinking-enabled templates (e.g., Nemotron-3.5 / Qwen3) may emit
                # an empty <think></think> header on add_generation_prompt=True only.
                unsup_text = prompt_gen[len(rendered_prefix) :]
                sup_text = comp_text
                rendered_prefix = prompt_gen + comp_text
            else:
                prev_rendered = (
                    _apply_chat_template_safe(tokenizer, msgs[:idx], add_generation_prompt=False)
                    if idx > 0
                    else ""
                )
                if with_asst.startswith(prev_rendered) and prev_rendered.startswith(rendered_prefix):
                    user_part = prev_rendered[len(rendered_prefix) :]
                    asst_block = with_asst[len(prev_rendered) :]
                else:
                    user_part = ""
                    asst_block = with_asst[len(rendered_prefix) :]
                pos = asst_block.rfind(comp_text) if comp_text else len(asst_block)
                if pos < 0:
                    raise TrainerError(
                        "E_TEMPLATE_MISMATCH",
                        f"Assistant content at turn {idx} not found in rendered chat template",
                    )
                unsup_text = user_part + asst_block[:pos]
                sup_text = asst_block[pos:]
                rendered_prefix = with_asst

            if unsup_text:
                segments.append((tokenizer.encode(unsup_text, add_special_tokens=False), False))

            sup_ids = tokenizer.encode(sup_text, add_special_tokens=False)
            comp_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            if (
                eos_id is not None
                and len(sup_ids) >= len(comp_ids)
                and sup_ids[: len(comp_ids)] == comp_ids
            ):
                tail_ids = sup_ids[len(comp_ids) :]
                if int(eos_id) in tail_ids:
                    eos_pos = tail_ids.index(int(eos_id))
                    segments.append((sup_ids[: len(comp_ids) + eos_pos + 1], True))
                    after_eos = tail_ids[eos_pos + 1 :]
                    if after_eos and not is_last:
                        segments.append((after_eos, False))
                elif tail_ids:
                    # Template emitted a non-eos turn-end delimiter; keep exact token stream.
                    segments.append((sup_ids, True))
                elif comp_ids:
                    segments.append((comp_ids + [int(eos_id)], True))
            elif sup_ids:
                segments.append((sup_ids, True))

        return build_multiturn_completion_labels(segments, max_seq_len, eos_token_id=eos_id)
    raise TrainerError(
        "E_INVALID_RECORD",
        "Training record must contain ('prompt', 'completion') or chat 'messages'",
    )


def _tokenize_anchor_record(
    tokenizer: Any,
    record: Mapping[str, Any],
    max_seq_len: int,
) -> list[int]:
    if "text" in record:
        text = str(record["text"])
    elif "prompt" in record:
        text = str(record["prompt"])
    elif "messages" in record:
        text = tokenizer.apply_chat_template(
            record["messages"], tokenize=False, add_generation_prompt=False
        )
    else:
        raise TrainerError("E_INVALID_RECORD", "Anchor record must contain 'text', 'prompt', or 'messages'")
    ids = tokenizer.encode(text, add_special_tokens=True)
    return ids[:max_seq_len]


def train_and_materialize_clone(
    *,
    parent_dir: str | Path,
    clone_dir: str | Path,
    edit_plan: EditPlan,
    dataset_path: str | Path,
    anchor_path: str | Path,
    config: TrainConfig | None = None,
    overwrite_clone: bool = False,
) -> dict[str, Any]:
    """Run full GPU LoRA training + P_null + WiSE-FT BF16 merge + hardlink clone write."""
    if torch is None or nn is None:
        raise TrainerError(
            "E_NO_TORCH",
            "PyTorch + CUDA are required for GPU LoRA training (run inside Spark vLLM/PyTorch container)",
        )
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TrainerError("E_NO_TRANSFORMERS", f"transformers is required: {exc}") from exc

    cfg = config or TrainConfig()
    t_start = time.perf_counter()

    # 1. Fail-closed preflight verification.
    preflight = verify_plan_inputs(
        edit_plan,
        parent_dir,
        dataset_path,
        anchor_path,
        verify_file_hashes=cfg.verify_file_hashes,
    )
    train_records = load_jsonl_records(dataset_path)
    anchor_records = load_jsonl_records(anchor_path)[: cfg.max_anchor_samples]

    # Deterministic seeding.
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gram_cache_hit = False
    gram_cache_sha256: str | None = None
    gram_key_sha256: str | None = None

    # Fast path: compile clone directly from a saved CPU delta bundle (skip GPU training).
    if cfg.from_delta_bundle is not None:
        bundle = torch.load(str(cfg.from_delta_bundle), map_location="cpu", weights_only=False)
        deltas_cpu = bundle["deltas_cpu"]
        bases_cpu = bundle["bases_cpu"]
        gram_by_tensor = bundle["gram_by_tensor"]
        optimizer_updates = int(bundle.get("optimizer_updates", 0))
        loss_history = list(bundle.get("loss_history", []))
        truncated_train_records = int(bundle.get("truncated_train_records", 0))
        print(
            f"[lora_trainer] Loaded saved delta bundle {cfg.from_delta_bundle} "
            f"({len(deltas_cpu)} tensors, {optimizer_updates} prior updates); compiling at merge_scale={edit_plan.merge_scale}...",
            file=sys.stderr,
            flush=True,
        )
    else:
        # 2. Load tokenizer & NemotronHForCausalLM in native BF16 (direct meta-device load, ~60 GB).
        tokenizer = AutoTokenizer.from_pretrained(str(parent_dir), trust_remote_code=True)
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if device.type == "cuda":
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: "80GiB", "cpu": "24GiB"}
            load_kwargs["offload_buffers"] = True
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(parent_dir), dtype=torch.bfloat16, **load_kwargs
            )
        except TypeError:
            load_kwargs.pop("offload_buffers", None)
            model = AutoModelForCausalLM.from_pretrained(
                str(parent_dir), torch_dtype=torch.bfloat16, **load_kwargs
            )
        if device.type != "cuda":
            model.to(device)
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        # 3. Attach surgical LoRA wrappers strictly to EditPlan targets.
        wrapped = attach_surgical_lora(model, edit_plan)

        # 4. Capture P_null anchor Gram matrices with LoRA disabled (exact base activations),
        #    optionally reusing a content-SHA-bound float64 Gram cache (weights_only=True).
        h_parent = hashlib.sha256()
        for tname in sorted(wrapped.keys()):
            w_u16 = wrapped[tname].extract_base_weight_bf16_cpu().view(torch.uint16).numpy().tobytes()
            h_parent.update(tname.encode("utf-8"))
            h_parent.update(w_u16)
        parent_content_sha = h_parent.hexdigest()
        tpl_str = str(getattr(tokenizer, "chat_template", "") or "")
        tpl_sha = hashlib.sha256(tpl_str.encode("utf-8")).hexdigest()
        gram_key = build_gram_cache_key_dict(
            parent_content_sha256=parent_content_sha,
            anchor_set_sha256=preflight["anchor_set_sha256"],
            target_names=sorted(wrapped.keys()),
            max_anchor_samples=cfg.max_anchor_samples,
            anchor_max_seq_len=cfg.anchor_max_seq_len,
            tokenizer_chat_template_sha256=tpl_sha,
        )
        gram_key_sha256 = gram_cache_key_sha256(gram_key)

        gram_by_tensor: dict[str, Any] = {}
        if (
            cfg.gram_cache_path is not None
            and edit_plan.pnull_max_rows > 0
            and edit_plan.pnull_energy_keep > 0.0
        ):
            hit, _meta_path = validate_gram_cache_files(
                cfg.gram_cache_path, gram_key, require_hit=cfg.require_gram_cache_hit
            )
            if hit:
                gram_by_tensor = torch.load(str(cfg.gram_cache_path), map_location="cpu", weights_only=True)
                gram_cache_hit = True
                gram_cache_sha256 = sha256_file(cfg.gram_cache_path)
                print(
                    f"[lora_trainer] Loaded exact content-verified P_null Gram cache ({len(gram_by_tensor)} tensors, "
                    f"key={gram_key_sha256[:12]}) from {cfg.gram_cache_path} in {time.perf_counter() - t_start:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        if not gram_cache_hit:
            if edit_plan.pnull_max_rows > 0 and edit_plan.pnull_energy_keep > 0.0:
                model.eval()
                for w in wrapped.values():
                    w.lora_enabled = False
                    w.enable_gram_capture(True)

                with torch.no_grad():
                    for rec in anchor_records:
                        if (time.perf_counter() - t_start) > cfg.max_gpu_seconds:
                            raise TrainerError("E_GPU_CAP_EXCEEDED", "Exceeded max_gpu_seconds during anchor capture")
                        ids = _tokenize_anchor_record(tokenizer, rec, cfg.anchor_max_seq_len)
                        if len(ids) < 2:
                            continue
                        input_t = torch.tensor([ids], dtype=torch.long, device=device)
                        model(input_ids=input_t, use_cache=False)

                for w in wrapped.values():
                    w.enable_gram_capture(False)
                    w.lora_enabled = True

            gram_by_tensor = {
                name: w.get_gram_matrix() for name, w in wrapped.items()
            }
            if cfg.gram_cache_path is not None and any(g is not None for g in gram_by_tensor.values()):
                cfg.gram_cache_path.parent.mkdir(parents=True, exist_ok=True)
                pid_suf = f".{os.getpid()}.tmp"
                tmp_pt = cfg.gram_cache_path.with_name(cfg.gram_cache_path.name + pid_suf)
                tensor_only = {k: v for k, v in gram_by_tensor.items() if v is not None}
                torch.save(tensor_only, str(tmp_pt))
                os.replace(tmp_pt, cfg.gram_cache_path)
                gram_cache_sha256 = sha256_file(cfg.gram_cache_path)
                meta_path = cfg.gram_cache_path.with_suffix(".meta.json")
                tmp_meta = meta_path.with_name(meta_path.name + pid_suf)
                tmp_meta.write_text(
                    json.dumps({"key": gram_key, "key_sha256": gram_key_sha256, "pt_sha256": gram_cache_sha256}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_meta, meta_path)

        captured_n = sum(1 for g in gram_by_tensor.values() if g is not None)
        print(
            f"[lora_trainer] Anchor P_null capture complete ({captured_n}/{len(wrapped)} tensors, "
            f"cache_hit={gram_cache_hit}) in {time.perf_counter() - t_start:.1f}s; starting LoRA training...",
            file=sys.stderr,
            flush=True,
        )

        # 5. Completion-only LoRA training with cosine LR & warmup.
        if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        encoded_samples = [
            _tokenize_train_record(tokenizer, rec, cfg.max_seq_len) for rec in train_records
        ]
        truncated_train_records = sum(1 for inp_ids, _ in encoded_samples if len(inp_ids) >= cfg.max_seq_len)
        if cfg.forbid_train_truncation and truncated_train_records > 0:
            raise TrainerError(
                "E_TRAIN_RECORD_TRUNCATED",
                f"{truncated_train_records}/{len(encoded_samples)} training records hit max_seq_len={cfg.max_seq_len}",
            )

        trainable_params = [
            p for w in wrapped.values() for p in (w.lora_A, w.lora_B) if p.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

        if cfg.exact_steps is not None:
            if cfg.exact_steps <= 0:
                raise TrainerError("E_INVALID_EXACT_STEPS", f"exact_steps must be > 0, got {cfg.exact_steps}")
            planned_opt_steps = int(cfg.exact_steps)
        else:
            total_micro_steps = len(encoded_samples) * cfg.epochs
            planned_opt_steps = max(1, math.ceil(total_micro_steps / max(1, cfg.grad_accum_steps)))
            if cfg.max_steps is not None:
                planned_opt_steps = min(planned_opt_steps, cfg.max_steps)
        warmup_steps = int(round(planned_opt_steps * cfg.warmup_ratio))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer_updates = 0
        micro_step = 0
        loss_history: list[float] = []
        accum_loss = 0.0
        accum_count = 0

        rng = random.Random(cfg.seed)
        order = list(range(len(encoded_samples)))

        epoch_idx = 0
        while True:
            if cfg.exact_steps is not None:
                if optimizer_updates >= cfg.exact_steps:
                    break
            elif epoch_idx >= cfg.epochs:
                break
            epoch_idx += 1
            rng.shuffle(order)
            for sample_idx in order:
                step_cap = cfg.exact_steps if cfg.exact_steps is not None else cfg.max_steps
                if step_cap is not None and optimizer_updates >= step_cap:
                    break
                if (time.perf_counter() - t_start) > cfg.max_gpu_seconds:
                    raise TrainerError("E_GPU_CAP_EXCEEDED", "Exceeded max_gpu_seconds during LoRA training")

                inp_ids, lbl_ids = encoded_samples[sample_idx]
                input_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
                label_t = torch.tensor([lbl_ids], dtype=torch.long, device=device)

                out = model(input_ids=input_t, labels=label_t, use_cache=False)
                loss = out.loss
                if loss is None or not torch.isfinite(loss):
                    raise TrainerError("E_NON_FINITE_LOSS", f"Non-finite training loss: {loss}")

                scaled_loss = loss / float(cfg.grad_accum_steps)
                scaled_loss.backward()
                accum_loss += float(loss.detach().item())
                accum_count += 1
                micro_step += 1

                if accum_count >= cfg.grad_accum_steps:
                    mult = cosine_lr_multiplier(
                        optimizer_updates, planned_opt_steps, warmup_steps, cfg.min_lr_ratio
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = cfg.learning_rate * mult
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_updates += 1
                    step_loss = accum_loss / float(accum_count)
                    loss_history.append(step_loss)
                    if optimizer_updates == 1 or optimizer_updates % 5 == 0 or optimizer_updates == planned_opt_steps:
                        print(
                            f"[lora_trainer] step {optimizer_updates}/{planned_opt_steps} "
                            f"loss={step_loss:.4f} lr={cfg.learning_rate * mult:.2e} "
                            f"elapsed={time.perf_counter() - t_start:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                    accum_loss = 0.0
                    accum_count = 0

            step_cap = cfg.exact_steps if cfg.exact_steps is not None else cfg.max_steps
            if step_cap is not None and optimizer_updates >= step_cap:
                break

        # Flush trailing partial accumulation bucket if needed (not used in exact_steps mode).
        if (
            cfg.exact_steps is None
            and accum_count > 0
            and (cfg.max_steps is None or optimizer_updates < cfg.max_steps)
        ):
            mult = cosine_lr_multiplier(
                optimizer_updates, planned_opt_steps, warmup_steps, cfg.min_lr_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * mult
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_updates += 1
            loss_history.append(accum_loss / float(accum_count))

        if cfg.exact_steps is not None and optimizer_updates != cfg.exact_steps:
            raise TrainerError(
                "E_EXACT_STEPS_MISMATCH",
                f"Expected exact_steps={cfg.exact_steps}, observed optimizer_updates={optimizer_updates}",
            )

        # 6. Extract exact ΔW (float64) & W_base (BF16) on CPU, then free GPU memory before disk IO.
        deltas_cpu: dict[str, torch.Tensor] = {}
        bases_cpu: dict[str, torch.Tensor] = {}
        for name, w in wrapped.items():
            deltas_cpu[name] = w.extract_delta_w_f64_cpu()
            bases_cpu[name] = w.extract_base_weight_bf16_cpu()

        del optimizer, wrapped, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if cfg.save_delta_bundle is not None:
            cfg.save_delta_bundle.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "deltas_cpu": deltas_cpu,
                    "bases_cpu": bases_cpu,
                    "gram_by_tensor": gram_by_tensor,
                    "optimizer_updates": optimizer_updates,
                    "loss_history": loss_history,
                },
                str(cfg.save_delta_bundle),
            )
            print(
                f"[lora_trainer] Saved delta bundle -> {cfg.save_delta_bundle} "
                f"in {time.perf_counter() - t_start:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    # 7. Project ΔW via P_null + WiSE-FT BF16 merge + strict budget enforcement.
    edited_tensors: dict[str, torch.Tensor] = {}
    merge_stats_list: list[MergeStats] = []
    basis_summaries: dict[str, Any] = {}

    for name in sorted(deltas_cpu.keys()):
        gram = gram_by_tensor.get(name)
        basis_res = None
        if (
            gram is not None
            and edit_plan.pnull_max_rows > 0
            and edit_plan.pnull_energy_keep > 0.0
        ):
            basis_res = build_pca_basis_from_gram(
                gram,
                max_rows=edit_plan.pnull_max_rows,
                energy_keep=edit_plan.pnull_energy_keep,
                backend="torch",
            )
            basis_summaries[name] = basis_res.to_summary_dict()

        w_new, m_stats = wiseft_merge_bf16(
            bases_cpu[name],
            deltas_cpu[name],
            basis=basis_res,
            merge_scale=edit_plan.merge_scale,
            tensor_name=name,
            max_rel_param_drift=edit_plan.max_rel_param_drift,
            backend="torch",
        )
        edited_tensors[name] = w_new
        merge_stats_list.append(m_stats)

    compiler_summary = summarize_and_check_budgets(
        merge_stats_list,
        max_delta_frob_budget=edit_plan.max_delta_frob_budget,
        max_rel_param_drift=edit_plan.max_rel_param_drift,
    )
    compiler_summary["pnull_bases"] = basis_summaries

    # 8. Materialize hardlinked BF16 clone atomically.
    clone_manifest = apply_shard_edits(
        parent_dir=parent_dir,
        clone_dir=clone_dir,
        edited_tensors_by_name=edited_tensors,
        edit_plan=edit_plan,
        frob_stats=compiler_summary,
        verify_parent=True,
        overwrite_clone=overwrite_clone,
    )

    elapsed_s = time.perf_counter() - t_start
    receipt: dict[str, Any] = {
        "schema_version": "nemotron_lora_train_receipt.v1",
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_id": edit_plan.plan_id,
        "edit_plan_sha256": edit_plan.sha256(),
        "parent_dir": str(Path(parent_dir).resolve()),
        "clone_dir": str(Path(clone_dir).resolve()),
        "dataset_sha256": preflight["dataset_sha256"],
        "anchor_set_sha256": preflight["anchor_set_sha256"],
        "num_train_records": len(train_records),
        "num_anchor_records": len(anchor_records),
        "optimizer_updates": optimizer_updates,
        "exact_steps_requested": cfg.exact_steps,
        "truncated_train_records": truncated_train_records,
        "gram_cache_hit": gram_cache_hit,
        "gram_cache_sha256": gram_cache_sha256,
        "gram_cache_key_sha256": gram_key_sha256,
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "loss_history": [round(x, 6) for x in loss_history],
        "elapsed_seconds": round(elapsed_s, 3),
        "clone_manifest_path": str((Path(clone_dir).resolve() / "clone_manifest.json")),
        "total_delta_frob": clone_manifest["frob_stats"]["total_delta_frob"],
        "max_rel_param_drift": clone_manifest["frob_stats"]["max_rel_param_drift"],
        "edited_shards": clone_manifest["edited_shards"],
        "untouched_hardlinked_shards": clone_manifest["untouched_hardlinked_shards"],
        "mtp_untouched": clone_manifest["mtp_untouched"],
        "parent_untouched": clone_manifest["parent_untouched"],
    }

    receipt_path = Path(clone_dir).resolve() / "train_receipt.json"
    tmp_receipt = receipt_path.with_suffix(".json.tmp")
    tmp_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_receipt, receipt_path)
    return receipt


def train_stage_b_batch(manifest_path: str | Path) -> dict[str, Any]:
    """Single-load multi-arm Stage-B trainer (`G2`, `frozen_G0_fork`, `placebo_fork`).

    Loads the 66 GB BF16 parent checkpoint (`G1`) ONCE, captures exact `float64`
    `P_null` anchor Gram matrices and PCA bases ONCE (guaranteeing bitwise-identical
    `P_null` projection across all Stage-B arms), runs each arm sequentially with
    freshly re-seeded LoRA init + fresh AdamW + identical `--exact-steps S_2`,
    frees GPU memory ONCE, and materializes every hardlinked clone with atomic
    `train_receipt.json`. Saves ~1,200-1,600s of redundant 66 GB loads and anchor passes.
    """
    if torch is None or nn is None:
        raise TrainerError("E_NO_TORCH", "PyTorch + CUDA required for Stage-B batch training")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TrainerError("E_NO_TRANSFORMERS", f"transformers required: {exc}") from exc

    t_batch_start = time.perf_counter()
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    parent_dir = Path(spec["parent_dir"]).resolve()
    anchor_path = Path(spec["anchors"]).resolve()
    exact_steps = int(spec["exact_steps"])
    if exact_steps <= 0:
        raise TrainerError("E_INVALID_EXACT_STEPS", f"exact_steps must be > 0, got {exact_steps}")
    lr = float(spec["lr"])
    grad_accum = int(spec.get("grad_accum", 4))
    max_seq_len = int(spec.get("max_seq_len", 2048))
    anchor_max_seq_len = int(spec.get("anchor_max_seq_len", 512))
    max_anchor_samples = int(spec.get("max_anchor_samples", 72))
    seed = int(spec.get("seed", 42))
    max_gpu_seconds = float(spec.get("max_gpu_seconds", 3600.0))
    forbid_trunc = bool(spec.get("forbid_train_truncation", True))
    overwrite_clone = bool(spec.get("overwrite_clone", True))
    arms_spec = list(spec["arms"])
    if not arms_spec:
        raise TrainerError("E_EMPTY_BATCH", "Stage-B batch manifest has 0 arms")

    # 1. Fail-closed preflight all arms & enforce identical parent/targets/P_null contract.
    plans: list[tuple[dict[str, Any], EditPlan, dict[str, Any], list[dict[str, Any]]]] = []
    ref_targets: list[str] | None = None
    ref_pnull: tuple[int, float] | None = None
    for arm in arms_spec:
        ep = EditPlan.load(arm["plan"], validate=True)
        pf = verify_plan_inputs(ep, parent_dir, arm["dataset"], anchor_path, verify_file_hashes=True)
        recs = load_jsonl_records(arm["dataset"])
        tlist = sorted(validate_edit_plan(ep))
        pn = (int(ep.pnull_max_rows), float(ep.pnull_energy_keep))
        if ref_targets is None:
            ref_targets = tlist
            ref_pnull = pn
        elif tlist != ref_targets or pn != ref_pnull:
            raise TrainerError(
                "E_BATCH_PLAN_MISMATCH",
                f"Arm {arm['arm_id']} targets/P_null differ from reference Stage-B plan",
            )
        plans.append((arm, ep, pf, recs))

    anchor_records = load_jsonl_records(anchor_path)[:max_anchor_samples]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Load 66 GB BF16 parent model ONCE.
    tokenizer = AutoTokenizer.from_pretrained(str(parent_dir), trust_remote_code=True)
    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if device.type == "cuda":
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: "80GiB", "cpu": "24GiB"}
        load_kwargs["offload_buffers"] = True
    try:
        model = AutoModelForCausalLM.from_pretrained(str(parent_dir), dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        load_kwargs.pop("offload_buffers", None)
        model = AutoModelForCausalLM.from_pretrained(str(parent_dir), torch_dtype=torch.bfloat16, **load_kwargs)
    if device.type != "cuda":
        model.to(device)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    ref_plan = plans[0][1]
    wrapped = attach_surgical_lora(model, ref_plan)

    # 3. Compute exact content hash of loaded target weights & capture P_null Grams ONCE.
    h_parent = hashlib.sha256()
    bases_cpu: dict[str, torch.Tensor] = {}
    for tname in sorted(wrapped.keys()):
        b_t = wrapped[tname].extract_base_weight_bf16_cpu()
        bases_cpu[tname] = b_t
        h_parent.update(tname.encode("utf-8"))
        h_parent.update(b_t.view(torch.uint16).numpy().tobytes())
    parent_content_sha = h_parent.hexdigest()

    gram_by_tensor: dict[str, Any] = {}
    if ref_plan.pnull_max_rows > 0 and ref_plan.pnull_energy_keep > 0.0:
        model.eval()
        for w in wrapped.values():
            w.lora_enabled = False
            w.enable_gram_capture(True)
        with torch.no_grad():
            for rec in anchor_records:
                ids = _tokenize_anchor_record(tokenizer, rec, anchor_max_seq_len)
                if len(ids) < 2:
                    continue
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
        for w in wrapped.values():
            w.enable_gram_capture(False)
            w.lora_enabled = True
        gram_by_tensor = {name: w.get_gram_matrix() for name, w in wrapped.items()}

    h_gram = hashlib.sha256(parent_content_sha.encode("utf-8"))
    for tname in sorted(gram_by_tensor.keys()):
        g = gram_by_tensor[tname]
        if g is not None:
            h_gram.update(tname.encode("utf-8"))
            h_gram.update(g.detach().cpu().contiguous().numpy().tobytes())
    shared_gram_sha = h_gram.hexdigest()
    load_and_gram_s = round(time.perf_counter() - t_batch_start, 3)
    print(
        f"[lora_trainer:batch] Loaded parent + captured exact P_null Grams ONCE "
        f"(sha={shared_gram_sha[:12]}) in {load_and_gram_s:.1f}s for {len(plans)} arms",
        file=sys.stderr,
        flush=True,
    )

    # 4. Sequentially train each Stage-B arm with identical fresh LoRA init & exact_steps.
    arm_deltas: dict[str, dict[str, Any]] = {}
    warmup_steps = int(round(exact_steps * 0.1))
    min_lr_ratio = 0.1
    for arm, ep, pf, train_recs in plans:
        arm_id = str(arm["arm_id"])
        t_arm = time.perf_counter()
        encoded_samples = [_tokenize_train_record(tokenizer, rec, max_seq_len) for rec in train_recs]
        trunc_n = sum(1 for inp_ids, _ in encoded_samples if len(inp_ids) >= max_seq_len)
        if forbid_trunc and trunc_n > 0:
            raise TrainerError(
                "E_TRAIN_RECORD_TRUNCATED",
                f"Arm {arm_id}: {trunc_n}/{len(encoded_samples)} records hit max_seq_len={max_seq_len}",
            )

        # Identical fresh deterministic seed & LoRA reset per arm.
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for w in wrapped.values():
            w.reset_lora_parameters()

        trainable_params = [p for w in wrapped.values() for p in (w.lora_A, w.lora_B) if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        optimizer_updates = 0
        loss_history: list[float] = []
        accum_loss = 0.0
        accum_count = 0
        rng = random.Random(seed)
        order = list(range(len(encoded_samples)))

        while optimizer_updates < exact_steps:
            rng.shuffle(order)
            for sample_idx in order:
                if optimizer_updates >= exact_steps:
                    break
                if (time.perf_counter() - t_batch_start) > max_gpu_seconds:
                    raise TrainerError("E_GPU_CAP_EXCEEDED", f"Exceeded max_gpu_seconds in batch arm {arm_id}")
                inp_ids, lbl_ids = encoded_samples[sample_idx]
                out = model(
                    input_ids=torch.tensor([inp_ids], dtype=torch.long, device=device),
                    labels=torch.tensor([lbl_ids], dtype=torch.long, device=device),
                    use_cache=False,
                )
                loss = out.loss
                if loss is None or not torch.isfinite(loss):
                    raise TrainerError("E_NON_FINITE_LOSS", f"Non-finite loss in arm {arm_id}: {loss}")
                (loss / float(grad_accum)).backward()
                accum_loss += float(loss.detach().item())
                accum_count += 1
                if accum_count >= grad_accum:
                    mult = cosine_lr_multiplier(optimizer_updates, exact_steps, warmup_steps, min_lr_ratio)
                    for group in optimizer.param_groups:
                        group["lr"] = lr * mult
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_updates += 1
                    step_loss = accum_loss / float(accum_count)
                    loss_history.append(step_loss)
                    if optimizer_updates == 1 or optimizer_updates % 10 == 0 or optimizer_updates == exact_steps:
                        print(
                            f"[lora_trainer:batch:{arm_id}] step {optimizer_updates}/{exact_steps} "
                            f"loss={step_loss:.4f} lr={lr * mult:.2e} elapsed={time.perf_counter() - t_arm:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                    accum_loss = 0.0
                    accum_count = 0

        if optimizer_updates != exact_steps:
            raise TrainerError(
                "E_EXACT_STEPS_MISMATCH",
                f"Arm {arm_id}: expected exact_steps={exact_steps}, observed {optimizer_updates}",
            )

        arm_deltas[arm_id] = {
            "deltas_cpu": {name: w.extract_delta_w_f64_cpu() for name, w in wrapped.items()},
            "optimizer_updates": optimizer_updates,
            "loss_history": loss_history,
            "truncated_train_records": trunc_n,
            "train_loop_seconds": round(time.perf_counter() - t_arm, 3),
        }
        del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Free 66 GB model from GPU ONCE, compute shared P_null PCA bases ONCE, materialize all clones!
    del wrapped, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_basis = time.perf_counter()
    shared_bases: dict[str, Any] = {}
    for tname in sorted(bases_cpu.keys()):
        g = gram_by_tensor.get(tname)
        if g is not None and ref_plan.pnull_max_rows > 0 and ref_plan.pnull_energy_keep > 0.0:
            shared_bases[tname] = build_pca_basis_from_gram(
                g, energy_keep=ref_plan.pnull_energy_keep, max_rows=ref_plan.pnull_max_rows
            )
        else:
            shared_bases[tname] = None
    basis_s = round(time.perf_counter() - t_basis, 3)

    receipts_by_arm: dict[str, dict[str, Any]] = {}
    for arm, ep, pf, train_recs in plans:
        arm_id = str(arm["arm_id"])
        clone_dir = Path(arm["clone_dir"]).resolve()
        t_merge = time.perf_counter()
        ad = arm_deltas[arm_id]
        edited_tensors: dict[str, torch.Tensor] = {}
        merge_stats_list: list[MergeStats] = []
        for tname in sorted(bases_cpu.keys()):
            b_res = shared_bases[tname]
            merged_bf16, m_stats = wiseft_merge_bf16(
                bases_cpu[tname],
                ad["deltas_cpu"][tname],
                basis=b_res,
                merge_scale=ep.merge_scale,
                tensor_name=tname,
                max_rel_param_drift=ep.max_rel_param_drift,
                backend="torch",
            )
            edited_tensors[tname] = merged_bf16
            merge_stats_list.append(m_stats)

        compiler_summary = summarize_and_check_budgets(
            merge_stats_list,
            max_delta_frob_budget=ep.max_delta_frob_budget,
            max_rel_param_drift=ep.max_rel_param_drift,
        )
        clone_manifest = apply_shard_edits(
            parent_dir=parent_dir,
            clone_dir=clone_dir,
            edited_tensors_by_name=edited_tensors,
            edit_plan=ep,
            frob_stats=compiler_summary,
            verify_parent=True,
            overwrite_clone=overwrite_clone,
        )
        merge_s = round(time.perf_counter() - t_merge, 3)
        rec = {
            "schema_version": "nemotron_lora_train_receipt.v1",
            "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "single_load_stage_b_batch": True,
            "arm_id": arm_id,
            "plan_id": ep.plan_id,
            "edit_plan_sha256": ep.sha256(),
            "parent_dir": str(parent_dir),
            "clone_dir": str(clone_dir),
            "parent_content_sha256": parent_content_sha,
            "shared_gram_sha256": shared_gram_sha,
            "dataset_sha256": pf["dataset_sha256"],
            "anchor_set_sha256": pf["anchor_set_sha256"],
            "num_train_records": len(train_recs),
            "num_anchor_records": len(anchor_records),
            "optimizer_updates": ad["optimizer_updates"],
            "exact_steps_requested": exact_steps,
            "truncated_train_records": ad["truncated_train_records"],
            "initial_loss": ad["loss_history"][0] if ad["loss_history"] else None,
            "final_loss": ad["loss_history"][-1] if ad["loss_history"] else None,
            "loss_history": [round(x, 6) for x in ad["loss_history"]],
            "train_loop_seconds": ad["train_loop_seconds"],
            "merge_and_shard_seconds": merge_s,
            "shared_load_and_gram_seconds": load_and_gram_s,
            "shared_pnull_basis_seconds": basis_s,
            "elapsed_seconds": round(ad["train_loop_seconds"] + merge_s, 3),
            "clone_manifest_path": str(clone_dir / "clone_manifest.json"),
            "total_delta_frob": clone_manifest["frob_stats"]["total_delta_frob"],
            "max_rel_param_drift": clone_manifest["frob_stats"]["max_rel_param_drift"],
            "edited_shards": clone_manifest["edited_shards"],
            "untouched_hardlinked_shards": clone_manifest["untouched_hardlinked_shards"],
            "mtp_untouched": clone_manifest["mtp_untouched"],
            "parent_untouched": clone_manifest["parent_untouched"],
        }
        rpath = clone_dir / "train_receipt.json"
        tmp_r = rpath.with_suffix(".json.tmp")
        tmp_r.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_r, rpath)
        receipts_by_arm[arm_id] = rec

    return {
        "schema_version": "nemotron_stage_b_batch_receipt.v1",
        "parent_dir": str(parent_dir),
        "parent_content_sha256": parent_content_sha,
        "shared_gram_sha256": shared_gram_sha,
        "exact_steps": exact_steps,
        "load_and_gram_seconds": load_and_gram_s,
        "pnull_basis_seconds": basis_s,
        "total_batch_seconds": round(time.perf_counter() - t_batch_start, 3),
        "arms": receipts_by_arm,
    }


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nemotron-3.5 Surgical GPU LoRA Trainer + P_null/WiSE-FT Hardlink Clone Compiler"
    )
    parser.add_argument("--plan", required=False, type=Path, help="Path to EditPlan v1 JSON")
    parser.add_argument("--parent-dir", required=False, type=Path, help="Parent HF safetensors checkpoint dir")
    parser.add_argument("--clone-dir", required=False, type=Path, help="Output hardlinked clone dir")
    parser.add_argument("--dataset", required=False, type=Path, help="Verified training JSONL (e.g. noble-ssa/0)")
    parser.add_argument("--anchors", required=False, type=Path, help="Off-domain / chat anchor JSONL for P_null")
    parser.add_argument(
        "--batch-stage-b-manifest",
        type=Path,
        default=None,
        help="Single-load Stage-B batch manifest JSON (loads parent & P_null Grams ONCE across all Stage-B arms)",
    )
    parser.add_argument(
        "--require-gram-cache-hit",
        action="store_true",
        help="Fail closed (E_GRAM_CACHE_MISS / E_GRAM_CACHE_KEY_MISMATCH) if --gram-cache does not hit",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--exact-steps",
        type=int,
        default=None,
        help="Cycle shuffled passes until optimizer_updates == EXACT_STEPS (fail-closed exact parity)",
    )
    parser.add_argument(
        "--forbid-train-truncation",
        action="store_true",
        help="Fail closed (E_TRAIN_RECORD_TRUNCATED) if any training record reaches max_seq_len",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-gpu-seconds", type=float, default=1800.0)
    parser.add_argument("--overwrite-clone", action="store_true")
    parser.add_argument("--allow-unverified-dev-hashes", action="store_true")
    parser.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster ~3-4x when targeting upper layers with ample RAM)",
    )
    parser.add_argument(
        "--save-delta-bundle",
        type=Path,
        default=None,
        help="Optional path to save raw float64 ΔW + P_null Grams before merging (enables 10s multi-scale materialization)",
    )
    parser.add_argument(
        "--from-delta-bundle",
        type=Path,
        default=None,
        help="Skip GPU training and compile a clone directly from a previously saved delta bundle at EditPlan's merge_scale",
    )
    parser.add_argument(
        "--gram-cache",
        type=Path,
        default=None,
        help="Optional path to cache/reuse SHA-verified float64 P_null Gram matrices for identical (parent, anchors, targets)",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate EditPlan, checkpoint targets, and dataset/anchor hashes on CPU without GPU",
    )

    args = parser.parse_args(argv)
    if args.batch_stage_b_manifest is not None:
        batch_rec = train_stage_b_batch(args.batch_stage_b_manifest)
        print(json.dumps(batch_rec, indent=2))
        return 0
    for req_name in ("plan", "parent_dir", "clone_dir", "dataset", "anchors"):
        if getattr(args, req_name) is None:
            parser.error(f"--{req_name.replace('_', '-')} is required unless --batch-stage-b-manifest is provided")
    plan = EditPlan.load(args.plan, validate=True)

    if args.preflight_only:
        info = verify_plan_inputs(
            plan,
            args.parent_dir,
            args.dataset,
            args.anchors,
            verify_file_hashes=not args.allow_unverified_dev_hashes,
        )
        print(json.dumps({"status": "PREFLIGHT_OK", **info}, indent=2))
        return 0

    cfg = TrainConfig(
        epochs=args.epochs,
        max_steps=args.max_steps,
        exact_steps=args.exact_steps,
        forbid_train_truncation=bool(args.forbid_train_truncation),
        learning_rate=args.lr,
        grad_accum_steps=args.grad_accum,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        max_gpu_seconds=args.max_gpu_seconds,
        gradient_checkpointing=not args.no_grad_checkpointing,
        verify_file_hashes=not args.allow_unverified_dev_hashes,
        save_delta_bundle=args.save_delta_bundle,
        from_delta_bundle=args.from_delta_bundle,
        gram_cache_path=args.gram_cache,
        require_gram_cache_hit=bool(args.require_gram_cache_hit),
    )
    receipt = train_and_materialize_clone(
        parent_dir=args.parent_dir,
        clone_dir=args.clone_dir,
        edit_plan=plan,
        dataset_path=args.dataset,
        anchor_path=args.anchors,
        config=cfg,
        overwrite_clone=args.overwrite_clone,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
