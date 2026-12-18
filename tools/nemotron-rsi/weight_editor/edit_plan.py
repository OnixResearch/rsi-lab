"""EditPlan v1 schema, NemotronH architecture invariants, and strict validator.

Executable JSON specification authored by either the Neon bootstrap swarm or
Nemotron-3.5-Lightning itself during autonomous forked-clone RSI.

Architecture source of truth (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`):
- 52 layers: ``MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME``
  - 6 Attention layers (`*`): 5, 12, 19, 26, 33, 42
    (`q_proj`, `k_proj`, `v_proj`, `o_proj`; hidden=2688, heads=32, kv_heads=2, head_dim=128)
  - 23 Mamba-2 layers (`M`): 0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32,
    35, 37, 39, 41, 44, 46, 48, 50 (`in_proj`, `out_proj`)
  - 23 MoE layers (`E`): 1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34,
    36, 38, 40, 43, 45, 47, 49, 51
    (`shared_experts.{up_proj,down_proj}` inter=3712;
     `experts.{0..127}.{up_proj,down_proj}` inter=1856)
- Strictly frozen tensors (hard-rejected):
  `mtp.*`, `backbone.embeddings.*`, `lm_head.*`, and all `*norm*` weights
  (plus Mamba scalar/state params `A_log`, `D`, `conv1d`, `dt_bias` and router bias).
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "edit_plan.v1"

# Exact verified Nemotron-3.5-Lightning-30B-A3B-BF16 hybrid layout (52 layers).
HYBRID_OVERRIDE_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
NUM_LAYERS = len(HYBRID_OVERRIDE_PATTERN)
ATTN_LAYERS: tuple[int, ...] = tuple(
    i for i, ch in enumerate(HYBRID_OVERRIDE_PATTERN) if ch == "*"
)
MAMBA_LAYERS: tuple[int, ...] = tuple(
    i for i, ch in enumerate(HYBRID_OVERRIDE_PATTERN) if ch == "M"
)
MOE_LAYERS: tuple[int, ...] = tuple(
    i for i, ch in enumerate(HYBRID_OVERRIDE_PATTERN) if ch == "E"
)

assert NUM_LAYERS == 52, f"Expected 52 layers, got {NUM_LAYERS}"
assert ATTN_LAYERS == (5, 12, 19, 26, 33, 42), f"Unexpected attn layers: {ATTN_LAYERS}"
assert len(MAMBA_LAYERS) == 23, f"Expected 23 Mamba layers, got {len(MAMBA_LAYERS)}"
assert len(MOE_LAYERS) == 23, f"Expected 23 MoE layers, got {len(MOE_LAYERS)}"

HIDDEN_SIZE = 2688
NUM_ATTENTION_HEADS = 32
NUM_KEY_VALUE_HEADS = 2
HEAD_DIM = 128
SHARED_EXPERT_INTERMEDIATE_SIZE = 3712
ROUTED_EXPERT_INTERMEDIATE_SIZE = 1856
NUM_ROUTED_EXPERTS = 128
NUM_SAFETENSORS_SHARDS = 14

VALID_TARGET_PRESETS: tuple[str, ...] = (
    "attn_o_proj",
    "attn_all",
    "upper_mamba_out",
    "upper_shared_experts",
    "routed_experts_topk",
    "hybrid_surgical",
)

# Hard global safety ceilings (cannot be bypassed by any EditPlan).
HARD_MAX_MERGE_SCALE = 1.0
HARD_MAX_DELTA_FROB_BUDGET = 10.0
HARD_MAX_REL_PARAM_DRIFT = 0.25
HARD_MAX_LORA_RANK = 128
HARD_MAX_LORA_ALPHA = 512.0
HARD_MAX_PNULL_ROWS = 256
HARD_MAX_GUARD_LOSS_RATE = 0.25

# Exact editable weight suffixes by layer kind.
ATTN_EDITABLE_PROJS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MAMBA_EDITABLE_PROJS: tuple[str, ...] = ("in_proj", "out_proj")
MOE_SHARED_EDITABLE_PROJS: tuple[str, ...] = (
    "shared_experts.up_proj",
    "shared_experts.down_proj",
)
MOE_ROUTED_EDITABLE_PROJS: tuple[str, ...] = ("up_proj", "down_proj")

# Regexes matching concrete editable NemotronH tensor names.
_RE_ATTN_TENSOR = re.compile(
    r"^backbone\.layers\.(\d+)\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_RE_MAMBA_TENSOR = re.compile(
    r"^backbone\.layers\.(\d+)\.mixer\.(in_proj|out_proj)\.weight$"
)
_RE_MOE_SHARED_TENSOR = re.compile(
    r"^backbone\.layers\.(\d+)\.mixer\.shared_experts\.(up_proj|down_proj)\.weight$"
)
_RE_MOE_ROUTED_TENSOR = re.compile(
    r"^backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$"
)

# Frozen tensor signatures (checked BEFORE anything else, case-insensitive).
_FROZEN_SUBSTRINGS: tuple[str, ...] = (
    "mtp.",
    ".mtp.",
    "embeddings",
    "embed_tokens",
    "lm_head",
    "norm",
    "a_log",
    "conv1d",
    "dt_bias",
    "e_score_correction_bias",
    "gate.weight",
)

_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RE_PLAN_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_RE_FROZEN_MAMBA_D = re.compile(r"(^|\.)d($|\.)", re.IGNORECASE)


class EditPlanValidationError(ValueError):
    """Structured validation error carrying an exact machine-checkable error code."""

    def __init__(self, code: str, message: str, errors: Sequence[tuple[str, str]] = ()) -> None:
        self.code = code
        self.errors: list[tuple[str, str]] = list(errors) if errors else [(code, message)]
        detail = "; ".join(f"[{c}] {m}" for c, m in self.errors)
        super().__init__(detail)


def layer_kind(layer_idx: int) -> str:
    """Return ``'attn'``, ``'mamba'``, or ``'moe'`` for a valid 0..51 layer index."""
    if not isinstance(layer_idx, int) or isinstance(layer_idx, bool) or not (0 <= layer_idx < NUM_LAYERS):
        raise EditPlanValidationError(
            "E_INVALID_LAYER_INDEX",
            f"Layer index {layer_idx!r} out of range 0..{NUM_LAYERS - 1}",
        )
    ch = HYBRID_OVERRIDE_PATTERN[layer_idx]
    if ch == "*":
        return "attn"
    if ch == "M":
        return "mamba"
    return "moe"


def is_frozen_tensor_name(name: str) -> tuple[bool, str]:
    """Return ``(True, reason)`` if ``name`` matches any strictly frozen tensor rule."""
    if not isinstance(name, str) or not name.strip():
        return True, "Empty or non-string tensor name"
    low = name.strip().lower()
    if low.startswith("mtp") or ".mtp." in low:
        return True, f"MTP tensor '{name}' is strictly frozen"
    for tok in _FROZEN_SUBSTRINGS:
        if tok in low:
            return True, f"Frozen component '{tok}' in tensor/pattern '{name}' is strictly forbidden"
    if _RE_FROZEN_MAMBA_D.search(name):
        return True, f"Mamba skip parameter 'D' in '{name}' is strictly frozen"
    return False, ""


def validate_tensor_name_allowed(name: str) -> None:
    """Validate that a concrete tensor name is an authorized editable NemotronH weight.

    Raises ``EditPlanValidationError`` with exact code ``E_FROZEN_TENSOR``,
    ``E_INVALID_LAYER_INDEX``, ``E_LAYER_TYPE_MISMATCH``, or ``E_INVALID_EXPERT_ID``.
    """
    frozen, reason = is_frozen_tensor_name(name)
    if frozen:
        raise EditPlanValidationError("E_FROZEN_TENSOR", reason)

    m = _RE_ATTN_TENSOR.match(name)
    if m:
        layer_idx = int(m.group(1))
        if not (0 <= layer_idx < NUM_LAYERS):
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX", f"Layer {layer_idx} out of range in '{name}'"
            )
        if layer_kind(layer_idx) != "attn":
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"Attention weight '{name}' targets non-attention ({layer_kind(layer_idx)}) layer {layer_idx}",
            )
        return

    m = _RE_MAMBA_TENSOR.match(name)
    if m:
        layer_idx = int(m.group(1))
        if not (0 <= layer_idx < NUM_LAYERS):
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX", f"Layer {layer_idx} out of range in '{name}'"
            )
        if layer_kind(layer_idx) != "mamba":
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"Mamba-2 weight '{name}' targets non-Mamba ({layer_kind(layer_idx)}) layer {layer_idx}",
            )
        return

    m = _RE_MOE_SHARED_TENSOR.match(name)
    if m:
        layer_idx = int(m.group(1))
        if not (0 <= layer_idx < NUM_LAYERS):
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX", f"Layer {layer_idx} out of range in '{name}'"
            )
        if layer_kind(layer_idx) != "moe":
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"MoE shared expert weight '{name}' targets non-MoE ({layer_kind(layer_idx)}) layer {layer_idx}",
            )
        return

    m = _RE_MOE_ROUTED_TENSOR.match(name)
    if m:
        layer_idx = int(m.group(1))
        expert_id = int(m.group(2))
        if not (0 <= layer_idx < NUM_LAYERS):
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX", f"Layer {layer_idx} out of range in '{name}'"
            )
        if layer_kind(layer_idx) != "moe":
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"MoE routed expert weight '{name}' targets non-MoE ({layer_kind(layer_idx)}) layer {layer_idx}",
            )
        if not (0 <= expert_id < NUM_ROUTED_EXPERTS):
            raise EditPlanValidationError(
                "E_INVALID_EXPERT_ID",
                f"Routed expert id {expert_id} out of range 0..{NUM_ROUTED_EXPERTS - 1} in '{name}'",
            )
        return

    raise EditPlanValidationError(
        "E_FROZEN_TENSOR",
        f"Tensor '{name}' is outside the authorized editable NemotronH linear-weight allowlist",
    )


def _normalize_routed_expert_ids(
    raw: Mapping[Any, Sequence[int]] | None,
) -> dict[str, list[int]] | None:
    if raw is None:
        return None
    normalized: dict[str, list[int]] = {}
    for k, v in raw.items():
        ks = str(k)
        normalized[ks] = [int(x) if not isinstance(x, bool) else x for x in v]  # type: ignore[misc]
    return normalized


@dataclass
class EditPlan:
    """Executable weight-space edit specification (EditPlan v1)."""

    plan_id: str
    parent_model_sha256: str
    target_preset: str
    layer_indices: list[int]
    target_tensor_patterns: list[str]
    dataset_sha256: str
    anchor_set_sha256: str
    routed_expert_ids: dict[str, list[int]] | None = None
    lora_rank: int = 8
    lora_alpha: float = 16.0
    merge_scale: float = 0.5
    pnull_energy_keep: float = 0.90
    pnull_max_rows: int = 16
    max_delta_frob_budget: float = 2.0
    max_rel_param_drift: float = 0.05
    guard_min_net_gain: float = 1.0
    guard_max_loss_rate: float = 0.10
    schema_version: str = SCHEMA_VERSION
    author: str = "nemotron"
    notes: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.routed_expert_ids, Mapping):
            self.routed_expert_ids = {
                str(k): list(v) if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else v  # type: ignore[misc]
                for k, v in self.routed_expert_ids.items()
            }

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if d["routed_expert_ids"] is not None:
            d["routed_expert_ids"] = {
                str(k): sorted(int(x) for x in v)
                for k, v in sorted(d["routed_expert_ids"].items(), key=lambda kv: int(kv[0]))
            }
        return d

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    def sha256(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EditPlan":
        required = (
            "plan_id",
            "parent_model_sha256",
            "target_preset",
            "layer_indices",
            "target_tensor_patterns",
            "dataset_sha256",
            "anchor_set_sha256",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise EditPlanValidationError(
                "E_MISSING_FIELD",
                f"Missing required EditPlan fields: {', '.join(missing)}",
            )
        known_fields = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data.keys()) - known_fields)
        if unknown:
            raise EditPlanValidationError(
                "E_UNKNOWN_FIELD",
                f"Unknown EditPlan fields: {', '.join(unknown)}",
            )
        kwargs: dict[str, Any] = dict(data)
        if "routed_expert_ids" in kwargs and kwargs["routed_expert_ids"] is not None:
            if not isinstance(kwargs["routed_expert_ids"], Mapping):
                raise EditPlanValidationError(
                    "E_INVALID_EXPERT_ID",
                    "routed_expert_ids must be a mapping of layer_idx -> list[int]",
                )
            kwargs["routed_expert_ids"] = _normalize_routed_expert_ids(
                kwargs["routed_expert_ids"]
            )
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path, *, validate: bool = True) -> "EditPlan":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise EditPlanValidationError(
                "E_INVALID_SCHEMA", "EditPlan JSON root must be an object"
            )
        plan = cls.from_dict(raw)
        if validate:
            validate_edit_plan(plan)
        return plan

    def resolve_target_tensors(
        self, available_tensors: Iterable[str] | None = None
    ) -> list[str]:
        """Resolve all concrete editable NemotronH tensor names targeted by this plan.

        Supports:
        - Exact tensor names (`backbone.layers.42.mixer.o_proj.weight`)
        - `{L}` layer placeholder (`backbone.layers.{L}.mixer.o_proj.weight`)
        - `{L}` and `{E}` placeholders (`backbone.layers.{L}.mixer.experts.{E}.down_proj.weight`)
        - `*` wildcard in layer position (`backbone.layers.*.mixer.o_proj.weight`),
          which expands strictly over compatible layers in `self.layer_indices`.

        If `available_tensors` is given, filters to tensors present in that collection
        (while failing closed if any matched tensor is frozen or if zero tensors match).
        """
        candidates: list[str] = []
        seen: set[str] = set()

        def _add_if_valid(name: str) -> None:
            validate_tensor_name_allowed(name)
            if name not in seen:
                seen.add(name)
                candidates.append(name)

        avail_list = list(available_tensors) if available_tensors is not None else None
        avail_set = set(avail_list) if avail_list is not None else None

        for pat in self.target_tensor_patterns:
            _validate_pattern_safe(pat)

            if "{L}" in pat or "{E}" in pat:
                if "{E}" in pat:
                    if not self.routed_expert_ids:
                        raise EditPlanValidationError(
                            "E_MISSING_EXPERT_IDS",
                            f"Pattern '{pat}' requires routed_expert_ids",
                        )
                    for layer_idx in self.layer_indices:
                        if layer_kind(layer_idx) != "moe":
                            continue
                        exps = self.routed_expert_ids.get(str(layer_idx), [])
                        for eid in exps:
                            name = pat.replace("{L}", str(layer_idx)).replace("{E}", str(eid))
                            _add_if_valid(name)
                else:
                    for layer_idx in self.layer_indices:
                        name = pat.replace("{L}", str(layer_idx))
                        if _pattern_matches_layer_kind(name, layer_idx):
                            _add_if_valid(name)
            elif "*" in pat or "?" in pat or "[" in pat:
                # Expand against the canonical NemotronH editable tensor universe restricted to layer_indices.
                universe = _canonical_editable_universe(self.layer_indices, self.routed_expert_ids)
                matched_any = False
                for name in universe:
                    if fnmatch.fnmatchcase(name, pat):
                        _add_if_valid(name)
                        matched_any = True
                if not matched_any:
                    raise EditPlanValidationError(
                        "E_EMPTY_TARGETS",
                        f"Pattern '{pat}' matched zero authorized editable tensors on layers {self.layer_indices}",
                    )
            else:
                _add_if_valid(pat)

        if avail_set is not None:
            resolved = [t for t in candidates if t in avail_set]
            if not resolved:
                raise EditPlanValidationError(
                    "E_EMPTY_TARGETS",
                    "EditPlan resolved to 0 tensors present in the target checkpoint",
                )
            return sorted(resolved)

        if not candidates:
            raise EditPlanValidationError(
                "E_EMPTY_TARGETS",
                "EditPlan resolved to 0 editable tensors",
            )
        return sorted(candidates)


def _pattern_matches_layer_kind(concrete_name: str, layer_idx: int) -> bool:
    kind = layer_kind(layer_idx)
    if _RE_ATTN_TENSOR.match(concrete_name):
        return kind == "attn"
    if _RE_MAMBA_TENSOR.match(concrete_name):
        return kind == "mamba"
    if _RE_MOE_SHARED_TENSOR.match(concrete_name) or _RE_MOE_ROUTED_TENSOR.match(concrete_name):
        return kind == "moe"
    return False


def _canonical_editable_universe(
    layer_indices: Sequence[int],
    routed_expert_ids: Mapping[str, Sequence[int]] | None,
) -> list[str]:
    out: list[str] = []
    for layer_idx in layer_indices:
        kind = layer_kind(layer_idx)
        if kind == "attn":
            for proj in ATTN_EDITABLE_PROJS:
                out.append(f"backbone.layers.{layer_idx}.mixer.{proj}.weight")
        elif kind == "mamba":
            for proj in MAMBA_EDITABLE_PROJS:
                out.append(f"backbone.layers.{layer_idx}.mixer.{proj}.weight")
        else:
            for proj in MOE_SHARED_EDITABLE_PROJS:
                out.append(f"backbone.layers.{layer_idx}.mixer.{proj}.weight")
            if routed_expert_ids and str(layer_idx) in routed_expert_ids:
                for eid in routed_expert_ids[str(layer_idx)]:
                    for proj in MOE_ROUTED_EDITABLE_PROJS:
                        out.append(
                            f"backbone.layers.{layer_idx}.mixer.experts.{eid}.{proj}.weight"
                        )
    return out


_ALLOWED_PATTERN_SUFFIXES: tuple[str, ...] = (
    ".mixer.q_proj.weight",
    ".mixer.k_proj.weight",
    ".mixer.v_proj.weight",
    ".mixer.o_proj.weight",
    ".mixer.in_proj.weight",
    ".mixer.out_proj.weight",
    ".mixer.shared_experts.up_proj.weight",
    ".mixer.shared_experts.down_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def _validate_pattern_safe(pattern: str) -> None:
    if not isinstance(pattern, str) or not pattern.strip():
        raise EditPlanValidationError("E_EMPTY_TARGETS", "Empty target_tensor_pattern")
    frozen, reason = is_frozen_tensor_name(pattern)
    if frozen:
        raise EditPlanValidationError("E_FROZEN_TENSOR", reason)
    if not pattern.startswith("backbone.layers."):
        raise EditPlanValidationError(
            "E_FROZEN_TENSOR",
            f"Pattern '{pattern}' must be scoped under 'backbone.layers.' (cannot target root/MTP/embeddings/lm_head)",
        )
    if not any(pattern.endswith(suf) for suf in _ALLOWED_PATTERN_SUFFIXES):
        raise EditPlanValidationError(
            "E_FROZEN_TENSOR",
            f"Pattern '{pattern}' must end with an explicit editable linear weight suffix "
            f"(e.g. .o_proj.weight, .out_proj.weight, .up_proj.weight, .down_proj.weight)",
        )
    # Disallow broad wildcard over expert IDs (must specify explicit routed_expert_ids).
    if ".experts.*." in pattern:
        raise EditPlanValidationError(
            "E_INVALID_EXPERT_ID",
            f"Wildcard over all 128 experts in '{pattern}' is forbidden; use '{{E}}' with explicit routed_expert_ids",
        )


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_edit_plan(plan: EditPlan) -> list[str]:
    """Strictly validate an ``EditPlan`` and return its resolved target tensor list.

    Raises ``EditPlanValidationError`` with an exact ``E_*`` code on any violation.
    """
    if plan.schema_version != SCHEMA_VERSION:
        raise EditPlanValidationError(
            "E_INVALID_SCHEMA",
            f"Expected schema_version='{SCHEMA_VERSION}', got {plan.schema_version!r}",
        )

    if not isinstance(plan.plan_id, str) or not _RE_PLAN_ID.match(plan.plan_id):
        raise EditPlanValidationError(
            "E_INVALID_PLAN_ID",
            f"Invalid plan_id {plan.plan_id!r}; must match {_RE_PLAN_ID.pattern}",
        )

    for field_name in ("parent_model_sha256", "dataset_sha256", "anchor_set_sha256"):
        val = getattr(plan, field_name)
        if not isinstance(val, str) or not _RE_SHA256.match(val):
            raise EditPlanValidationError(
                "E_INVALID_HASH",
                f"{field_name} must be a 64-character lowercase hex SHA-256 digest, got {val!r}",
            )

    if plan.target_preset not in VALID_TARGET_PRESETS:
        raise EditPlanValidationError(
            "E_INVALID_PRESET",
            f"Invalid target_preset {plan.target_preset!r}; expected one of {VALID_TARGET_PRESETS}",
        )

    if not isinstance(plan.layer_indices, list) or not plan.layer_indices:
        raise EditPlanValidationError(
            "E_INVALID_LAYER_INDEX", "layer_indices must be a non-empty list of layer indices"
        )
    seen_layers: set[int] = set()
    for idx in plan.layer_indices:
        if not _is_int(idx) or not (0 <= idx < NUM_LAYERS):
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX",
                f"Layer index {idx!r} out of range 0..{NUM_LAYERS - 1}",
            )
        if idx in seen_layers:
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX", f"Duplicate layer index {idx} in layer_indices"
            )
        seen_layers.add(idx)

    if not isinstance(plan.target_tensor_patterns, list) or not plan.target_tensor_patterns:
        raise EditPlanValidationError(
            "E_EMPTY_TARGETS", "target_tensor_patterns must be a non-empty list"
        )
    for pat in plan.target_tensor_patterns:
        _validate_pattern_safe(pat)

    # Validate routed_expert_ids.
    uses_routed = plan.target_preset == "routed_experts_topk" or any(
        ".experts." in p for p in plan.target_tensor_patterns
    )
    if uses_routed and not plan.routed_expert_ids:
        raise EditPlanValidationError(
            "E_MISSING_EXPERT_IDS",
            "routed_expert_ids is required for routed_experts_topk or '.experts.' patterns",
        )
    if plan.routed_expert_ids is not None:
        if not isinstance(plan.routed_expert_ids, dict):
            raise EditPlanValidationError(
                "E_INVALID_EXPERT_ID", "routed_expert_ids must be a dict mapping layer -> expert IDs"
            )
        for k, exp_list in plan.routed_expert_ids.items():
            try:
                l_idx = int(k)
            except (TypeError, ValueError) as exc:
                raise EditPlanValidationError(
                    "E_INVALID_LAYER_INDEX", f"Non-integer routed_expert_ids layer key {k!r}"
                ) from exc
            if not (0 <= l_idx < NUM_LAYERS):
                raise EditPlanValidationError(
                    "E_INVALID_LAYER_INDEX", f"routed_expert_ids layer {l_idx} out of range"
                )
            if layer_kind(l_idx) != "moe":
                raise EditPlanValidationError(
                    "E_LAYER_TYPE_MISMATCH",
                    f"routed_expert_ids layer {l_idx} is '{layer_kind(l_idx)}', not 'moe'",
                )
            if l_idx not in seen_layers:
                raise EditPlanValidationError(
                    "E_INVALID_LAYER_INDEX",
                    f"routed_expert_ids layer {l_idx} is not listed in layer_indices",
                )
            if not isinstance(exp_list, list) or not exp_list:
                raise EditPlanValidationError(
                    "E_INVALID_EXPERT_ID",
                    f"routed_expert_ids[{k!r}] must be a non-empty list of ints",
                )
            seen_e: set[int] = set()
            for eid in exp_list:
                if not _is_int(eid) or not (0 <= eid < NUM_ROUTED_EXPERTS):
                    raise EditPlanValidationError(
                        "E_INVALID_EXPERT_ID",
                        f"Expert id {eid!r} for layer {l_idx} out of range 0..{NUM_ROUTED_EXPERTS - 1}",
                    )
                if eid in seen_e:
                    raise EditPlanValidationError(
                        "E_INVALID_EXPERT_ID",
                        f"Duplicate expert id {eid} for layer {l_idx}",
                    )
                seen_e.add(eid)

    # LoRA parameters.
    if not _is_int(plan.lora_rank) or not (1 <= plan.lora_rank <= HARD_MAX_LORA_RANK):
        raise EditPlanValidationError(
            "E_INVALID_LORA_PARAM",
            f"lora_rank must be an integer in 1..{HARD_MAX_LORA_RANK}, got {plan.lora_rank!r}",
        )
    if not _is_finite_number(plan.lora_alpha) or not (0.0 < float(plan.lora_alpha) <= HARD_MAX_LORA_ALPHA):
        raise EditPlanValidationError(
            "E_INVALID_LORA_PARAM",
            f"lora_alpha must be in (0, {HARD_MAX_LORA_ALPHA}], got {plan.lora_alpha!r}",
        )

    # WiSE-FT merge scale invariant: strictly in (0, 1.0].
    if not _is_finite_number(plan.merge_scale) or not (0.0 < float(plan.merge_scale) <= HARD_MAX_MERGE_SCALE):
        raise EditPlanValidationError(
            "E_UNSAFE_MERGE_SCALE",
            f"merge_scale must be in (0.0, {HARD_MAX_MERGE_SCALE}], got {plan.merge_scale!r}",
        )

    # P_null parameters.
    if not _is_finite_number(plan.pnull_energy_keep) or not (0.0 <= float(plan.pnull_energy_keep) <= 1.0):
        raise EditPlanValidationError(
            "E_INVALID_PNULL_PARAM",
            f"pnull_energy_keep must be in [0.0, 1.0], got {plan.pnull_energy_keep!r}",
        )
    if not _is_int(plan.pnull_max_rows) or not (0 <= plan.pnull_max_rows <= HARD_MAX_PNULL_ROWS):
        raise EditPlanValidationError(
            "E_INVALID_PNULL_PARAM",
            f"pnull_max_rows must be an integer in 0..{HARD_MAX_PNULL_ROWS}, got {plan.pnull_max_rows!r}",
        )

    # Hard displacement safety caps.
    if not _is_finite_number(plan.max_delta_frob_budget) or not (
        0.0 < float(plan.max_delta_frob_budget) <= HARD_MAX_DELTA_FROB_BUDGET
    ):
        raise EditPlanValidationError(
            "E_EXCEEDS_FROB_BUDGET",
            f"max_delta_frob_budget must be in (0.0, {HARD_MAX_DELTA_FROB_BUDGET}], "
            f"got {plan.max_delta_frob_budget!r}",
        )
    if not _is_finite_number(plan.max_rel_param_drift) or not (
        0.0 < float(plan.max_rel_param_drift) <= HARD_MAX_REL_PARAM_DRIFT
    ):
        raise EditPlanValidationError(
            "E_EXCEEDS_REL_DRIFT",
            f"max_rel_param_drift must be in (0.0, {HARD_MAX_REL_PARAM_DRIFT}], "
            f"got {plan.max_rel_param_drift!r}",
        )

    # Promotion guardrails.
    if not _is_finite_number(plan.guard_min_net_gain) or float(plan.guard_min_net_gain) < 0.0:
        raise EditPlanValidationError(
            "E_INVALID_GUARD_PARAM",
            f"guard_min_net_gain must be >= 0.0, got {plan.guard_min_net_gain!r}",
        )
    if not _is_finite_number(plan.guard_max_loss_rate) or not (
        0.0 <= float(plan.guard_max_loss_rate) <= HARD_MAX_GUARD_LOSS_RATE
    ):
        raise EditPlanValidationError(
            "E_INVALID_GUARD_PARAM",
            f"guard_max_loss_rate must be in [0.0, {HARD_MAX_GUARD_LOSS_RATE}], "
            f"got {plan.guard_max_loss_rate!r}",
        )

    # Preset-to-layer coherence checks.
    if plan.target_preset in ("attn_o_proj", "attn_all"):
        bad = [l for l in plan.layer_indices if layer_kind(l) != "attn"]
        if bad:
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"Preset '{plan.target_preset}' requires attention layers {ATTN_LAYERS}, got non-attn {bad}",
            )
    elif plan.target_preset == "upper_mamba_out":
        bad = [l for l in plan.layer_indices if layer_kind(l) != "mamba"]
        if bad:
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"Preset 'upper_mamba_out' requires Mamba-2 layers, got non-Mamba {bad}",
            )
    elif plan.target_preset in ("upper_shared_experts", "routed_experts_topk"):
        bad = [l for l in plan.layer_indices if layer_kind(l) != "moe"]
        if bad:
            raise EditPlanValidationError(
                "E_LAYER_TYPE_MISMATCH",
                f"Preset '{plan.target_preset}' requires MoE layers, got non-MoE {bad}",
            )

    # Resolve all concrete targets and verify every resolved tensor passes all invariants.
    resolved = plan.resolve_target_tensors()
    # Ensure every explicitly listed concrete tensor's layer index is covered by layer_indices.
    for name in resolved:
        m = re.match(r"^backbone\.layers\.(\d+)\.", name)
        if m and int(m.group(1)) not in seen_layers:
            raise EditPlanValidationError(
                "E_INVALID_LAYER_INDEX",
                f"Resolved tensor '{name}' targets layer {m.group(1)} not in layer_indices={plan.layer_indices}",
            )
    return resolved


def build_preset_plan(
    *,
    plan_id: str,
    target_preset: str,
    parent_model_sha256: str,
    dataset_sha256: str,
    anchor_set_sha256: str,
    layer_indices: Sequence[int] | None = None,
    routed_expert_ids: Mapping[int | str, Sequence[int]] | None = None,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    merge_scale: float = 0.5,
    pnull_energy_keep: float = 0.90,
    pnull_max_rows: int = 16,
    max_delta_frob_budget: float = 2.0,
    max_rel_param_drift: float = 0.05,
    guard_min_net_gain: float = 1.0,
    guard_max_loss_rate: float = 0.10,
    author: str = "nemotron",
    notes: str = "",
) -> EditPlan:
    """Construct and strictly validate an ``EditPlan`` from one of the 6 standard presets."""
    if target_preset == "attn_o_proj":
        layers = list(layer_indices) if layer_indices is not None else list(ATTN_LAYERS)
        patterns = ["backbone.layers.{L}.mixer.o_proj.weight"]
        experts = None
    elif target_preset == "attn_all":
        layers = list(layer_indices) if layer_indices is not None else list(ATTN_LAYERS)
        patterns = [
            "backbone.layers.{L}.mixer.q_proj.weight",
            "backbone.layers.{L}.mixer.k_proj.weight",
            "backbone.layers.{L}.mixer.v_proj.weight",
            "backbone.layers.{L}.mixer.o_proj.weight",
        ]
        experts = None
    elif target_preset == "upper_mamba_out":
        layers = (
            list(layer_indices)
            if layer_indices is not None
            else [l for l in MAMBA_LAYERS if l >= 32]
        )
        patterns = ["backbone.layers.{L}.mixer.out_proj.weight"]
        experts = None
    elif target_preset == "upper_shared_experts":
        layers = (
            list(layer_indices)
            if layer_indices is not None
            else [l for l in MOE_LAYERS if l >= 34]
        )
        patterns = [
            "backbone.layers.{L}.mixer.shared_experts.up_proj.weight",
            "backbone.layers.{L}.mixer.shared_experts.down_proj.weight",
        ]
        experts = None
    elif target_preset == "routed_experts_topk":
        layers = (
            list(layer_indices)
            if layer_indices is not None
            else [43, 45, 47, 49, 51]
        )
        experts = (
            _normalize_routed_expert_ids(routed_expert_ids)
            if routed_expert_ids is not None
            else {str(l): [0, 1, 2, 3] for l in layers}
        )
        patterns = [
            "backbone.layers.{L}.mixer.experts.{E}.up_proj.weight",
            "backbone.layers.{L}.mixer.experts.{E}.down_proj.weight",
        ]
    elif target_preset == "hybrid_surgical":
        default_layers = sorted(
            [26, 33, 42]
            + [l for l in MAMBA_LAYERS if l >= 39]
            + [l for l in MOE_LAYERS if l >= 40]
        )
        layers = list(layer_indices) if layer_indices is not None else default_layers
        patterns = [
            "backbone.layers.{L}.mixer.o_proj.weight",
            "backbone.layers.{L}.mixer.out_proj.weight",
            "backbone.layers.{L}.mixer.shared_experts.down_proj.weight",
        ]
        experts = _normalize_routed_expert_ids(routed_expert_ids)
        if experts:
            patterns.append("backbone.layers.{L}.mixer.experts.{E}.down_proj.weight")
    else:
        raise EditPlanValidationError(
            "E_INVALID_PRESET",
            f"Unknown preset {target_preset!r}; expected one of {VALID_TARGET_PRESETS}",
        )

    plan = EditPlan(
        plan_id=plan_id,
        parent_model_sha256=parent_model_sha256,
        target_preset=target_preset,
        layer_indices=layers,
        target_tensor_patterns=patterns,
        routed_expert_ids=experts,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        merge_scale=merge_scale,
        pnull_energy_keep=pnull_energy_keep,
        pnull_max_rows=pnull_max_rows,
        max_delta_frob_budget=max_delta_frob_budget,
        max_rel_param_drift=max_rel_param_drift,
        dataset_sha256=dataset_sha256,
        anchor_set_sha256=anchor_set_sha256,
        guard_min_net_gain=guard_min_net_gain,
        guard_max_loss_rate=guard_max_loss_rate,
        author=author,
        notes=notes,
    )
    validate_edit_plan(plan)
    return plan


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nemotron-3.5 EditPlan v1 validator & preset builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate an EditPlan v1 JSON file")
    p_val.add_argument("plan_path", type=Path)

    p_gen = sub.add_parser("build-preset", help="Generate a validated EditPlan v1 preset JSON")
    p_gen.add_argument("--plan-id", required=True)
    p_gen.add_argument("--preset", required=True, choices=VALID_TARGET_PRESETS)
    p_gen.add_argument("--parent-sha256", required=True)
    p_gen.add_argument("--dataset-sha256", required=True)
    p_gen.add_argument("--anchor-sha256", required=True)
    p_gen.add_argument("--merge-scale", type=float, default=0.5)
    p_gen.add_argument("--lora-rank", type=int, default=8)
    p_gen.add_argument("--lora-alpha", type=float, default=16.0)
    p_gen.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        try:
            plan = EditPlan.load(args.plan_path, validate=True)
            targets = plan.resolve_target_tensors()
            print(
                json.dumps(
                    {
                        "status": "VALID",
                        "plan_id": plan.plan_id,
                        "plan_sha256": plan.sha256(),
                        "target_preset": plan.target_preset,
                        "num_target_tensors": len(targets),
                        "merge_scale": plan.merge_scale,
                        "pnull_energy_keep": plan.pnull_energy_keep,
                        "pnull_max_rows": plan.pnull_max_rows,
                        "max_delta_frob_budget": plan.max_delta_frob_budget,
                    },
                    indent=2,
                )
            )
            return 0
        except EditPlanValidationError as exc:
            print(
                json.dumps({"status": "REJECTED", "error_code": exc.code, "detail": str(exc)}, indent=2),
                file=sys.stderr,
            )
            return 2
    elif args.cmd == "build-preset":
        plan = build_preset_plan(
            plan_id=args.plan_id,
            target_preset=args.preset,
            parent_model_sha256=args.parent_sha256,
            dataset_sha256=args.dataset_sha256,
            anchor_set_sha256=args.anchor_sha256,
            merge_scale=args.merge_scale,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
        )
        if args.out is not None:
            plan.save(args.out)
        else:
            sys.stdout.write(plan.to_json())
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
