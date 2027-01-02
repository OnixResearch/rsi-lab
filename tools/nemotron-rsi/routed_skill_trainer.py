"""Single-Load Multi-Cluster PEFT LoRA Trainer for `Nemotron-RoutedSkill-RSI-v1`.

Loads `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` ONCE per stage (`low_cpu_mem_usage=True`,
`max_memory={0: "80GiB", "cpu": "24GiB"}`, `offload_buffers=True`, gradient checkpointing active
with `model.train()` + `use_cache=False` + sliced fused `F.cross_entropy`), attaches standard
`nn.Linear` PEFT LoRA adapters strictly to locked upper `layers >= 26` targets:
  - Attention layers `[26, 33, 42]`: `mixer.{q_proj, k_proj, v_proj, o_proj}`
  - Upper MoE shared experts `[27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]`:
    `mixer.shared_experts.{up_proj, down_proj}`

Exports standard 2-file PEFT format (`adapter_config.json` + `adapter_model.safetensors`,
~6.7 MB BF16 per cluster) natively served by `vllm serve --enable-lora --max-loras 12 --max-lora-rank 16`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Callable, Mapping, Sequence


class RoutedSkillTrainError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


MODEL_ARCH_NEMOTRON = "nemotron_moe_surgical"
MODEL_ARCH_NEMOTRON_FULL = "nemotron_moe_full_mamba_shared"
MODEL_ARCH_QWEN4 = "qwen4_moe_fp8"
SUPPORTED_TRAINER_ARCHS: frozenset[str] = frozenset(
    {MODEL_ARCH_NEMOTRON, MODEL_ARCH_NEMOTRON_FULL, MODEL_ARCH_QWEN4}
)

LOCKED_ATTN_LAYERS: frozenset[int] = frozenset({26, 33, 42})
LOCKED_SHARED_MOE_LAYERS: frozenset[int] = frozenset({27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51})
LOCKED_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")

# Expanded full-depth Nemotron-3.5-Lightning-30B-A3B LoRA targets (93 unpacked vLLM-native linear modules):
#   - All 6 Attention layers [5, 12, 19, 26, 33, 42]: mixer.{q_proj, k_proj, v_proj, o_proj} (24 modules)
#   - All 23 Shared-Expert MLP layers: mixer.shared_experts.{up_proj, down_proj} (46 modules)
#   - All 23 Mamba-2 layers: unpacked RowParallelLinear mixer.out_proj (23 modules; skips packed in_proj)
FULL_NEMOTRON_ATTN_LAYERS: frozenset[int] = frozenset({5, 12, 19, 26, 33, 42})
FULL_NEMOTRON_SHARED_MOE_LAYERS: frozenset[int] = frozenset(
    {1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51}
)
FULL_NEMOTRON_MAMBA_LAYERS: frozenset[int] = frozenset(
    {0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50}
)
FULL_NEMOTRON_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "out_proj")

# Qwen4-35B-A3B-FP8 upper native-BF16 LoRA targets (68 modules, 3.69M trainable params at r=16):
#   - Full-attention QSA layers [23, 27, 31, 35, 39]: self_attn.{q,k,v,o}_proj (20 modules)
#   - Upper shared experts [24..39]: mlp.shared_expert.{gate,up,down}_proj (48 modules)
QWEN4_LOCKED_ATTN_LAYERS: frozenset[int] = frozenset({23, 27, 31, 35, 39})
QWEN4_LOCKED_SHARED_MOE_LAYERS: frozenset[int] = frozenset(range(24, 40))
QWEN4_LOCKED_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
QWEN4_SHARED_ONLY_TARGET_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

_RE_ATTN_UPPER = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight$")
_RE_SHARED_UPPER = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.(up_proj|down_proj)\.weight$")
_RE_MAMBA_OUT = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(out_proj)\.weight$")
_RE_QWEN4_ATTN_UPPER = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_RE_QWEN4_SHARED_UPPER = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"
)


def target_modules_for_arch(model_arch: str = MODEL_ARCH_NEMOTRON, *, shared_experts_only: bool = False) -> tuple[str, ...]:
    """Return exact PEFT `target_modules` tuple for the selected model architecture."""
    if model_arch == MODEL_ARCH_NEMOTRON:
        return ("up_proj", "down_proj") if shared_experts_only else LOCKED_TARGET_MODULES
    if model_arch == MODEL_ARCH_NEMOTRON_FULL:
        return ("up_proj", "down_proj") if shared_experts_only else FULL_NEMOTRON_TARGET_MODULES
    if model_arch == MODEL_ARCH_QWEN4:
        return QWEN4_SHARED_ONLY_TARGET_MODULES if shared_experts_only else QWEN4_LOCKED_TARGET_MODULES
    raise RoutedSkillTrainError("E_UNSUPPORTED_MODEL_ARCH", f"Unsupported model_arch={model_arch!r}")


def resolve_locked_peft_targets(
    param_names: Sequence[str],
    *,
    shared_experts_only: bool = False,
    model_arch: str = MODEL_ARCH_NEMOTRON,
) -> list[str]:
    """Return exact sorted module names (without `.weight`) authorized for PEFT LoRA."""
    re_mamba: re.Pattern[str] | None = None
    mb_layers: frozenset[int] = frozenset()
    if model_arch == MODEL_ARCH_NEMOTRON:
        re_shared, sh_layers = _RE_SHARED_UPPER, LOCKED_SHARED_MOE_LAYERS
        re_attn, at_layers = _RE_ATTN_UPPER, LOCKED_ATTN_LAYERS
    elif model_arch == MODEL_ARCH_NEMOTRON_FULL:
        re_shared, sh_layers = _RE_SHARED_UPPER, FULL_NEMOTRON_SHARED_MOE_LAYERS
        re_attn, at_layers = _RE_ATTN_UPPER, FULL_NEMOTRON_ATTN_LAYERS
        re_mamba, mb_layers = _RE_MAMBA_OUT, FULL_NEMOTRON_MAMBA_LAYERS
    elif model_arch == MODEL_ARCH_QWEN4:
        re_shared, sh_layers = _RE_QWEN4_SHARED_UPPER, QWEN4_LOCKED_SHARED_MOE_LAYERS
        re_attn, at_layers = _RE_QWEN4_ATTN_UPPER, QWEN4_LOCKED_ATTN_LAYERS
    else:
        raise RoutedSkillTrainError("E_UNSUPPORTED_MODEL_ARCH", f"Unsupported model_arch={model_arch!r}")

    out: list[str] = []
    for pname in param_names:
        m_sh = re_shared.match(pname)
        if m_sh and int(m_sh.group(1)) in sh_layers:
            out.append(pname[: -len(".weight")])
            continue
        if shared_experts_only:
            continue
        m_at = re_attn.match(pname)
        if m_at and int(m_at.group(1)) in at_layers:
            out.append(pname[: -len(".weight")])
            continue
        if re_mamba is not None:
            m_mb = re_mamba.match(pname)
            if m_mb and int(m_mb.group(1)) in mb_layers:
                out.append(pname[: -len(".weight")])
    return sorted(set(out))


def compute_dynamic_step_cap(
    *,
    requested_steps: int,
    n_unique_samples: int,
    grad_accum: int = 2,
    max_epochs: float = 2.0,
    n_pos_samples: int | None = None,
    has_replay: bool = False,
) -> int:
    """Enforce `<= 2.0`-epoch anti-memorization cap dynamically per cluster (`#570`, `#571`, `#575`).

    When `n_pos_samples` is provided, additionally enforces that positive examples never exceed
    `max_epochs` realized epochs (`pos_steps <= floor(max_epochs * n_pos_samples)`).
    """
    if n_unique_samples <= 0 or requested_steps <= 0:
        return 0
    eff_batch = max(1, int(grad_accum))
    cap = max(1, int(math.ceil((max_epochs * float(n_unique_samples)) / float(eff_batch))))
    if n_pos_samples is not None:
        if n_pos_samples <= 0:
            return 0
        pos_budget = max(1, int(math.floor(max_epochs * float(n_pos_samples))))
        if eff_batch == 1 and has_replay:
            # Alternating pos/replay steps consume ceil(steps / 2) positive draws
            cap_pos = pos_budget * 2
        elif eff_batch >= 2:
            # Even slots are positive draws: ceil(eff_batch / 2) positives per step
            pos_per_step = (eff_batch + 1) // 2
            cap_pos = max(1, pos_budget // pos_per_step)
        else:
            cap_pos = pos_budget
        cap = min(cap, cap_pos)
    return min(int(requested_steps), cap)


def cosine_lr_multiplier(step: int, total_steps: int, warmup_ratio: float = 0.10, min_lr_ratio: float = 0.10) -> float:
    if total_steps <= 1:
        return 1.0
    min_warmup = 2 if total_steps >= 4 else 1
    warmup = min(total_steps - 1, max(min_warmup, int(round(total_steps * warmup_ratio))))
    if step < warmup:
        return float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = max(0.0, min(1.0, prog))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_cluster_schedule(
    *,
    recovered_misses: Sequence[Mapping[str, Any]],
    in_cluster_replay: Sequence[Mapping[str, Any]],
    exact_steps: int,
    grad_accum: int = 2,
    seed: int = 20261206,
    placebo_shuffled: bool = False,
    preserve_replay_order: bool = False,
    replay_every_n_steps: int = 1,
) -> tuple[list[list[Mapping[str, Any]]], float]:
    """Build deterministic 50% recovered-miss / 50% in-cluster-replay micro-batch schedule.

    Returns `(step_batches, verdict_corr)` where `placebo_shuffled=True` deterministically
    deranges completions across different tasks so `abs(verdict_corr) <= 0.10`.
    """
    pos = [dict(r) for r in recovered_misses]
    rep = [dict(r) for r in in_cluster_replay]
    if not pos:
        return [], 0.0
    rng = random.Random(seed)
    verdict_corr = 1.0
    if placebo_shuffled:
        all_rows = pos + rep
        if len(all_rows) < 2:
            raise RoutedSkillTrainError(
                "VOID_PLACEBO_DEGENERATE",
                f"Cannot build deranged placebo schedule with <2 rows (got {len(all_rows)})",
            )
        # If rows are not already pre-deranged cross-cluster by the caller, apply cyclic derangement
        if not all(bool(r.get("placebo_deranged")) for r in all_rows):
            comps = [str(r["completion"]) for r in all_rows]
            shift = 1
            for i, r in enumerate(all_rows):
                r["completion"] = comps[(i + shift) % len(all_rows)]
                r["placebo_deranged"] = True
            pos = all_rows[: len(pos)]
            rep = all_rows[len(pos) :]
        verdict_corr = 0.0

    pool_pos = list(pos)
    pool_rep = list(rep) if rep else list(pos)
    has_rep = len(rep) > 0
    rng.shuffle(pool_pos)
    if not preserve_replay_order:
        rng.shuffle(pool_rep)
    batches: list[list[Mapping[str, Any]]] = []
    pi = 0
    ri = 0
    eff_accum = max(1, grad_accum)
    rep_stride = max(1, int(replay_every_n_steps))
    for step_idx in range(exact_steps):
        mb: list[Mapping[str, Any]] = []
        use_rep_this_step = has_rep and (step_idx % rep_stride == (rep_stride - 1))
        if eff_accum == 1:
            # Fix #575 Blocker 1b: alternate positive/replay across steps when grad_accum == 1!
            if has_rep and (step_idx % max(2, rep_stride) == 1):
                mb.append(pool_rep[ri % len(pool_rep)])
                ri += 1
            else:
                mb.append(pool_pos[pi % len(pool_pos)])
                pi += 1
        else:
            for slot in range(eff_accum):
                if slot % 2 == 0 or not use_rep_this_step:
                    mb.append(pool_pos[pi % len(pool_pos)])
                    pi += 1
                else:
                    mb.append(pool_rep[ri % len(pool_rep)])
                    ri += 1
        batches.append(mb)
    return batches, verdict_corr


def _resolve_row_system_prompt(rec: Mapping[str, Any], default_system_prompt: str) -> str:
    """Resolve optional per-row `system_prompt` override, falling back to manifest default."""
    if "system_prompt" in rec and rec["system_prompt"] is not None:
        return str(rec["system_prompt"])
    return default_system_prompt


def tokenize_training_pair(
    tokenizer: Any,
    p_text: str,
    c_text: str,
    *,
    max_seq_len: int,
    model_arch: str = MODEL_ARCH_NEMOTRON,
    system_prompt: str = "",
    use_chat_template: bool | None = None,
) -> tuple[Any, int]:
    """Tokenize `(prompt, completion)` matching exact serving format (`apply_chat_template` + EOS)."""
    apply_ct = (model_arch == MODEL_ARCH_QWEN4) if use_chat_template is None else bool(use_chat_template)
    if apply_ct:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": p_text})
        prompt_str = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        eos = getattr(tokenizer, "eos_token", None) or "<|im_end|>"
        full_str = prompt_str + c_text + eos
        p_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_seq_len)["input_ids"]
        full_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_seq_len)["input_ids"]
        return full_ids, int(p_ids.shape[1])
    p_len = int(tokenizer(p_text, return_tensors="pt", truncation=True, max_length=max_seq_len)["input_ids"].shape[1])
    full_ids = tokenizer(p_text + "\n" + c_text, return_tensors="pt", truncation=True, max_length=max_seq_len)["input_ids"]
    return full_ids, p_len


def _chmod_peft_dir(out_dir: Path, *files: Path) -> None:
    for p, mode in [(out_dir.parent, 0o755), (out_dir, 0o755), *((f, 0o644) for f in files)]:
        try:
            os.chmod(p, mode)
        except OSError:
            pass


def write_peft_adapter_dir(
    *,
    out_dir: Path,
    lora_state_bf16: Mapping[str, Any],
    rank: int,
    lora_alpha: float,
    target_modules: Sequence[str] = LOCKED_TARGET_MODULES,
) -> dict[str, Any]:
    """Write standard 2-file PEFT directory natively loadable by `vLLM --enable-lora`."""
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": int(rank), "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "target_modules": list(target_modules),
    }
    cfg_path, weights_path = out_dir / "adapter_config.json", out_dir / "adapter_model.safetensors"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_file(dict(lora_state_bf16), str(weights_path))
    _chmod_peft_dir(out_dir, cfg_path, weights_path)
    raw = weights_path.read_bytes()
    return {"adapter_dir": str(out_dir), "weights_bytes": len(raw), "weights_sha256": hashlib.sha256(raw).hexdigest(), "tensor_count": len(lora_state_bf16)}


def carry_forward_peft_adapter_dir(init_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Copy a frozen parent PEFT adapter verbatim into `out_dir` for 0-step carry-forward."""
    src_w, src_c = init_dir / "adapter_model.safetensors", init_dir / "adapter_config.json"
    if not src_w.is_file() or not src_c.is_file():
        raise RoutedSkillTrainError("E_CARRY_FORWARD_MISSING_INIT", f"Missing adapter_model.safetensors or adapter_config.json in {init_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_w, dst_c = out_dir / "adapter_model.safetensors", out_dir / "adapter_config.json"
    for src, dst in ((src_w, dst_w), (src_c, dst_c)):
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    _chmod_peft_dir(out_dir, dst_c, dst_w)
    raw = dst_w.read_bytes()
    hlen = int.from_bytes(raw[:8], "little") if len(raw) >= 8 else 0
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8")) if hlen and len(raw) >= 8 + hlen else {}
    t_cnt = sum(1 for k in hdr if k != "__metadata__") if isinstance(hdr, dict) else 0
    return {"adapter_dir": str(out_dir), "weights_bytes": len(raw), "weights_sha256": hashlib.sha256(raw).hexdigest(), "tensor_count": t_cnt}


MAX_REF_CACHE_ENTRIES = 512

TRAINER_CAPABILITIES: tuple[str, ...] = (
    "orpo_2pass", "orpo_exact_2pass_fast", "orpo_diff_masked", "svd_init_adapter_blend",
    "logit_margin_probe_in_vram", "weight_surgery_margin_sweep", "batched_logit_margin_probe",
    "antipattern_early_prune_surgery", "weight_surgery_extrapolation_125", "manifest_job_sharding",
)

CANONICAL_NOBLE_ANTIPATTERN_PROBES: tuple[tuple[str, str, str, str], ...] = (
    (
        "antipattern_noble_for_vs_while",
        "Write a bounded Noble v3 loop summing n bytes from buf into acc:\n",
        "```rust\nfor i in 0u64..n {\n    acc = acc.wrapping_add(buf[i & 63u64] as u64);\n}\n```",
        "```rust\nlet mut i: u64 = 0u64;\nwhile i < n {\n    acc = acc.wrapping_add(buf[i & 63u64] as u64);\n    i = i + 1u64;\n}\n```",
    ),
    (
        "antipattern_noble_bitand_vs_wrapping_and",
        "Mask a u64 value `a` with bitmask `m` in valid Noble v3 syntax:\n",
        "```rust\nlet masked: u64 = a & m;\n```",
        "```rust\nlet masked: u64 = a.wrapping_and(m);\n```",
    ),
)


def _normalize_rejected_completion(chosen_text: str, rejected_text: str) -> str:
    rej = str(rejected_text or "").strip()
    if rej and chosen_text.lstrip().startswith("```") and not rej.startswith("```"):
        fence_lang = chosen_text.lstrip().splitlines()[0].strip()[3:].strip() or "rust"
        rej = f"```{fence_lang}\n{rej}\n```"
    return rej


_FORBIDDEN_PROBE_SPLIT_SET = frozenset({"eval", "val", "lockbox", "heldout", "anchor"})
_FORBIDDEN_PROBE_TOKEN_RE = re.compile(
    r"(?:^|[/._-])(?:eval|val(?!_v\d+(?:$|[/._-]))|lockbox|heldout|anchor)(?:$|[/._-])",
    re.IGNORECASE,
)


def assert_dev_only_probe_rows(
    pos_rows: Sequence[Mapping[str, Any]],
    *,
    data_path: str | Path | None = None,
) -> None:
    """Fail-closed zero-leakage guard refusing any `eval`/`val`/`lockbox`/`anchor` probe input."""
    if data_path is not None:
        dp = str(data_path)
        if _FORBIDDEN_PROBE_TOKEN_RE.search(dp):
            raise RoutedSkillTrainError(
                "E_LOGIT_PROBE_FORBIDDEN_PATH",
                f"Refusing logit-margin probe on non-DEV data_path={dp!r}",
            )
    for idx, rec in enumerate(pos_rows):
        split_v = str(rec.get("split") or "").strip().lower()
        if split_v in _FORBIDDEN_PROBE_SPLIT_SET:
            raise RoutedSkillTrainError(
                "E_LOGIT_PROBE_FORBIDDEN_SPLIT",
                f"Refusing logit-margin probe row[{idx}] with forbidden split={split_v!r}",
            )
        tid = str(rec.get("task_id") or "").strip()
        if tid and _FORBIDDEN_PROBE_TOKEN_RE.search(tid):
            raise RoutedSkillTrainError(
                "E_LOGIT_PROBE_FORBIDDEN_TASK_ID",
                f"Refusing logit-margin probe row[{idx}] with forbidden task_id={tid!r}",
            )


def build_dev_logit_probe_pairs(
    pos_rows: Sequence[Mapping[str, Any]],
    *,
    max_task_pairs: int = 6,
    include_antipatterns: bool = True,
    data_path: str | Path | None = None,
) -> list[Any]:
    """Build up to `max_task_pairs` DEV `LogitProbePair`s from `pos_rows` plus 2 canonical Noble antipattern pairs."""
    from logit_margin_probe import LogitProbePair

    assert_dev_only_probe_rows(pos_rows, data_path=data_path)
    pairs: list[LogitProbePair] = []
    seen_keys: set[tuple[str, str, str]] = set()
    limit = max(0, int(max_task_pairs))
    for idx, rec in enumerate(pos_rows):
        if len(pairs) >= limit:
            break
        p_text = str(rec.get("prompt", ""))
        c_text = str(rec.get("completion", ""))
        rej_raw = str(rec.get("orpo_rejected") or rec.get("turn0_rejected") or "").strip()
        if not p_text or not c_text.strip() or not rej_raw:
            continue
        rej_text = _normalize_rejected_completion(c_text, rej_raw)
        if not rej_text or rej_text == c_text.strip():
            continue
        dedup_key = (p_text, c_text, rej_text)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        tid = str(rec.get("task_id") or f"dev_probe_{idx}")
        pairs.append(
            LogitProbePair(
                probe_id=f"dev_{tid}",
                prompt=p_text,
                good_completion=c_text,
                bad_completion=rej_text,
                is_antipattern=False,
            )
        )
    if include_antipatterns:
        for pid, prompt, good_c, bad_c in CANONICAL_NOBLE_ANTIPATTERN_PROBES:
            pairs.append(
                LogitProbePair(
                    probe_id=pid,
                    prompt=prompt,
                    good_completion=good_c,
                    bad_completion=bad_c,
                    is_antipattern=True,
                )
            )
    return pairs


def _to_f64_ndarray(val: Any) -> Any:
    import numpy as np

    if hasattr(val, "detach"):
        return val.detach().cpu().float().numpy().astype(np.float64, copy=False)
    return np.asarray(val, dtype=np.float64)


def _extract_lora_ab_pairs_f64(state: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    pairs: dict[str, tuple[Any, Any]] = {}
    for k in sorted(state.keys()):
        if not k.endswith(".lora_A.weight"):
            continue
        prefix = k[: -len(".lora_A.weight")]
        kb = prefix + ".lora_B.weight"
        if kb not in state:
            raise RoutedSkillTrainError("E_SURGERY_MISSING_LORA_B", f"Missing matching {kb} for {k}")
        pairs[prefix] = (_to_f64_ndarray(state[k]), _to_f64_ndarray(state[kb]))
    if not pairs:
        raise RoutedSkillTrainError("E_SURGERY_EMPTY_STATE", "No *.lora_A.weight / *.lora_B.weight pairs found")
    return pairs


def build_weight_surgery_candidates(
    init_sd: Mapping[str, Any] | None,
    trained_sd: Mapping[str, Any],
    *,
    metrics_out: dict[str, dict[str, Any]] | None = None,
    include_extrapolation: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    """Pure zero-gradient LoRA weight-surgery candidate generator (up to 4, or 5 with extrapolation, exact rank-r candidates).

    Generates:
      1. `"raw_trained"`: exact trained LoRA weights.
      2. `"scale_0.75"`: 0.75x shrinkage (`W_init + 0.75 * (W_trained - W_init)` when warm-started, else `0.75 * W_trained`).
      3. `"scale_1.25"`: 1.25x extrapolation (`W_init + 1.25 * (W_trained - W_init)` when warm-started, else `1.25 * W_trained`).
      4. `"ortho_stack_b1.0"`: exact right-nullspace projection protecting `init_sd` (only when `init_sd` is non-zero).
      5. `"svd_denoise_0.92"`: 92%-energy SVD spectral denoising preserving exact rank & shapes.

    When `metrics_out` is provided, populates per-candidate aggregate spectral diagnostics
    (`orth_fraction`, `rank_energy_retained`, `dw_cosine`, `modules_count`).
    """
    import numpy as np
    import lora_weight_surgery as lws

    trained_pairs = _extract_lora_ab_pairs_f64(trained_sd)
    init_pairs: dict[str, tuple[Any, Any]] | None = None
    has_nonzero_init = False
    if init_sd:
        cand_init = _extract_lora_ab_pairs_f64(init_sd)
        if set(cand_init.keys()) != set(trained_pairs.keys()):
            raise RoutedSkillTrainError("E_SURGERY_MODULE_MISMATCH", "init_sd and trained_sd module key sets differ")
        init_pairs = cand_init
        for a1, b1 in init_pairs.values():
            n2 = max(0.0, lws.low_rank_inner_product(a1, b1, a1, b1))
            if math.sqrt(n2) > 1e-12:
                has_nonzero_init = True
                break

    raw_sd: dict[str, Any] = {}
    scale_sd: dict[str, Any] = {}
    scale_125_sd: dict[str, Any] = {}
    ortho_sd: dict[str, Any] = {}
    denoise_sd: dict[str, Any] = {}
    ortho_fracs: list[float] = []
    ortho_energies: list[float] = []
    ortho_cosines: list[float] = []
    denoise_energies: list[float] = []
    denoise_cosines: list[float] = []

    for mod in sorted(trained_pairs.keys()):
        a2, b2 = trained_pairs[mod]
        r = int(a2.shape[0])
        ka = f"{mod}.lora_A.weight"
        kb = f"{mod}.lora_B.weight"

        raw_sd[ka] = a2.copy()
        raw_sd[kb] = b2.copy()

        if has_nonzero_init and init_pairs is not None:
            a1, b1 = init_pairs[mod]
            a_cat = np.concatenate([a1, a2], axis=0)
            u_s, s_s, vt_s = lws.low_rank_svd(a_cat, np.concatenate([0.25 * b1, 0.75 * b2], axis=1))
            scale_sd[ka], scale_sd[kb] = lws.factor_svd_to_lora(u_s, s_s, vt_s, out_rank=r)
            if include_extrapolation:
                u_e, s_e, vt_e = lws.low_rank_svd(a_cat, np.concatenate([-0.25 * b1, 1.25 * b2], axis=1))
                scale_125_sd[ka], scale_125_sd[kb] = lws.factor_svd_to_lora(u_e, s_e, vt_e, out_rank=r)
            ao, bo, o_metrics = lws.orthogonal_stack_pair(
                a1, b1, a2, b2, module_key=mod, out_rank=r,
                ortho_beta=1.0, g1_protect_energy=0.95, svd_keep_energy=0.98, residual_scale=1.0,
            )
            ortho_sd[ka] = ao
            ortho_sd[kb] = bo
            ortho_fracs.append(float(o_metrics.orth_fraction))
            ortho_energies.append(float(o_metrics.rank_energy_retained))
            n_tr = math.sqrt(max(0.0, lws.low_rank_inner_product(a2, b2, a2, b2)))
            n_or = math.sqrt(max(0.0, lws.low_rank_inner_product(ao, bo, ao, bo)))
            if n_tr > 1e-12 and n_or > 1e-12:
                ortho_cosines.append(lws.low_rank_inner_product(a2, b2, ao, bo) / (n_tr * n_or))
        else:
            scale_sd[ka] = a2.copy()
            scale_sd[kb] = b2 * 0.75
            if include_extrapolation:
                scale_125_sd[ka] = a2.copy()
                scale_125_sd[kb] = b2 * 1.25

        u2, s2, vt2 = lws.low_rank_svd(a2, b2)
        s2_sq = s2 * s2
        tot_e = float(np.sum(s2_sq))
        if tot_e > 1e-24:
            cum_e = np.cumsum(s2_sq) / tot_e
            k_keep = min(int(s2.shape[0]), int(np.searchsorted(cum_e, 0.92) + 1))
            ad, bd = lws.factor_svd_to_lora(u2[:, :k_keep], s2[:k_keep], vt2[:k_keep, :], out_rank=r)
            denoise_energies.append(float(cum_e[k_keep - 1]))
            denoise_cosines.append(math.sqrt(max(0.0, min(1.0, float(cum_e[k_keep - 1])))))
        else:
            ad, bd = a2.copy(), b2.copy()
            denoise_energies.append(1.0)
            denoise_cosines.append(1.0)
        denoise_sd[ka] = ad
        denoise_sd[kb] = bd

    n_mods = len(trained_pairs)
    if metrics_out is not None:
        unit_m = {"orth_fraction": 1.0, "rank_energy_retained": 1.0, "dw_cosine": 1.0, "modules_count": n_mods}
        metrics_out["raw_trained"] = dict(unit_m)
        metrics_out["scale_0.75"] = dict(unit_m)
        if include_extrapolation:
            metrics_out["scale_1.25"] = dict(unit_m)
        if has_nonzero_init:
            metrics_out["ortho_stack_b1.0"] = {
                "orth_fraction": round(sum(ortho_fracs) / max(1, len(ortho_fracs)), 6),
                "rank_energy_retained": round(sum(ortho_energies) / max(1, len(ortho_energies)), 6),
                "dw_cosine": round(sum(ortho_cosines) / max(1, len(ortho_cosines)), 6) if ortho_cosines else 0.0,
                "modules_count": n_mods,
            }
        metrics_out["svd_denoise_0.92"] = {
            "orth_fraction": 1.0,
            "rank_energy_retained": round(sum(denoise_energies) / max(1, len(denoise_energies)), 6),
            "dw_cosine": round(sum(denoise_cosines) / max(1, len(denoise_cosines)), 6),
            "modules_count": n_mods,
        }

    candidates: list[tuple[str, dict[str, Any]]] = [
        ("raw_trained", raw_sd),
        ("scale_0.75", scale_sd),
    ]
    if include_extrapolation:
        candidates.append(("scale_1.25", scale_125_sd))
    if has_nonzero_init:
        candidates.append(("ortho_stack_b1.0", ortho_sd))
    candidates.append(("svd_denoise_0.92", denoise_sd))
    return candidates


def select_best_weight_surgery_candidate(
    candidate_summaries: Sequence[tuple[str, Any]],
) -> tuple[str, Any, str]:
    """Select highest-`mean_delta_margin` non-poisoned (`antipattern_inflations == 0`) surgery candidate."""
    if not candidate_summaries:
        raise RoutedSkillTrainError("E_SURGERY_EMPTY_CANDIDATES", "No weight surgery candidates to select from")
    non_poisoned = [
        (idx, name, summ)
        for idx, (name, summ) in enumerate(candidate_summaries)
        if int(summ.antipattern_inflations) == 0
    ]
    if non_poisoned:
        _, best_name, best_summ = max(
            non_poisoned,
            key=lambda item: (
                float(item[2].mean_delta_margin),
                int(item[2].improved_pairs),
                1 if item[1] == "raw_trained" else 0,
                -item[0],
            ),
        )
        return best_name, best_summ, "selected_highest_margin_non_poisoned"
    _, (best_name, best_summ) = max(
        enumerate(candidate_summaries),
        key=lambda item: (
            -int(item[1][1].antipattern_inflations),
            float(item[1][1].mean_delta_margin),
            1 if item[1][0] == "raw_trained" else 0,
            -item[0],
        ),
    )
    return best_name, best_summ, "all_candidates_poisoned_fallback"


def compute_batched_completion_mean_logprobs(
    logits_b_t_v: Any,
    input_ids_b_t: Any,
    seq_lens: Sequence[int],
    prompt_lens: Sequence[int],
    *,
    empty_fallback: float = -100.0,
) -> list[float]:
    """Compute exact per-sequence mean completion log-prob from right-padded batched logits.

    Slices strictly over real completion positions `[max(0, plen - 1) .. seq_len - 2]` predicting
    target tokens `[max(0, plen - 1) + 1 .. seq_len - 1]`, matching `_seq_logprobs` bit-for-bit
    while ignoring all right-padding positions `>= seq_len`. Supports both PyTorch tensors and
    NumPy arrays so unit tests run identically without a GPU.
    """
    batch_n = len(seq_lens)
    if len(prompt_lens) != batch_n:
        raise ValueError(f"seq_lens ({batch_n}) and prompt_lens ({len(prompt_lens)}) length mismatch")
    if batch_n == 0:
        return []

    if hasattr(logits_b_t_v, "detach") and hasattr(logits_b_t_v, "device"):
        import torch.nn.functional as F

        if int(logits_b_t_v.ndim) != 3:
            raise ValueError(f"Expected 3D logits (B, T, V), got shape {tuple(logits_b_t_v.shape)}")
        if int(input_ids_b_t.ndim) != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids_b_t.shape)}")
        if int(logits_b_t_v.shape[0]) != batch_n or int(input_ids_b_t.shape[0]) != batch_n:
            raise ValueError(
                f"Batch size mismatch: seq_lens={batch_n}, logits={int(logits_b_t_v.shape[0])}, "
                f"input_ids={int(input_ids_b_t.shape[0])}"
            )
        max_t = min(int(logits_b_t_v.shape[1]), int(input_ids_b_t.shape[1]))
        out: list[float] = []
        chunk_sz = 256
        for i in range(batch_n):
            s_len = min(int(seq_lens[i]), max_t)
            p_len = int(prompt_lens[i])
            start_idx = max(0, p_len - 1)
            if s_len - 1 <= start_idx:
                out.append(float(empty_fallback))
                continue
            comp_logits = logits_b_t_v[i, start_idx : s_len - 1, :]
            comp_targets = input_ids_b_t[i, start_idx + 1 : s_len].long()
            t_len = int(comp_targets.shape[0])
            lp_sum = 0.0
            for s in range(0, t_len, chunk_sz):
                e = min(t_len, s + chunk_sz)
                c_logits = comp_logits[s:e, :].float()
                c_targs = comp_targets[s:e]
                lp_sum -= float(F.cross_entropy(c_logits, c_targs, reduction="sum").detach().cpu().item())
            out.append(lp_sum / float(t_len))
        return out

    import numpy as np

    logits_np = np.asarray(logits_b_t_v, dtype=np.float32)
    ids_np = np.asarray(input_ids_b_t, dtype=np.int64)
    if logits_np.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, T, V), got shape {logits_np.shape}")
    if ids_np.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got shape {ids_np.shape}")
    if logits_np.shape[0] != batch_n or ids_np.shape[0] != batch_n:
        raise ValueError(
            f"Batch size mismatch: seq_lens={batch_n}, logits={logits_np.shape[0]}, input_ids={ids_np.shape[0]}"
        )
    max_t = min(int(logits_np.shape[1]), int(ids_np.shape[1]))
    out = []
    for i in range(batch_n):
        s_len = min(int(seq_lens[i]), max_t)
        p_len = int(prompt_lens[i])
        start_idx = max(0, p_len - 1)
        if s_len - 1 <= start_idx:
            out.append(float(empty_fallback))
            continue
        row_logits = logits_np[i, start_idx : s_len - 1, :]
        row_targets = ids_np[i, start_idx + 1 : s_len]
        max_l = np.max(row_logits, axis=-1, keepdims=True)
        shifted = row_logits - max_l
        lse = max_l[:, 0] + np.log(np.sum(np.exp(shifted), axis=-1))
        chosen = row_logits[np.arange(row_targets.shape[0]), row_targets]
        token_lps = chosen - lse
        out.append(float(np.mean(token_lps)))
    return out


@dataclass(frozen=True)
class SurgerySweepResult:
    best_name: str
    best_summary: Any
    selection_reason: str
    candidate_results: tuple[tuple[str, Any, bool], ...]
    all_early_pruned_fallback: bool


def _unique_probe_pair_keys(pairs: Sequence[Any]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    keys: list[tuple[str, str]] = []
    for pr in pairs:
        for key in ((pr.prompt, pr.good_completion), (pr.prompt, pr.bad_completion)):
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def evaluate_surgery_candidates_antipattern_first(
    candidate_names: Sequence[str],
    valid_pairs: Sequence[Any],
    parent_scores: Mapping[tuple[str, str], float],
    score_candidate_keys: Callable[[str, Sequence[tuple[str, str]]], Mapping[tuple[str, str], float]],
    *,
    min_mean_delta_margin: float = 0.02,
    max_antipattern_logp_shift: float = 0.15,
) -> SurgerySweepResult:
    """Pure FCIS antipattern-first early-prune surgery evaluator.

    Scores tiny `anti_pairs` first for each candidate; any candidate inflating an antipattern
    (`c_bad - p_bad > max_antipattern_logp_shift`) is marked `early_pruned=True` and SKIPS
    scoring the expensive long `task_pairs`. Only if ALL candidates are early-pruned does it
    score `task_pairs` on the minimum-inflation fallback candidate(s) so
    `select_best_weight_surgery_candidate` has valid task margins.
    """
    from logit_margin_probe import evaluate_logit_margin_probe

    if not candidate_names:
        raise RoutedSkillTrainError("E_SURGERY_EMPTY_CANDIDATES", "No weight surgery candidates to evaluate")
    if not valid_pairs:
        raise RoutedSkillTrainError("E_SURGERY_EMPTY_PAIRS", "No valid DEV probe pairs to evaluate")

    anti_pairs = [pr for pr in valid_pairs if pr.is_antipattern]
    task_pairs = [pr for pr in valid_pairs if not pr.is_antipattern]
    anti_keys = _unique_probe_pair_keys(anti_pairs)
    anti_key_set = set(anti_keys)
    task_keys = [k for k in _unique_probe_pair_keys(task_pairs) if k not in anti_key_set]

    def _eval_pairs(pairs_subset: Sequence[Any], child_scores: Mapping[tuple[str, str], float]) -> Any:
        return evaluate_logit_margin_probe(
            pairs_subset,
            parent_model="parent",
            child_model="child",
            score_completion_mean_logp=lambda m, p, c: (
                float(parent_scores[(p, c)]) if m == "parent" else float(child_scores[(p, c)])
            ),
            min_mean_delta_margin=min_mean_delta_margin,
            max_antipattern_logp_shift=max_antipattern_logp_shift,
        )

    cand_summaries: list[tuple[str, Any, bool]] = []
    anti_scores_cache: dict[str, dict[tuple[str, str], float]] = {}

    for cname in candidate_names:
        child_scores: dict[tuple[str, str], float] = {}
        anti_inflations = 0
        if anti_keys:
            child_scores.update(score_candidate_keys(cname, anti_keys))
            for pr in anti_pairs:
                p_bad = float(parent_scores[(pr.prompt, pr.bad_completion)])
                c_bad = float(child_scores[(pr.prompt, pr.bad_completion)])
                if (c_bad - p_bad) > max_antipattern_logp_shift:
                    anti_inflations += 1
        if anti_inflations > 0 and task_pairs:
            anti_scores_cache[cname] = child_scores
            anti_summ = _eval_pairs(anti_pairs, child_scores)
            cand_summaries.append((cname, anti_summ, True))
        else:
            if task_keys:
                child_scores.update(score_candidate_keys(cname, task_keys))
            full_summ = _eval_pairs(valid_pairs, child_scores)
            cand_summaries.append((cname, full_summ, False))

    all_early_pruned_fallback = bool(cand_summaries) and all(ep for _, _, ep in cand_summaries)
    if all_early_pruned_fallback:
        min_infl = min(int(summ.antipattern_inflations) for _, summ, _ in cand_summaries)
        updated: list[tuple[str, Any, bool]] = []
        for cname, summ, ep in cand_summaries:
            if int(summ.antipattern_inflations) == min_infl:
                child_scores = dict(anti_scores_cache[cname])
                if task_keys:
                    child_scores.update(score_candidate_keys(cname, task_keys))
                full_summ = _eval_pairs(valid_pairs, child_scores)
                updated.append((cname, full_summ, False))
            else:
                updated.append((cname, summ, ep))
        cand_summaries = updated

    best_name, best_summary, sel_reason = select_best_weight_surgery_candidate(
        [(cname, summ) for cname, summ, _ in cand_summaries]
    )
    return SurgerySweepResult(
        best_name=best_name,
        best_summary=best_summary,
        selection_reason=sel_reason,
        candidate_results=tuple(cand_summaries),
        all_early_pruned_fallback=all_early_pruned_fallback,
    )


def compute_pre_eval_gate_verdict(
    job_receipts: Sequence[Mapping[str, Any]],
    *,
    enable_logit_margin_probe: bool,
    strict_weak_kill: bool = False,
) -> str:
    """Compute top-level `pre_eval_gate_verdict` for `train_receipt.json`.

    Returns `"STOP_DEV_POISONED_OR_WEAK"` ONLY when `enable_logit_margin_probe=True` and
    ALL non-skipped, non-placebo `g*` jobs returned `PROBE_REJECT_POISONED`
    (or `PROBE_WEAK_MARGIN` when `strict_weak_kill=True`); otherwise `"PROCEED_EVAL"`.
    Placebo jobs (`placebo_shuffled=True`) NEVER affect `pre_eval_gate_verdict`.
    """
    if not enable_logit_margin_probe:
        return "PROCEED_EVAL"
    eligible: list[Mapping[str, Any]] = []
    for jr in job_receipts:
        if bool(jr.get("skipped", False)) or bool(jr.get("carried_forward", False)):
            continue
        if bool(jr.get("placebo_shuffled", False)):
            continue
        ad_name = str(jr.get("adapter_name", "")).strip()
        if not ad_name.startswith("g") or "placebo" in ad_name.lower():
            continue
        eligible.append(jr)
    if not eligible:
        return "PROCEED_EVAL"
    kill_verdicts = {"PROBE_REJECT_POISONED", "PROBE_WEAK_MARGIN"} if strict_weak_kill else {"PROBE_REJECT_POISONED"}
    if all(str((jr.get("logit_margin_probe") or {}).get("verdict", "")) in kill_verdicts for jr in eligible):
        return "STOP_DEV_POISONED_OR_WEAK"
    return "PROCEED_EVAL"


def compute_surprise_token_weights(
    lp_ref_values: Sequence[float],
    *,
    alpha: float,
    floor: float = 0.25,
    cap: float = 4.0,
) -> list[float]:
    """Pure reference implementation of G0-surprise token weighting (mean-normalized to 1.0).

    Tokens where G0_raw already has high probability (`-lp_ref ~ 0`) receive baseline weight
    (`floor`), while critical error tokens (`-lp_ref >> 0`) receive up to `cap / floor`
    higher gradient weight (default `16x` max ratio) without starving boilerplate syntax or
    altering the uniform KL anchor.
    """
    if floor <= 0.0 or cap < floor:
        raise RoutedSkillTrainError(
            "E_SURPRISE_WEIGHT_BOUNDS",
            f"Invalid surprise weighting bounds: floor={floor}, cap={cap} (require 0 < floor <= cap)",
        )
    if not lp_ref_values:
        return []
    if alpha <= 0.0:
        return [1.0] * len(lp_ref_values)
    raw = [min(cap, max(floor, floor + alpha * min(10.0, max(0.0, -float(lp))))) for lp in lp_ref_values]
    mean_w = sum(raw) / float(len(raw))
    if mean_w <= 1e-12:
        return [1.0] * len(lp_ref_values)
    return [w / mean_w for w in raw]


def build_last_sixth_param_groups(
    wrappers: Mapping[str, Any],
    *,
    model_arch: str,
    job_lr: float,
    last_sixth_lr_scale: float = 1.0,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Partition LoRA params into standard vs River-1 last-sixth-layer LR groups."""
    scale = float(last_sixth_lr_scale)
    if scale <= 0.0 or scale > 1.0:
        raise RoutedSkillTrainError("E_LAST_SIXTH_LR_BOUNDS", f"last_sixth_lr_scale must be in (0, 1], got {scale}")
    cutoff = 43 if model_arch in (MODEL_ARCH_NEMOTRON, MODEL_ARCH_NEMOTRON_FULL) else 34
    early, late = [], []
    for mod_name, wr in wrappers.items():
        m_idx = re.search(r"\.layers\.(\d+)\.", mod_name)
        if abs(scale - 1.0) > 1e-9 and m_idx is not None and int(m_idx.group(1)) >= cutoff:
            late.extend([wr.lora_a, wr.lora_b])
        else:
            early.extend([wr.lora_a, wr.lora_b])
    groups: list[dict[str, Any]] = []
    if early:
        groups.append({"params": early, "lr": job_lr, "lr_scale": 1.0})
    if late:
        groups.append({"params": late, "lr": job_lr * scale, "lr_scale": scale})
    return early + late, groups


def select_manifest_job_shard(
    jobs: Sequence[Mapping[str, Any]],
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> list[tuple[int, dict[str, Any]]]:
    """Partition manifest jobs deterministically into disjoint exhaustive shards (`idx % shard_count == shard_index`)."""
    sc, si = int(shard_count), int(shard_index)
    if sc < 1 or si < 0 or si >= sc:
        raise RoutedSkillTrainError("E_INVALID_SHARD_ARGS", f"Invalid shard_index={si}, shard_count={sc}")
    return [(idx, dict(j)) for idx, j in enumerate(jobs) if idx % sc == si]


def shard_receipt_path(out_receipt: Path, shard_index: int, shard_count: int) -> Path:
    if int(shard_count) <= 1:
        return out_receipt
    return out_receipt.with_name(f"{out_receipt.stem}.shard{int(shard_index)}of{int(shard_count)}{out_receipt.suffix}")


def merge_sharded_receipts(
    shard_receipts: Sequence[Mapping[str, Any]],
    *,
    out_receipt: Path | None = None,
) -> dict[str, Any]:
    """Merge disjoint sharded trainer receipts into one canonical receipt in original manifest job order."""
    if not shard_receipts:
        raise RoutedSkillTrainError("E_MERGE_EMPTY_SHARDS", "No shard receipts supplied to merge")
    first = dict(shard_receipts[0])
    sc = int(first.get("shard_count", len(shard_receipts)))
    seen_shards: set[int] = set()
    seen_adapters: set[str] = set()
    merged_jobs: list[dict[str, Any]] = []
    for r in shard_receipts:
        si = int(r.get("shard_index", -1))
        if (
            int(r.get("shard_count", -1)) != sc
            or str(r.get("model_arch")) != str(first.get("model_arch"))
            or int(r.get("lora_rank", 0)) != int(first.get("lora_rank", 0))
        ):
            raise RoutedSkillTrainError("E_MERGE_SHARD_MISMATCH", f"Incompatible shard receipt shard_index={si}")
        if si in seen_shards or si < 0 or si >= sc:
            raise RoutedSkillTrainError("E_MERGE_INCOMPLETE_SHARDS", f"Invalid or duplicate shard_index={si} for shard_count={sc}")
        seen_shards.add(si)
        for jr in r.get("jobs") or []:
            an = str(jr.get("adapter_name", ""))
            if an in seen_adapters:
                raise RoutedSkillTrainError("E_MERGE_DUPLICATE_ADAPTER", f"Duplicate adapter_name={an!r} across shards")
            seen_adapters.add(an)
            merged_jobs.append(dict(jr))
    if len(seen_shards) != sc:
        raise RoutedSkillTrainError("E_MERGE_INCOMPLETE_SHARDS", f"Got shards {sorted(seen_shards)}, expected 0..{sc - 1}")
    merged_jobs.sort(key=lambda j: int(j.get("manifest_job_index", 0)))
    tot_steps = sum(int(r.get("total_train_steps", 0)) for r in shard_receipts)
    tot_train_secs = round(sum(float(r.get("total_train_secs", 0.0)) for r in shard_receipts), 2)
    merged = {
        **first,
        "shard_index": 0, "shard_count": sc, "merged_shards": True,
        "load_secs": round(max(float(r.get("load_secs", 0.0)) for r in shard_receipts), 2),
        "total_train_steps": tot_steps, "total_train_secs": tot_train_secs,
        "mean_secs_per_step": round(tot_train_secs / max(1, tot_steps), 3),
        "total_elapsed_secs": round(max(float(r.get("total_elapsed_secs", 0.0)) for r in shard_receipts), 2),
        "pre_eval_gate_verdict": compute_pre_eval_gate_verdict(
            merged_jobs,
            enable_logit_margin_probe=bool(first.get("enable_logit_margin_probe", False)),
            strict_weak_kill=bool(first.get("strict_weak_kill", False)),
        ),
        "jobs": merged_jobs,
    }
    if out_receipt is not None:
        _atomic_write_json(out_receipt, merged)
    return merged


class _ResidentTrainerSession:
    """Loaded 30B base model + surgical LoRA wrappers reusable across one-shot and `--daemon-dir` manifests."""

    def __init__(
        self,
        *,
        base_model_dir: Path,
        model_arch: str,
        rank: int,
        lora_alpha: float,
        shared_only: bool,
    ) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torch.utils.checkpoint as _torch_ckpt
        from safetensors.torch import load_file  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        if model_arch not in SUPPORTED_TRAINER_ARCHS:
            raise RoutedSkillTrainError("E_UNSUPPORTED_MODEL_ARCH", f"Unsupported model_arch={model_arch!r}")
        self.base_model_dir = base_model_dir
        self.model_arch = model_arch
        self.rank = int(rank)
        self.lora_alpha = float(lora_alpha)
        self.shared_only = bool(shared_only)
        self._torch = torch
        self._F = F
        self._torch_ckpt = _torch_ckpt
        self._load_file = load_file

        t_start = time.perf_counter()
        if model_arch == MODEL_ARCH_QWEN4:
            from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]

            tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True, local_files_only=True)
            load_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "local_files_only": True,
                "use_kernels": False,
                "low_cpu_mem_usage": True,
            }
            if torch.cuda.is_available():
                load_kwargs["device_map"] = "auto"
                load_kwargs["max_memory"] = {0: "88GiB", "cpu": "24GiB"}
            model = AutoModelForImageTextToText.from_pretrained(str(base_model_dir), dtype=torch.bfloat16, **load_kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
            load_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
            if torch.cuda.is_available():
                load_kwargs["device_map"] = "auto"
                load_kwargs["max_memory"] = {0: "80GiB", "cpu": "24GiB"}
                load_kwargs["offload_buffers"] = True
            try:
                model = AutoModelForCausalLM.from_pretrained(str(base_model_dir), dtype=torch.bfloat16, **load_kwargs)
            except TypeError:
                load_kwargs.pop("offload_buffers", None)
                model = AutoModelForCausalLM.from_pretrained(str(base_model_dir), torch_dtype=torch.bfloat16, **load_kwargs)
        self.load_secs = round(time.perf_counter() - t_start, 2)
        self.tokenizer = tokenizer
        self.model = model
        print(f"[routed_skill_trainer] loaded {base_model_dir.name} ({model_arch}) in {self.load_secs}s", flush=True)

        for _n, p in model.named_parameters():
            p.requires_grad_(False)
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(model, "config") and hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
            model.config.text_config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        all_pnames = [n for n, _ in model.named_parameters()]
        target_mod_names = resolve_locked_peft_targets(all_pnames, shared_experts_only=self.shared_only, model_arch=model_arch)
        if not target_mod_names:
            raise RoutedSkillTrainError("E_NO_EDITABLE_TENSORS", "0 locked PEFT target modules matched!")
        scale = self.lora_alpha / float(max(1, self.rank))

        class _PEFTLoRALinear(nn.Module):
            def __init__(self, base: nn.Module, r: int, alpha_scale: float) -> None:
                super().__init__()
                self.base = base
                out_f, in_f = int(base.weight.shape[0]), int(base.weight.shape[1])
                dev = base.weight.device
                self.lora_a = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
                self.lora_b = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
                self.alpha_scale = float(alpha_scale)
                self.lora_enabled = True
                self.reset_lora(seed=42)

            def reset_lora(self, seed: int) -> None:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                a_cpu = torch.empty(self.lora_a.shape, dtype=torch.float32)
                nn.init.kaiming_uniform_(a_cpu, a=math.sqrt(5), generator=gen)
                with torch.no_grad():
                    self.lora_a.copy_(a_cpu.to(self.lora_a.device))
                    self.lora_b.zero_()

            @property
            def weight(self) -> Any:
                # Supports fused kernels (e.g. HF NemotronHMamba2Mixer `outproj_weight=self.out_proj.weight`)
                # with exact autograd flow into `lora_a` / `lora_b` when enabled and zero overhead when disabled.
                if not self.lora_enabled:
                    return self.base.weight
                delta = (self.lora_b @ self.lora_a) * self.alpha_scale
                return self.base.weight + delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype)

            @property
            def bias(self) -> Any:
                return getattr(self.base, "bias", None)

            def forward(self, x: Any) -> Any:
                base_out = self.base(x)
                if not self.lora_enabled:
                    return base_out
                delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.alpha_scale
                return base_out + delta.to(base_out.dtype)

        self.wrappers: dict[str, Any] = {}
        for mod_name in target_mod_names:
            parts = mod_name.rsplit(".", 1)
            parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
            attr = parts[-1]
            base_mod = getattr(parent, attr)
            wr = _PEFTLoRALinear(base_mod, self.rank, scale)
            setattr(parent, attr, wr)
            self.wrappers[mod_name] = wr

        self.backbone = (
            getattr(model, "backbone", None)
            if model_arch in (MODEL_ARCH_NEMOTRON, MODEL_ARCH_NEMOTRON_FULL)
            else None
        )
        self.lm_head = getattr(model, "lm_head", None) if self.backbone is not None else None
        self._use_chunked_backbone = bool(
            self.backbone is not None
            and self.lm_head is not None
            and getattr(getattr(model, "config", None), "final_logit_softcapping", None) is None
        )
        self._CE_CHUNK_TOKENS = 256
        # Bounded CPU cache of G0_raw reference logprobs keyed by (system_prompt, use_chat_template, max_seq_len, p_text, c_text)
        self.ref_cache: dict[str, tuple[Any, int, Any] | None] = {}

        # Step-0 parity check once (`lora_b == 0` -> exact 0.0) + chunked-backbone parity check vs full `model(...)`
        model.eval()
        probe_ids = tokenizer("def fn(x: int) -> int:\n    return x + 1", return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():
            self._set_lora_enabled(False)
            lp0_ref = self._seq_logprobs(probe_ids, 4)
            if self._use_chunked_backbone:
                lp0_full = self._seq_logprobs_full(probe_ids, 4)
                bb_diff = float(torch.max(torch.abs(lp0_ref - lp0_full)).cpu().item()) if lp0_ref.numel() > 0 else 0.0
                if bb_diff >= 1e-3:
                    raise RoutedSkillTrainError("E_CHUNKED_BACKBONE_SKEW", f"chunked backbone max|diff|={bb_diff:.6e}")
            self._set_lora_enabled(True)
            lp0_new = self._seq_logprobs(probe_ids, 4)
            self.step0_diff = float(torch.max(torch.abs(lp0_new - lp0_ref)).cpu().item()) if lp0_ref.numel() > 0 else 0.0
        if self.step0_diff >= 1e-3:
            raise RoutedSkillTrainError("E_ON_POLICY_SKEW", f"Step-0 max|lp_new - lp_ref|={self.step0_diff:.6e}")

    def _set_lora_enabled(self, flag: bool) -> None:
        for wr in self.wrappers.values():
            wr.lora_enabled = flag

    def _chunked_ce_from_hidden(self, comp_hidden: Any, comp_targets: Any) -> Any:
        torch = self._torch
        F = self._F
        lm_head = self.lm_head
        t_len = int(comp_hidden.shape[1])
        use_ckpt = bool(torch.is_grad_enabled() and comp_hidden.requires_grad)

        def _ce_chunk(h_slice: Any, t_slice: Any) -> Any:
            c_logits = lm_head(h_slice).float()
            c_nll = F.cross_entropy(
                c_logits.reshape(-1, c_logits.shape[-1]),
                t_slice.reshape(-1),
                reduction="none",
            )
            return -c_nll.reshape(t_slice.shape)

        chunks: list[Any] = []
        for s in range(0, t_len, self._CE_CHUNK_TOKENS):
            e = min(t_len, s + self._CE_CHUNK_TOKENS)
            h_sl = comp_hidden[:, s:e, :]
            t_sl = comp_targets[:, s:e]
            if use_ckpt:
                chunks.append(self._torch_ckpt.checkpoint(_ce_chunk, h_sl, t_sl, use_reentrant=False))
            else:
                chunks.append(_ce_chunk(h_sl, t_sl))
        return torch.cat(chunks, dim=1)

    def _chunked_ce_from_logits(self, comp_logits_bf16: Any, comp_targets: Any) -> Any:
        torch = self._torch
        F = self._F
        t_len = int(comp_logits_bf16.shape[1])
        chunks: list[Any] = []
        for s in range(0, t_len, self._CE_CHUNK_TOKENS):
            e = min(t_len, s + self._CE_CHUNK_TOKENS)
            c_logits = comp_logits_bf16[:, s:e, :].float()
            c_targs = comp_targets[:, s:e]
            c_nll = F.cross_entropy(
                c_logits.reshape(-1, c_logits.shape[-1]),
                c_targs.reshape(-1),
                reduction="none",
            )
            chunks.append(-c_nll.reshape(c_targs.shape))
        return torch.cat(chunks, dim=1)

    def _seq_logprobs_full(self, input_ids: Any, comp_start: int) -> Any:
        start_idx = max(0, comp_start - 1)
        out = self.model(input_ids=input_ids, use_cache=False)
        comp_logits = out.logits[:, start_idx:-1, :]
        comp_targets = input_ids[:, start_idx + 1 :]
        if comp_logits.shape[1] == 0 or comp_targets.shape[1] == 0:
            return comp_logits.new_zeros((comp_logits.shape[0], 0), dtype=self._torch.float32)
        return self._chunked_ce_from_logits(comp_logits, comp_targets)

    def _seq_logprobs(self, input_ids: Any, comp_start: int) -> Any:
        start_idx = max(0, comp_start - 1)
        comp_targets = input_ids[:, start_idx + 1 :]
        if comp_targets.shape[1] == 0:
            return self._torch.zeros((input_ids.shape[0], 0), device=input_ids.device, dtype=self._torch.float32)
        if self._use_chunked_backbone:
            bb_out = self.backbone(input_ids=input_ids, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            comp_hidden = hidden[:, start_idx:-1, :]
            if comp_hidden.shape[1] == 0:
                return self._torch.zeros((input_ids.shape[0], 0), device=input_ids.device, dtype=self._torch.float32)
            return self._chunked_ce_from_hidden(comp_hidden, comp_targets)
        return self._seq_logprobs_full(input_ids, comp_start)

    def _resolve_pad_token_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else 0
        return int(pad_id) if pad_id is not None else 0

    def _seq_logprobs_single_mean(self, input_ids_cpu: Any, comp_start: int) -> float:
        lp_v = self._seq_logprobs(input_ids_cpu.to(self.model.device), comp_start)
        return float(lp_v.mean().cpu().item()) if lp_v.numel() > 0 else -100.0

    def _score_batch_chunk(
        self,
        chunk: Sequence[tuple[int, Any, int, int]],
        pad_id: int,
    ) -> list[float]:
        torch = self._torch
        seq_lens = [rec[2] for rec in chunk]
        prompt_lens = [rec[3] for rec in chunk]
        max_len = max(seq_lens)
        first_dtype = chunk[0][1].dtype
        dev = self.model.device
        padded_ids = torch.full((len(chunk), max_len), pad_id, dtype=first_dtype, device=dev)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for bi, (_oi, ids_cpu, slen, _plen) in enumerate(chunk):
            padded_ids[bi, :slen] = ids_cpu.reshape(-1).to(dev)
            attn_mask[bi, :slen] = 1

        if self._use_chunked_backbone:
            bb_out = self.backbone(input_ids=padded_ids, attention_mask=attn_mask, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            chunk_scores: list[float] = []
            for bi, (_oi, _ids_cpu, slen, plen) in enumerate(chunk):
                start_idx = max(0, plen - 1)
                if slen - 1 <= start_idx:
                    chunk_scores.append(-100.0)
                    continue
                comp_hidden = hidden[bi : bi + 1, start_idx : slen - 1, :]
                comp_targets = padded_ids[bi : bi + 1, start_idx + 1 : slen]
                lp_v = self._chunked_ce_from_hidden(comp_hidden, comp_targets)
                chunk_scores.append(float(lp_v.mean().cpu().item()) if lp_v.numel() > 0 else -100.0)
            return chunk_scores

        out = self.model(input_ids=padded_ids, attention_mask=attn_mask, use_cache=False)
        return compute_batched_completion_mean_logprobs(out.logits, padded_ids, seq_lens, prompt_lens)

    def _seq_logprobs_batch(
        self,
        items: Sequence[tuple[Any, int]],
        *,
        batch_size: int = 4,
    ) -> list[float]:
        """Right-padded batched mean completion log-prob scoring with clean sequential fallback."""
        n = len(items)
        if n == 0:
            return []
        torch = self._torch
        eff_bs = max(1, int(batch_size))
        with torch.no_grad():
            if eff_bs <= 1 or n == 1:
                return [self._seq_logprobs_single_mean(ids_cpu, plen) for ids_cpu, plen in items]

            pad_id = self._resolve_pad_token_id()
            indexed = [
                (orig_idx, ids_cpu, int(ids_cpu.reshape(-1).shape[0]), int(plen))
                for orig_idx, (ids_cpu, plen) in enumerate(items)
            ]
            indexed.sort(key=lambda rec: rec[2])
            results: list[float] = [-100.0] * n

            for start in range(0, n, eff_bs):
                chunk = indexed[start : start + eff_bs]
                if len(chunk) == 1:
                    orig_idx, ids_cpu, _slen, plen = chunk[0]
                    results[orig_idx] = self._seq_logprobs_single_mean(ids_cpu, plen)
                    continue
                try:
                    chunk_scores = self._score_batch_chunk(chunk, pad_id)
                    for (orig_idx, _ids_cpu, _slen, _plen), score in zip(chunk, chunk_scores):
                        results[orig_idx] = float(score)
                except RuntimeError as exc:
                    max_len = max(rec[2] for rec in chunk)
                    print(
                        f"[routed_skill_trainer] batched probe forward fallback to sequential "
                        f"(chunk={len(chunk)}, max_len={max_len}): {exc}",
                        flush=True,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for orig_idx, ids_cpu, _slen, plen in chunk:
                        results[orig_idx] = self._seq_logprobs_single_mean(ids_cpu, plen)
            return results

    def _load_init_adapter(self, init_dir: Path) -> None:
        sd = self._load_file(str(init_dir / "adapter_model.safetensors"), device="cpu")
        loaded = 0
        with self._torch.no_grad():
            for mod_name, wr in self.wrappers.items():
                ka = f"base_model.model.{mod_name}.lora_A.weight"
                kb = f"base_model.model.{mod_name}.lora_B.weight"
                if ka in sd and kb in sd:
                    wr.lora_a.copy_(sd[ka].float().to(wr.lora_a.device))
                    wr.lora_b.copy_(sd[kb].float().to(wr.lora_b.device))
                    loaded += 1
        if loaded != len(self.wrappers):
            raise RoutedSkillTrainError("E_INIT_ADAPTER_MISMATCH", f"Loaded {loaded}/{len(self.wrappers)} from {init_dir}")

    def _load_blended_init_adapters(self, blend_specs: Sequence[Mapping[str, Any]]) -> str:
        """Phase A2 (100x RSI): Exact rank-r thin-QR + SVD projection of `sum_i w_i * (B_i @ A_i)`.

        Eliminates the naive `(w1*B1 + w2*B2)(w1*A1 + w2*A2)` cross-term corruption across
        orthogonal Kaiming subspaces in O(r^2 * (d_out + d_in)) (<5ms total for rank-16).
        """
        torch = self._torch
        valid = [
            (Path(str(sp["path"])), float(sp["weight"]))
            for sp in blend_specs
            if sp.get("path") and float(sp.get("weight", 0.0)) > 0.0
        ]
        if not valid:
            raise RoutedSkillTrainError("E_INIT_BLEND_EMPTY", "Empty init_adapter_blend specification")
        w_sum = sum(w for _, w in valid)
        norm = [(p, w / w_sum) for p, w in valid]
        sds = [(self._load_file(str(p / "adapter_model.safetensors"), device="cpu"), w, p) for p, w in norm]
        hasher = hashlib.sha256()
        for _, w, p in sds:
            hasher.update((p / "adapter_model.safetensors").read_bytes())
            hasher.update(f":{w:.6f}:".encode("utf-8"))
        loaded = 0
        with torch.no_grad():
            for mod_name, wr in self.wrappers.items():
                ka = f"base_model.model.{mod_name}.lora_A.weight"
                kb = f"base_model.model.{mod_name}.lora_B.weight"
                if all(ka in sd and kb in sd for sd, _, _ in sds):
                    r = int(wr.lora_a.shape[0])
                    b_cat = torch.cat([sd[kb].float() * w for sd, w, _ in sds], dim=1)
                    a_cat = torch.cat([sd[ka].float() for sd, _, _ in sds], dim=0)
                    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
                    q_a, r_a = torch.linalg.qr(a_cat.transpose(0, 1), mode="reduced")
                    core = r_b @ r_a.transpose(0, 1)
                    u, s, vh = torch.linalg.svd(core, full_matrices=False)
                    k = min(r, int(s.shape[0]))
                    sqrt_s = torch.sqrt(torch.clamp(s[:k], min=0.0))
                    b_proj = (q_b @ u[:, :k]) * sqrt_s.unsqueeze(0)
                    a_proj = sqrt_s.unsqueeze(1) * (vh[:k, :] @ q_a.transpose(0, 1))
                    wr.lora_a.zero_()
                    wr.lora_b.zero_()
                    wr.lora_a[:k, :].copy_(a_proj.to(wr.lora_a.device))
                    wr.lora_b[:, :k].copy_(b_proj.to(wr.lora_b.device))
                    loaded += 1
        if loaded != len(self.wrappers):
            raise RoutedSkillTrainError("E_INIT_BLEND_MISMATCH", f"Loaded {loaded}/{len(self.wrappers)} blended adapters")
        return hasher.hexdigest()[:16]

    def _snapshot_lora_state_np(self) -> dict[str, Any]:
        sd: dict[str, Any] = {}
        with self._torch.no_grad():
            for mod_name, wr in self.wrappers.items():
                sd[f"base_model.model.{mod_name}.lora_A.weight"] = (
                    wr.lora_a.detach().float().cpu().numpy().copy()
                )
                sd[f"base_model.model.{mod_name}.lora_B.weight"] = (
                    wr.lora_b.detach().float().cpu().numpy().copy()
                )
        return sd

    def _restore_lora_state_np(self, state_np: Mapping[str, Any]) -> None:
        import numpy as np

        torch = self._torch
        with torch.no_grad():
            for mod_name, wr in self.wrappers.items():
                ka = f"base_model.model.{mod_name}.lora_A.weight"
                kb = f"base_model.model.{mod_name}.lora_B.weight"
                if ka not in state_np or kb not in state_np:
                    raise RoutedSkillTrainError(
                        "E_SURGERY_STATE_MISMATCH",
                        f"Missing {ka} or {kb} when restoring LoRA weights",
                    )
                a_t = torch.from_numpy(np.ascontiguousarray(state_np[ka], dtype=np.float32))
                b_t = torch.from_numpy(np.ascontiguousarray(state_np[kb], dtype=np.float32))
                wr.lora_a.copy_(a_t.to(device=wr.lora_a.device, dtype=wr.lora_a.dtype))
                wr.lora_b.copy_(b_t.to(device=wr.lora_b.device, dtype=wr.lora_b.dtype))

    def _export_state_bf16(self) -> tuple[dict[str, Any], float]:
        torch = self._torch
        sd: dict[str, Any] = {}
        frob_sq = 0.0
        with torch.no_grad():
            for mod_name, wr in self.wrappers.items():
                delta = (wr.lora_b @ wr.lora_a) * wr.alpha_scale
                frob_sq += float(torch.sum(delta * delta).cpu().item())
                sd[f"base_model.model.{mod_name}.lora_A.weight"] = wr.lora_a.detach().to(torch.bfloat16).cpu().contiguous()
                sd[f"base_model.model.{mod_name}.lora_B.weight"] = wr.lora_b.detach().to(torch.bfloat16).cpu().contiguous()
        return sd, math.sqrt(frob_sq)

    def run_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        include_load_secs: bool = False,
        shard_index: int = 0,
        shard_count: int = 1,
    ) -> dict[str, Any]:
        torch = self._torch
        model_arch = str(manifest.get("model_arch", MODEL_ARCH_NEMOTRON))
        base_model_dir = Path(manifest["base_model_dir"])
        rank = int(manifest.get("lora_rank", 16))
        lora_alpha = float(manifest.get("lora_alpha", 32.0))
        shared_only = bool(manifest.get("shared_experts_only", False))
        if (
            model_arch != self.model_arch
            or base_model_dir != self.base_model_dir
            or rank != self.rank
            or abs(lora_alpha - self.lora_alpha) > 1e-6
            or shared_only != self.shared_only
        ):
            raise RoutedSkillTrainError(
                "E_DAEMON_CONFIG_MISMATCH",
                f"Manifest ({model_arch}, {base_model_dir}, r={rank}, a={lora_alpha}, shared={shared_only}) "
                f"does not match resident session ({self.model_arch}, {self.base_model_dir}, r={self.rank}, a={self.lora_alpha}, shared={self.shared_only})",
            )

        out_receipt = Path(manifest["out_receipt"])
        lr = float(manifest.get("learning_rate", 1.5e-4))
        kl_beta = float(manifest.get("kl_beta", 0.05))
        kl_anchor_init_adapter = bool(manifest.get("kl_anchor_init_adapter", False))
        orpo_lambda = max(0.0, float(manifest.get("orpo_lambda", 0.0)))
        orpo_beta = max(0.01, float(manifest.get("orpo_beta", 0.15)))
        orpo_diff_mask = bool(manifest.get("orpo_diff_mask", False))
        orpo_fast_2pass = bool(manifest.get("orpo_fast_2pass", True))
        surprise_alpha = float(manifest.get("surprise_weight_alpha", 0.0))
        surprise_floor = float(manifest.get("surprise_weight_floor", 0.25))
        surprise_cap = float(manifest.get("surprise_weight_cap", 4.0))
        repair_diff_weight = float(manifest.get("repair_diff_weight", 1.0))
        repair_context_weight = float(manifest.get("repair_context_weight", 1.5))
        repair_boilerplate_weight = float(manifest.get("repair_boilerplate_weight", 0.25))
        if surprise_floor <= 0.0 or surprise_cap < surprise_floor:
            raise RoutedSkillTrainError(
                "E_SURPRISE_WEIGHT_BOUNDS",
                f"Invalid surprise weighting bounds: floor={surprise_floor}, cap={surprise_cap}",
            )
        if repair_diff_weight < 1.0 or repair_context_weight <= 0.0 or repair_boilerplate_weight <= 0.0:
            raise RoutedSkillTrainError(
                "E_REPAIR_DIFF_WEIGHT_BOUNDS",
                f"Invalid repair_diff_weight bounds: diff={repair_diff_weight}, ctx={repair_context_weight}, bp={repair_boilerplate_weight}",
            )
        diff_mask_fn = None
        if repair_diff_weight > 1.0 or orpo_diff_mask:
            from repair_diff_distill import compute_token_diff_weights as diff_mask_fn
        diff_weight_cache: dict[tuple[str, str], Any] = {}
        rej_token_cache: dict[tuple[str, str], tuple[Any, int] | None] = {}
        grad_accum = int(manifest.get("grad_accum", 2))
        max_seq_len = int(manifest.get("max_seq_len", 4096))
        fail_on_truncate = bool(manifest.get("fail_on_truncate", True))
        max_epochs = float(manifest.get("max_epochs", 2.0))
        system_prompt = str(manifest.get("system_prompt", ""))
        use_chat_template = bool(manifest.get("use_chat_template", model_arch == MODEL_ARCH_QWEN4))
        enable_logit_margin_probe = bool(manifest.get("enable_logit_margin_probe", False))
        weight_surgery_sweep = bool(manifest.get("weight_surgery_sweep", False))
        surgery_include_extrapolation = bool(manifest.get("surgery_include_extrapolation", False))
        strict_weak_kill = bool(manifest.get("strict_weak_kill", False))
        probe_min_mean_delta_margin = float(manifest.get("probe_min_mean_delta_margin", 0.02))
        probe_max_antipattern_logp_shift = float(manifest.get("probe_max_antipattern_logp_shift", 0.15))
        probe_max_pairs = max(1, min(8, int(manifest.get("probe_max_pairs", 6))))
        probe_batch_size = max(1, int(manifest.get("probe_batch_size", 1)))
        eff_sc = int(shard_count) if int(shard_count) > 1 else int(manifest.get("shard_count", 1))
        eff_si = int(shard_index) if int(shard_count) > 1 else int(manifest.get("shard_index", shard_index))
        sharded_jobs = select_manifest_job_shard(list(manifest["jobs"]), shard_index=eff_si, shard_count=eff_sc)

        t_run = time.perf_counter()
        job_receipts: list[dict[str, Any]] = []
        total_train_steps = 0
        total_train_secs = 0.0

        def _score_rej_orpo(lp_rej: Any, full_ids_cpu: Any, p_len: int, rej_ids_cpu: Any, rej_p_len: int, c_text: str, orpo_rej_text: str) -> Any:
            score = lp_rej.mean()
            if orpo_diff_mask and diff_mask_fn is not None:
                rdk = ("rej_mask", c_text, orpo_rej_text)
                if rdk not in diff_weight_cache:
                    rmask = diff_mask_fn(
                        full_ids_cpu[0, p_len:].tolist(), rej_ids_cpu[0, rej_p_len:].tolist(),
                        diff_weight=max(2.0, repair_diff_weight), context_weight=repair_context_weight,
                        boilerplate_weight=repair_boilerplate_weight, context_radius=2, normalize_mean=True,
                    )
                    diff_weight_cache[rdk] = torch.tensor(rmask.weights, dtype=torch.float32)
                rw_cpu = diff_weight_cache[rdk]
                if rw_cpu.numel() == lp_rej.numel():
                    rw = rw_cpu.to(device=lp_rej.device, dtype=lp_rej.dtype).view_as(lp_rej)
                    score = ((rw / rw.mean().clamp_min(1e-6)) * lp_rej).mean()
            return score

        def _get_cached_ref(
            p_text: str,
            c_text: str,
            *,
            anchor_tag: str = "base",
            use_loaded_lora: bool = False,
            row_system_prompt: str | None = None,
        ) -> tuple[Any, int, Any] | None:
            eff_sys = system_prompt if row_system_prompt is None else row_system_prompt
            key = hashlib.sha256(
                f"{anchor_tag}\0{eff_sys}\0{int(use_chat_template)}\0{max_seq_len}\0{p_text}\0{c_text}".encode("utf-8")
            ).hexdigest()
            if key in self.ref_cache:
                return self.ref_cache[key]
            if len(self.ref_cache) >= MAX_REF_CACHE_ENTRIES:
                self.ref_cache.clear()
            full_ids_cpu, p_len = tokenize_training_pair(
                self.tokenizer, p_text, c_text, max_seq_len=max_seq_len,
                model_arch=model_arch, system_prompt=eff_sys, use_chat_template=use_chat_template,
            )
            if full_ids_cpu.shape[1] >= max_seq_len:
                if fail_on_truncate:
                    raise RoutedSkillTrainError("VOID_TRAJ_TRUNCATED", f"Training trajectory length {int(full_ids_cpu.shape[1])} >= max_seq_len={max_seq_len}")
                self.ref_cache[key] = None
                return None
            with torch.no_grad():
                self._set_lora_enabled(use_loaded_lora)
                dev_ids = full_ids_cpu.to(self.model.device)
                lp_ref_dev = self._seq_logprobs(dev_ids, p_len)
                lp_ref = lp_ref_dev.cpu()
                del lp_ref_dev, dev_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if lp_ref.numel() == 0:
                self.ref_cache[key] = None
                return None
            self.ref_cache[key] = (full_ids_cpu, p_len, lp_ref)
            return self.ref_cache[key]

        for orig_idx, job in sharded_jobs:
            job_name = str(job["adapter_name"])
            out_dir = Path(job["out_adapter_dir"])
            init_dir_raw = job.get("init_adapter_dir")
            seed = int(job.get("seed", 20261206 + orig_idx * 97))
            placebo_shuf = bool(job.get("placebo_shuffled", False))
            pos_path = Path(job["sft_jsonl"])
            rep_path = Path(job["replay_jsonl"])
            pos_rows = [json.loads(l) for l in pos_path.read_text(encoding="utf-8").splitlines() if l.strip()] if pos_path.is_file() else []
            rep_rows = [json.loads(l) for l in rep_path.read_text(encoding="utf-8").splitlines() if l.strip()] if rep_path.is_file() else []
            req_steps = int(job.get("max_steps", 20))
            if req_steps == 0:
                if not init_dir_raw or not Path(init_dir_raw).is_dir():
                    raise RoutedSkillTrainError("E_ZERO_STEPS_WITHOUT_INIT", f"Job {job_name!r} requested max_steps=0 without existing init_adapter_dir={init_dir_raw!r}")
                export_info = carry_forward_peft_adapter_dir(Path(init_dir_raw), out_dir)
                print(f"[routed_skill_trainer] carried_forward adapter={job_name} from={init_dir_raw} sha={export_info['weights_sha256'][:12]}", flush=True)
                job_receipts.append(export_info | {
                    "adapter_name": job_name, "manifest_job_index": orig_idx, "skipped": False, "carried_forward": True,
                    "init_from": str(init_dir_raw), "n_pos": len(pos_rows), "n_replay": len(rep_rows),
                    "n_unique": len({str(r.get("task_id", i)) for i, r in enumerate(pos_rows + rep_rows)}),
                    "max_steps": 0, "requested_steps": 0, "executed_steps": 0, "realized_epochs": 0.0,
                    "final_loss": 0.0, "mean_kl": 0.0, "max_step_kl": 0.0, "delta_frob": 0.0, "placebo_shuffled": placebo_shuf,
                    "logit_margin_probe": None, "weight_surgery_sweep": None, "elapsed_secs": 0.0, "secs_per_step": 0.0,
                })
                continue
            job_lr = float(job.get("learning_rate", lr))
            unique_ids = {str(r.get("task_id", i)) for i, r in enumerate(pos_rows + rep_rows)}
            cap_by_pos_only = bool(job.get("cap_steps_by_pos_only", False))
            pos_unique_ids = {str(r.get("task_id", i)) for i, r in enumerate(pos_rows)}
            eff_steps = compute_dynamic_step_cap(
                requested_steps=req_steps,
                n_unique_samples=len(pos_unique_ids) if cap_by_pos_only else len(unique_ids),
                grad_accum=grad_accum,
                max_epochs=max_epochs,
                n_pos_samples=len(pos_rows),
                has_replay=False if cap_by_pos_only else (len(rep_rows) > 0),
            )
            if not pos_rows or eff_steps <= 0:
                job_receipts.append({"adapter_name": job_name, "manifest_job_index": orig_idx, "skipped": True, "reason": "no_positive_samples"})
                continue

            init_blend = job.get("init_adapter_blend")
            blend_digest: str | None = None
            if isinstance(init_blend, list) and len(init_blend) >= 2:
                blend_digest = self._load_blended_init_adapters(init_blend)
            elif init_dir_raw:
                self._load_init_adapter(Path(init_dir_raw))
            else:
                for k_i, wr in enumerate(self.wrappers.values()):
                    wr.reset_lora(seed=seed + k_i * 13)

            run_probe_or_sweep = (enable_logit_margin_probe or weight_surgery_sweep) and (not placebo_shuf)
            has_nonzero_init = bool(init_dir_raw or blend_digest)
            init_sd_snapshot: dict[str, Any] | None = (
                self._snapshot_lora_state_np() if (run_probe_or_sweep and has_nonzero_init) else None
            )

            batches, verdict_corr = build_cluster_schedule(
                recovered_misses=pos_rows,
                in_cluster_replay=rep_rows,
                exact_steps=eff_steps,
                grad_accum=grad_accum,
                seed=seed,
                placebo_shuffled=placebo_shuf,
                preserve_replay_order=bool(job.get("preserve_replay_order", False)),
                replay_every_n_steps=int(job.get("replay_every_n_steps", 1)),
            )

            use_init_kl_anchor = bool(kl_anchor_init_adapter and (init_dir_raw or blend_digest))
            init_ref_cache: dict[tuple[str, str, str], tuple[Any, int, Any] | None] = {}
            if use_init_kl_anchor:
                if blend_digest:
                    anchor_tag = f"blend:{blend_digest}"
                else:
                    init_weights_path = Path(init_dir_raw) / "adapter_model.safetensors"
                    anchor_tag = f"init:{hashlib.sha256(init_weights_path.read_bytes()).hexdigest()[:16]}"
                # Precompute exact Step-0 parent-adapter reference logprobs BEFORE any optimizer step.
                self.model.eval()
                for mb in batches:
                    for rec in mb:
                        row_sys = _resolve_row_system_prompt(rec, system_prompt)
                        pk = (row_sys, str(rec.get("prompt", "")), str(rec.get("completion", "")))
                        if pk not in init_ref_cache:
                            init_ref_cache[pk] = _get_cached_ref(pk[1], pk[2], anchor_tag=anchor_tag, use_loaded_lora=True, row_system_prompt=row_sys)
                            if len(init_ref_cache) % 25 == 0:
                                cur_gb = round(torch.cuda.max_memory_allocated() / (1024.0**3), 2) if torch.cuda.is_available() else 0.0
                                print(f"[routed_skill_trainer] job={job_name} ref_cache={len(init_ref_cache)} gpu_gb={cur_gb:.2f}", flush=True)
                print(f"[routed_skill_trainer] job={job_name} ref_cache_done={len(init_ref_cache)}", flush=True)

            raw_l6 = job.get("last_sixth_lr_scale")
            if raw_l6 is None:
                raw_l6 = manifest.get("last_sixth_lr_scale", 1.0)
            last_sixth_lr_scale = float(1.0 if raw_l6 is None else raw_l6)
            lora_params, param_groups = build_last_sixth_param_groups(
                self.wrappers, model_arch=model_arch, job_lr=job_lr, last_sixth_lr_scale=last_sixth_lr_scale,
            )
            opt = torch.optim.AdamW(param_groups, lr=job_lr, weight_decay=0.0)
            self.model.train()
            t_j = time.perf_counter()
            losses: list[float] = []
            kls: list[float] = []
            orpo_losses: list[float] = []
            orpo_pairs_used = 0
            repair_diff_pairs_used = 0

            for step_i, mb in enumerate(batches):
                lr_mult = cosine_lr_multiplier(step_i, len(batches))
                for pg in opt.param_groups:
                    pg["lr"] = job_lr * lr_mult * float(pg.get("lr_scale", 1.0))
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                step_kl = 0.0
                valid_mb = 0
                for rec in mb:
                    row_sys = _resolve_row_system_prompt(rec, system_prompt)
                    p_text = str(rec.get("prompt", ""))
                    c_text = str(rec.get("completion", ""))
                    cached = (
                        init_ref_cache.get((row_sys, p_text, c_text))
                        if use_init_kl_anchor
                        else _get_cached_ref(p_text, c_text, anchor_tag="base", use_loaded_lora=False, row_system_prompt=row_sys)
                    )
                    if cached is None:
                        continue
                    full_ids_cpu, p_len, lp_ref_cpu = cached
                    # Phase A1 (100x RSI v2): Exact 2-Pass Fast LoRA-Grad-Buffer ORPO + optional diff-masked margin.
                    # Computes `rejected` ONCE via `torch.autograd.grad(..., lora_params)` (6.8 MB LoRA grads,
                    # zero interference with accumulated microbatch `p.grad`, 1x peak VRAM, ~33% faster than 3-pass!).
                    orpo_rej_text = str(rec.get("orpo_rejected") or rec.get("turn0_rejected") or "").strip()
                    if orpo_rej_text and c_text.lstrip().startswith("```") and not orpo_rej_text.startswith("```"):
                        fence_lang = c_text.lstrip().splitlines()[0].strip()[3:].strip() or "rust"
                        orpo_rej_text = f"```{fence_lang}\n{orpo_rej_text}\n```"

                    rej_orpo_grads: tuple[Any, ...] | None = None
                    rej_orpo_val: float | None = None
                    rej_ids_cpu_cached: Any = None
                    rej_p_len_cached: int = 0
                    if orpo_lambda > 0.0 and not placebo_shuf and orpo_rej_text and orpo_rej_text != c_text.strip():
                        rk = (row_sys, p_text, orpo_rej_text)
                        if rk not in rej_token_cache:
                            r_ids, r_plen = tokenize_training_pair(
                                self.tokenizer, p_text, orpo_rej_text, max_seq_len=max_seq_len,
                                model_arch=model_arch, system_prompt=row_sys, use_chat_template=use_chat_template,
                            )
                            if r_ids.shape[1] >= max_seq_len:
                                if fail_on_truncate:
                                    raise RoutedSkillTrainError("VOID_TRAJ_TRUNCATED", f"ORPO rejected trajectory length {int(r_ids.shape[1])} >= max_seq_len={max_seq_len}")
                                rej_token_cache[rk] = None
                            else:
                                rej_token_cache[rk] = (r_ids, r_plen)
                        cached_rej = rej_token_cache[rk]
                        if cached_rej is not None:
                            rej_ids_cpu_cached, rej_p_len_cached = cached_rej
                            if orpo_fast_2pass:
                                self._set_lora_enabled(True)
                                rej_ids_dev = rej_ids_cpu_cached.to(self.model.device)
                                lp_rej = self._seq_logprobs(rej_ids_dev, rej_p_len_cached)
                                if lp_rej.numel() > 0:
                                    rej_score = _score_rej_orpo(lp_rej, full_ids_cpu, p_len, rej_ids_cpu_cached, rej_p_len_cached, c_text, orpo_rej_text)
                                    rej_orpo_val = float(rej_score.detach().item())
                                    rej_orpo_grads = torch.autograd.grad(rej_score, lora_params, retain_graph=False, create_graph=False, allow_unused=True)
                                    del rej_score
                                del lp_rej, rej_ids_dev

                    full_ids = full_ids_cpu.to(self.model.device)
                    lp_ref = lp_ref_cpu.to(self.model.device)
                    self._set_lora_enabled(True)
                    lp_cur = self._seq_logprobs(full_ids, p_len)
                    if lp_cur.numel() == 0:
                        del rej_orpo_grads
                        continue
                    tok_w = None
                    chosen_diff_w = None
                    if surprise_alpha > 0.0:
                        surp = torch.clamp(-lp_ref.detach(), min=0.0, max=10.0)
                        tok_w = torch.clamp(surprise_floor + surprise_alpha * surp, min=surprise_floor, max=surprise_cap)
                    if diff_mask_fn is not None and not placebo_shuf:
                        rej_text = orpo_rej_text
                        if rej_text and rej_text != c_text.strip():
                            dk = (rej_text, c_text)
                            if dk not in diff_weight_cache:
                                comp_ids = full_ids_cpu[0, p_len:].tolist()
                                if rej_ids_cpu_cached is not None:
                                    rej_ids = rej_ids_cpu_cached[0, rej_p_len_cached:].tolist()
                                else:
                                    rej_full_ids_cpu, rej_p_len = tokenize_training_pair(
                                        self.tokenizer, p_text, rej_text, max_seq_len=max_seq_len,
                                        model_arch=model_arch, system_prompt=row_sys, use_chat_template=use_chat_template,
                                    )
                                    rej_ids = rej_full_ids_cpu[0, rej_p_len:].tolist()
                                mask_res = diff_mask_fn(
                                    rej_ids, comp_ids,
                                    diff_weight=repair_diff_weight if repair_diff_weight > 1.0 else 2.0,
                                    context_weight=repair_context_weight, boilerplate_weight=repair_boilerplate_weight,
                                    context_radius=2, normalize_mean=True,
                                )
                                diff_weight_cache[dk] = torch.tensor(mask_res.weights, dtype=torch.float32)
                            dw_cpu = diff_weight_cache[dk]
                            if dw_cpu.numel() == lp_cur.numel():
                                dw = dw_cpu.to(device=lp_cur.device, dtype=lp_cur.dtype).view_as(lp_cur)
                                chosen_diff_w = dw / dw.mean().clamp_min(1e-6)
                                if repair_diff_weight > 1.0:
                                    tok_w = dw if tok_w is None else (tok_w * dw)
                                    repair_diff_pairs_used += 1
                    if tok_w is not None:
                        tok_w = tok_w / tok_w.mean().clamp_min(1e-6)
                        sft_nll = -(tok_w * lp_cur).mean()
                    else:
                        sft_nll = -lp_cur.mean()
                    delta_lp = torch.clamp(lp_ref - lp_cur, -5.0, 5.0)
                    kl = torch.clamp((torch.exp(delta_lp) - delta_lp - 1.0).mean(), max=20.0)

                    orpo_rej_pack: tuple[Any, int, float] | None = None
                    orpo_cur_coeff = 0.0
                    orpo_cur_score = (chosen_diff_w * lp_cur).mean() if (orpo_diff_mask and chosen_diff_w is not None) else lp_cur.mean()
                    if rej_orpo_grads is not None and rej_orpo_val is not None:
                        margin_val = float(orpo_beta * (orpo_cur_score.detach().item() - rej_orpo_val))
                        sig_neg = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, margin_val))))
                        orpo_val = math.log1p(math.exp(-margin_val)) if margin_val >= 0.0 else (-margin_val + math.log1p(math.exp(margin_val)))
                        orpo_losses.append(orpo_val)
                        orpo_pairs_used += 1
                        orpo_cur_coeff = orpo_lambda * orpo_beta * sig_neg
                    elif (not orpo_fast_2pass) and orpo_lambda > 0.0 and not placebo_shuf and rej_ids_cpu_cached is not None:
                        with torch.no_grad():
                            lp_rej_ng = self._seq_logprobs(rej_ids_cpu_cached.to(self.model.device), rej_p_len_cached)
                        if lp_rej_ng.numel() > 0:
                            rej_ng_score = _score_rej_orpo(lp_rej_ng, full_ids_cpu, p_len, rej_ids_cpu_cached, rej_p_len_cached, c_text, orpo_rej_text)
                            margin_val = float(orpo_beta * (orpo_cur_score.detach().item() - rej_ng_score.item()))
                            sig_neg = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, margin_val))))
                            orpo_val = math.log1p(math.exp(-margin_val)) if margin_val >= 0.0 else (-margin_val + math.log1p(math.exp(margin_val)))
                            orpo_losses.append(orpo_val)
                            orpo_pairs_used += 1
                            orpo_cur_coeff = orpo_lambda * orpo_beta * sig_neg
                            orpo_rej_pack = (rej_ids_cpu_cached, rej_p_len_cached, orpo_cur_coeff)
                        del lp_rej_ng

                    loss_p1 = (sft_nll + kl_beta * kl - orpo_cur_coeff * orpo_cur_score) / float(len(mb))
                    loss_p1.backward()
                    cur_score_det = float(orpo_cur_score.detach().cpu().item())
                    has_orpo = (rej_orpo_grads is not None) or (orpo_rej_pack is not None)
                    step_loss += float(loss_p1.detach().cpu().item()) + (
                        (orpo_lambda * orpo_losses[-1] + orpo_cur_coeff * cur_score_det) / float(len(mb))
                        if has_orpo
                        else 0.0
                    )
                    step_kl += float(kl.detach().cpu().item()) / float(len(mb))
                    valid_mb += 1
                    del loss_p1, sft_nll, kl, lp_cur, lp_ref, full_ids, orpo_cur_score

                    if rej_orpo_grads is not None:
                        scale_rej = float(orpo_cur_coeff) / float(len(mb))
                        for p_l, g_r in zip(lora_params, rej_orpo_grads):
                            if g_r is None:
                                continue
                            if p_l.grad is None:
                                p_l.grad = (scale_rej * g_r).detach().clone()
                            else:
                                p_l.grad.add_(g_r, alpha=scale_rej)
                        del rej_orpo_grads
                    elif orpo_rej_pack is not None:
                        rej_ids_cpu, rej_p_len_orpo, coeff = orpo_rej_pack
                        rej_ids_dev = rej_ids_cpu.to(self.model.device)
                        lp_rej_g = self._seq_logprobs(rej_ids_dev, rej_p_len_orpo)
                        if lp_rej_g.numel() > 0:
                            rej_g_score = _score_rej_orpo(lp_rej_g, full_ids_cpu, p_len, rej_ids_cpu, rej_p_len_orpo, c_text, orpo_rej_text)
                            loss_p2 = (coeff * rej_g_score) / float(len(mb))
                            loss_p2.backward()
                            del loss_p2, rej_g_score
                        del lp_rej_g, rej_ids_dev, orpo_rej_pack
                if valid_mb > 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    losses.append(step_loss)
                    kls.append(step_kl)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (step_i + 1) % 10 == 0 or (step_i + 1) == len(batches):
                    cur_gb = round(torch.cuda.max_memory_allocated() / (1024.0**3), 2) if torch.cuda.is_available() else 0.0
                    print(f"[routed_skill_trainer] job={job_name} step={step_i + 1}/{len(batches)} loss={step_loss:.4f} kl={step_kl:.4f} gpu_gb={cur_gb:.2f}", flush=True)

            j_secs = round(time.perf_counter() - t_j, 2)
            total_train_steps += len(losses)
            total_train_secs += j_secs

            logit_margin_probe_info: dict[str, Any] | None = None
            weight_surgery_sweep_info: dict[str, Any] | None = None
            if run_probe_or_sweep:
                from logit_margin_probe import evaluate_logit_margin_probe

                t_probe = time.perf_counter()
                raw_probe_pairs = build_dev_logit_probe_pairs(
                    pos_rows, max_task_pairs=probe_max_pairs, data_path=pos_path
                )
                tok_map: dict[tuple[str, str], tuple[Any, int]] = {}
                valid_pairs = []
                for pr in raw_probe_pairs:
                    g_key, b_key = (pr.prompt, pr.good_completion), (pr.prompt, pr.bad_completion)
                    for key in (g_key, b_key):
                        if key not in tok_map:
                            k_ids, k_plen = tokenize_training_pair(
                                self.tokenizer, key[0], key[1], max_seq_len=max_seq_len,
                                model_arch=model_arch, system_prompt=system_prompt, use_chat_template=use_chat_template,
                            )
                            if k_ids.shape[1] < max_seq_len and k_ids.shape[1] > k_plen:
                                tok_map[key] = (k_ids, k_plen)
                    if g_key in tok_map and b_key in tok_map:
                        valid_pairs.append(pr)

                task_pair_count = sum(1 for pr in valid_pairs if not pr.is_antipattern)
                if valid_pairs:
                    self.model.eval()
                    trained_sd_snapshot: dict[str, Any] | None = (
                        self._snapshot_lora_state_np() if (weight_surgery_sweep or has_nonzero_init) else None
                    )
                    anti_pairs = [pr for pr in valid_pairs if pr.is_antipattern]
                    task_pairs = [pr for pr in valid_pairs if not pr.is_antipattern]
                    anti_tok_keys = _unique_probe_pair_keys(anti_pairs)
                    anti_tok_key_set = set(anti_tok_keys)
                    task_tok_keys = [k for k in _unique_probe_pair_keys(task_pairs) if k not in anti_tok_key_set]

                    with torch.no_grad():
                        def _score_tok_keys(keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], float]:
                            if not keys:
                                return {}
                            items = [tok_map[k] for k in keys]
                            scores = self._seq_logprobs_batch(items, batch_size=probe_batch_size)
                            return {k: sc for k, sc in zip(keys, scores)}

                        # Score parent ONCE using batched scoring (loaded init LoRA if warm-started, else base model)
                        if has_nonzero_init and init_sd_snapshot is not None:
                            self._restore_lora_state_np(init_sd_snapshot)
                            self._set_lora_enabled(True)
                        else:
                            self._set_lora_enabled(False)
                        parent_scores: dict[tuple[str, str], float] = {}
                        if anti_tok_keys:
                            parent_scores.update(_score_tok_keys(anti_tok_keys))
                        if task_tok_keys:
                            parent_scores.update(_score_tok_keys(task_tok_keys))

                        def _eval_current_child() -> Any:
                            self._set_lora_enabled(True)
                            child_scores: dict[tuple[str, str], float] = {}
                            if anti_tok_keys:
                                child_scores.update(_score_tok_keys(anti_tok_keys))
                            if task_tok_keys:
                                child_scores.update(_score_tok_keys(task_tok_keys))
                            return evaluate_logit_margin_probe(
                                valid_pairs,
                                parent_model="parent",
                                child_model="child",
                                score_completion_mean_logp=lambda m, p, c: (
                                    parent_scores[(p, c)] if m == "parent" else child_scores[(p, c)]
                                ),
                                min_mean_delta_margin=probe_min_mean_delta_margin,
                                max_antipattern_logp_shift=probe_max_antipattern_logp_shift,
                            )

                        # Guard W1: only run multi-candidate surgery sweep when >= 1 real DEV task pair exists
                        # (preventing candidate selection solely on 2 tiny static antipattern pairs).
                        if weight_surgery_sweep and task_pair_count > 0 and trained_sd_snapshot is not None:
                            t_sweep = time.perf_counter()
                            cand_spectral_metrics: dict[str, dict[str, Any]] = {}
                            job_mean_kl_for_extrap = (
                                float(sum(kls) / max(1, len(kls))) if kls else 0.0
                            )
                            # Vault Note 221 KL Law: only allow 1.25x extrapolation when mean_kl <= 0.025
                            # (prevents high-KL over-extrapolation collapse on converged 12-step SVD blends).
                            eff_include_extrap = bool(surgery_include_extrapolation) and (
                                job_mean_kl_for_extrap <= 0.025
                            )
                            candidates = build_weight_surgery_candidates(
                                init_sd_snapshot if has_nonzero_init else None,
                                trained_sd_snapshot,
                                metrics_out=cand_spectral_metrics,
                                include_extrapolation=eff_include_extrap,
                            )
                            cand_map = {cname: csd for cname, csd in candidates}
                            cand_names = [cname for cname, _ in candidates]
                            active_cand: list[str | None] = [None]

                            def _score_cand_keys(
                                cname: str,
                                keys: Sequence[tuple[str, str]],
                            ) -> dict[tuple[str, str], float]:
                                if active_cand[0] != cname:
                                    self._restore_lora_state_np(cand_map[cname])
                                    self._set_lora_enabled(True)
                                    active_cand[0] = cname
                                return _score_tok_keys(keys)

                            sweep_res = evaluate_surgery_candidates_antipattern_first(
                                cand_names,
                                valid_pairs,
                                parent_scores,
                                _score_cand_keys,
                                min_mean_delta_margin=probe_min_mean_delta_margin,
                                max_antipattern_logp_shift=probe_max_antipattern_logp_shift,
                            )
                            best_name = sweep_res.best_name
                            best_summary = sweep_res.best_summary
                            sel_reason = sweep_res.selection_reason
                            # Restore winning surgery candidate into self.wrappers BEFORE _export_state_bf16()!
                            if active_cand[0] != best_name:
                                self._restore_lora_state_np(cand_map[best_name])
                            self._set_lora_enabled(True)
                            sweep_secs = round(time.perf_counter() - t_sweep, 3)
                            raw_summ, raw_ep = next(
                                ((s, ep) for n, s, ep in sweep_res.candidate_results if n == "raw_trained"),
                                (best_summary, False),
                            )
                            weight_surgery_sweep_info = {
                                "selected_candidate": best_name, "selection_reason": sel_reason,
                                "surgery_include_extrapolation": surgery_include_extrapolation,
                                "raw_trained_delta_margin": None if raw_ep else raw_summ.mean_delta_margin,
                                "raw_trained_pair_count": raw_summ.pair_count, "raw_trained_early_pruned": raw_ep,
                                "selected_delta_margin": best_summary.mean_delta_margin,
                                "probe_batch_size": probe_batch_size, "probe_max_pairs": probe_max_pairs,
                                "early_pruned_count": sum(1 for _, _, ep in sweep_res.candidate_results if ep),
                                "all_early_pruned_fallback": sweep_res.all_early_pruned_fallback, "elapsed_secs": sweep_secs,
                                "candidates": [
                                    {
                                        "name": n, "verdict": s.verdict.value, "mean_delta_margin": s.mean_delta_margin,
                                        "improved_pairs": s.improved_pairs, "antipattern_inflations": s.antipattern_inflations,
                                        "early_pruned": ep, "spectral_metrics": cand_spectral_metrics.get(n, {}),
                                    }
                                    for n, s, ep in sweep_res.candidate_results
                                ],
                            }
                            probe_summary = best_summary
                        else:
                            if has_nonzero_init and trained_sd_snapshot is not None:
                                self._restore_lora_state_np(trained_sd_snapshot)
                            probe_summary = _eval_current_child()

                    probe_secs = round(time.perf_counter() - t_probe, 3)
                    task_items = [it for it in probe_summary.items if not it.is_antipattern]
                    task_only_delta = (
                        round(sum(it.delta_margin for it in task_items) / len(task_items), 6)
                        if task_items
                        else None
                    )
                    # Guard W1: if 0 DEV task pairs exist (antipattern-only probe), never fire PROBE_WEAK_MARGIN
                    # (only PROBE_REJECT_POISONED if an antipattern inflated); if task pairs exist, compute
                    # weak-margin verdict strictly on task_only_delta so static antipatterns don't dilute it!
                    eff_verdict = probe_summary.verdict.value
                    if probe_summary.antipattern_inflations > 0:
                        eff_verdict = "PROBE_REJECT_POISONED"
                    elif task_pair_count == 0:
                        eff_verdict = "PROBE_PASS"
                    elif task_only_delta is not None:
                        eff_verdict = (
                            "PROBE_PASS"
                            if task_only_delta >= probe_min_mean_delta_margin
                            else "PROBE_WEAK_MARGIN"
                        )
                    logit_margin_probe_info = {
                        "verdict": eff_verdict, "mean_delta_margin": probe_summary.mean_delta_margin,
                        "task_only_mean_delta_margin": task_only_delta, "task_pair_count": task_pair_count,
                        "mean_parent_margin": probe_summary.mean_parent_margin, "mean_child_margin": probe_summary.mean_child_margin,
                        "improved_pairs": probe_summary.improved_pairs, "antipattern_inflations": probe_summary.antipattern_inflations,
                        "pair_count": probe_summary.pair_count, "probe_batch_size": probe_batch_size,
                        "probe_max_pairs": probe_max_pairs, "elapsed_secs": probe_secs,
                    }
                    del trained_sd_snapshot
                self._set_lora_enabled(True)
            del init_sd_snapshot

            sd_bf16, frob = self._export_state_bf16()
            export_info = write_peft_adapter_dir(
                out_dir=out_dir, lora_state_bf16=sd_bf16, rank=rank, lora_alpha=lora_alpha,
                target_modules=target_modules_for_arch(model_arch, shared_experts_only=shared_only),
            )
            del opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            alloc_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            print(
                f"[routed_skill_trainer] done adapter={job_name} steps={len(losses)}/{eff_steps} "
                f"loss={losses[-1] if losses else 0.0:.4f} kl={sum(kls)/max(1,len(kls)):.4f} "
                f"frob={frob:.4f} secs={j_secs}s ({j_secs/max(1,len(losses)):.2f}s/step) gpu_gb={alloc_gb:.2f}",
                flush=True,
            )
            job_receipts.append(
                export_info
                | {
                    "adapter_name": job_name, "manifest_job_index": orig_idx, "skipped": False,
                    "init_from": f"blend:{blend_digest}" if blend_digest else (str(init_dir_raw) if init_dir_raw else "G0_raw"),
                    "init_adapter_blend": init_blend if blend_digest else None,
                    "kl_anchor": ("blended_init_adapter" if blend_digest else "init_adapter") if use_init_kl_anchor else "G0_raw",
                    "n_pos": len(pos_rows), "n_replay": len(rep_rows), "n_unique": len(unique_ids),
                    "requested_steps": req_steps, "executed_steps": len(losses),
                    "realized_epochs": round((len(losses) * grad_accum) / max(1.0, float(len(unique_ids))), 3),
                    "last_sixth_lr_scale": round(last_sixth_lr_scale, 6),
                    "final_loss": round(losses[-1], 6) if losses else 0.0,
                    "mean_kl": round(sum(kls) / max(1, len(kls)), 6),
                    "max_step_kl": round(max(kls) if kls else 0.0, 6),
                    "orpo_active": bool(orpo_lambda > 0.0 and not placebo_shuf),
                    "orpo_lambda": 0.0 if placebo_shuf else orpo_lambda,
                    "orpo_diff_mask": bool(orpo_diff_mask and not placebo_shuf),
                    "orpo_fast_2pass": bool(orpo_fast_2pass), "orpo_pairs_used": orpo_pairs_used,
                    "mean_orpo_loss": round(sum(orpo_losses) / max(1, len(orpo_losses)), 6) if orpo_losses else 0.0,
                    "repair_diff_pairs_used": repair_diff_pairs_used, "delta_frob": round(frob, 6),
                    "verdict_corr": verdict_corr, "placebo_shuffled": placebo_shuf,
                    "logit_margin_probe": logit_margin_probe_info, "weight_surgery_sweep": weight_surgery_sweep_info,
                    "elapsed_secs": j_secs, "secs_per_step": round(j_secs / max(1, len(losses)), 3),
                }
            )

        pre_eval_gate_verdict = compute_pre_eval_gate_verdict(
            job_receipts, enable_logit_margin_probe=enable_logit_margin_probe, strict_weak_kill=strict_weak_kill,
        )
        reported_load = self.load_secs if include_load_secs else 0.0
        elapsed_run = round(time.perf_counter() - t_run + reported_load, 2)
        receipt = {
            "schema": "nemotron_routed_skill.train_receipt.v1",
            "model_arch": model_arch, "chat_template_applied": use_chat_template,
            "base_model_dir": str(base_model_dir), "target_module_count": len(self.wrappers),
            "shared_experts_only": shared_only, "lora_rank": rank, "lora_alpha": lora_alpha, "kl_beta": kl_beta,
            "surprise_weight_alpha": surprise_alpha, "surprise_weight_floor": surprise_floor, "surprise_weight_cap": surprise_cap,
            "repair_diff_weight": repair_diff_weight, "repair_context_weight": repair_context_weight,
            "repair_boilerplate_weight": repair_boilerplate_weight, "grad_accum": grad_accum,
            "step0_max_lp_diff": round(self.step0_diff, 8),
            "enable_logit_margin_probe": enable_logit_margin_probe, "weight_surgery_sweep": weight_surgery_sweep,
            "surgery_include_extrapolation": surgery_include_extrapolation, "strict_weak_kill": strict_weak_kill,
            "pre_eval_gate_verdict": pre_eval_gate_verdict, "load_secs": reported_load,
            "resident_daemon": not include_load_secs, "shard_index": eff_si, "shard_count": eff_sc,
            "total_train_steps": total_train_steps, "total_train_secs": round(total_train_secs, 2),
            "mean_secs_per_step": round(total_train_secs / max(1, total_train_steps), 3),
            "total_elapsed_secs": elapsed_run, "jobs": job_receipts,
        }
        eff_receipt = shard_receipt_path(out_receipt, eff_si, eff_sc)
        _atomic_write_json(eff_receipt, receipt)
        if eff_sc > 1:
            all_paths = [shard_receipt_path(out_receipt, k, eff_sc) for k in range(eff_sc)]
            if all(p.is_file() for p in all_paths):
                merge_sharded_receipts([json.loads(p.read_text(encoding="utf-8")) for p in all_paths], out_receipt=out_receipt)
        return receipt


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o644)
    except OSError:
        pass
    os.replace(tmp, path)


def run_multi_cluster_manifest(manifest_path: Path, *, shard_index: int = 0, shard_count: int = 1) -> dict[str, Any]:
    """Load 30B Nemotron ONCE and train all requested (or sharded) cluster PEFT adapters sequentially."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    select_manifest_job_shard(list(manifest.get("jobs") or []), shard_index=shard_index, shard_count=shard_count)
    session = _ResidentTrainerSession(
        base_model_dir=Path(manifest["base_model_dir"]),
        model_arch=str(manifest.get("model_arch", MODEL_ARCH_NEMOTRON)),
        rank=int(manifest.get("lora_rank", 16)),
        lora_alpha=float(manifest.get("lora_alpha", 32.0)),
        shared_only=bool(manifest.get("shared_experts_only", False)),
    )
    return session.run_manifest(manifest, include_load_secs=True, shard_index=shard_index, shard_count=shard_count)


def serve_trainer_daemon(
    daemon_dir: Path,
    *,
    base_model_dir: Path,
    model_arch: str = MODEL_ARCH_NEMOTRON,
    rank: int = 16,
    lora_alpha: float = 32.0,
    shared_only: bool = False,
    poll_secs: float = 0.5,
) -> None:
    """Offline `--network none` resident trainer daemon: loads 30B BF16 base weights ONCE and serves queued manifests."""
    pending_dir = daemon_dir / "pending"
    done_dir = daemon_dir / "done"
    failed_dir = daemon_dir / "failed"
    for d in (pending_dir, done_dir, failed_dir):
        d.mkdir(parents=True, exist_ok=True)
    ready_file = daemon_dir / "ready.json"
    if ready_file.exists():
        ready_file.unlink()
    session = _ResidentTrainerSession(
        base_model_dir=base_model_dir,
        model_arch=model_arch,
        rank=rank,
        lora_alpha=lora_alpha,
        shared_only=shared_only,
    )
    _atomic_write_json(
        ready_file,
        {
            "status": "ready",
            "pid": os.getpid(),
            "base_model_dir": str(base_model_dir),
            "model_arch": model_arch,
            "lora_rank": rank,
            "lora_alpha": lora_alpha,
            "shared_experts_only": shared_only,
            "load_secs": session.load_secs,
            "step0_max_lp_diff": round(session.step0_diff, 8),
            "target_module_count": len(session.wrappers),
            "trainer_capabilities": list(TRAINER_CAPABILITIES),
        },
    )
    print(f"[routed_skill_trainer] daemon ready at {daemon_dir} (load_secs={session.load_secs}s)", flush=True)
    while True:
        reqs = sorted(pending_dir.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime)
        if not reqs:
            time.sleep(poll_secs)
            continue
        req_path = reqs[0]
        req_id = req_path.name[: -len(".manifest.json")]
        processing = pending_dir / f"{req_id}.processing"
        try:
            os.replace(req_path, processing)
        except OSError:
            continue
        try:
            manifest = json.loads(processing.read_text(encoding="utf-8"))
            rcpt = session.run_manifest(manifest, include_load_secs=False)
            _atomic_write_json(done_dir / f"{req_id}.receipt.json", rcpt)
            processing.unlink(missing_ok=True)
            print(f"[routed_skill_trainer] daemon completed {req_id} in {rcpt['total_elapsed_secs']}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            _atomic_write_json(
                failed_dir / f"{req_id}.error.json",
                {"request_id": req_id, "error_type": type(exc).__name__, "error": str(exc)},
            )
            processing.unlink(missing_ok=True)
            print(f"[routed_skill_trainer] daemon FAILED {req_id}: {exc}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Nemotron-RoutedSkill-RSI Single-Load / Resident Multi-Cluster PEFT Trainer")
    p.add_argument("--manifest", default="", help="One-shot training manifest JSON path")
    p.add_argument("--daemon-dir", default="", help="Run as offline resident daemon watching <dir>/pending/*.manifest.json")
    p.add_argument("--base-model-dir", default="", help="Required with --daemon-dir")
    p.add_argument("--model-arch", default=MODEL_ARCH_NEMOTRON)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--shared-experts-only", action="store_true")
    p.add_argument("--shard-index", type=int, default=0, help="0-based job shard index for parallel multi-Spark training")
    p.add_argument("--shard-count", type=int, default=1, help="Total job shard count (default: 1 = all jobs)")
    p.add_argument("--merge-shard-receipts", default="", help="Merge all shard receipts into this target out_receipt path")
    args = p.parse_args(argv)
    if args.merge_shard_receipts:
        out_p = Path(args.merge_shard_receipts)
        sc = int(args.shard_count)
        paths = [shard_receipt_path(out_p, k, sc) for k in range(sc)]
        missing = [str(sp) for sp in paths if not sp.is_file()]
        if missing:
            raise RoutedSkillTrainError("E_MERGE_INCOMPLETE_SHARDS", f"Missing shard receipts: {missing}")
        merge_sharded_receipts([json.loads(sp.read_text(encoding="utf-8")) for sp in paths], out_receipt=out_p)
        return 0
    if args.daemon_dir:
        if not args.base_model_dir:
            raise RoutedSkillTrainError("E_DAEMON_ARGS", "--daemon-dir requires --base-model-dir")
        serve_trainer_daemon(
            Path(args.daemon_dir),
            base_model_dir=Path(args.base_model_dir),
            model_arch=str(args.model_arch),
            rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            shared_only=bool(args.shared_experts_only),
        )
        return 0
    if not args.manifest:
        raise RoutedSkillTrainError("E_MISSING_MANIFEST", "Provide either --manifest or --daemon-dir")
    run_multi_cluster_manifest(Path(args.manifest), shard_index=int(args.shard_index), shard_count=int(args.shard_count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
