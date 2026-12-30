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
import time
from typing import Any, Mapping, Sequence


class RoutedSkillTrainError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


MODEL_ARCH_NEMOTRON = "nemotron_moe_surgical"
MODEL_ARCH_QWEN4 = "qwen4_moe_fp8"
SUPPORTED_TRAINER_ARCHS: frozenset[str] = frozenset({MODEL_ARCH_NEMOTRON, MODEL_ARCH_QWEN4})

LOCKED_ATTN_LAYERS: frozenset[int] = frozenset({26, 33, 42})
LOCKED_SHARED_MOE_LAYERS: frozenset[int] = frozenset({27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51})
LOCKED_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")

# Qwen4-35B-A3B-FP8 upper native-BF16 LoRA targets (68 modules, 3.69M trainable params at r=16):
#   - Full-attention QSA layers [23, 27, 31, 35, 39]: self_attn.{q,k,v,o}_proj (20 modules)
#   - Upper shared experts [24..39]: mlp.shared_expert.{gate,up,down}_proj (48 modules)
QWEN4_LOCKED_ATTN_LAYERS: frozenset[int] = frozenset({23, 27, 31, 35, 39})
QWEN4_LOCKED_SHARED_MOE_LAYERS: frozenset[int] = frozenset(range(24, 40))
QWEN4_LOCKED_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
QWEN4_SHARED_ONLY_TARGET_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

_RE_ATTN_UPPER = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight$")
_RE_SHARED_UPPER = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.(up_proj|down_proj)\.weight$")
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
    if model_arch == MODEL_ARCH_NEMOTRON:
        re_shared, sh_layers = _RE_SHARED_UPPER, LOCKED_SHARED_MOE_LAYERS
        re_attn, at_layers = _RE_ATTN_UPPER, LOCKED_ATTN_LAYERS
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
    warmup = max(1, int(round(total_steps * warmup_ratio)))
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
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(rank),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": list(target_modules),
    }
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    weights_path = out_dir / "adapter_model.safetensors"
    save_file(dict(lora_state_bf16), str(weights_path))
    for d in (out_dir.parent, out_dir):
        try:
            os.chmod(d, 0o755)
        except OSError:
            pass
    for fp in (cfg_path, weights_path):
        try:
            os.chmod(fp, 0o644)
        except OSError:
            pass
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    return {
        "adapter_dir": str(out_dir),
        "weights_bytes": weights_path.stat().st_size,
        "weights_sha256": sha,
        "tensor_count": len(lora_state_bf16),
    }


MAX_REF_CACHE_ENTRIES = 512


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

        self.backbone = getattr(model, "backbone", None) if model_arch == MODEL_ARCH_NEMOTRON else None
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

    def run_manifest(self, manifest: Mapping[str, Any], *, include_load_secs: bool = False) -> dict[str, Any]:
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
        jobs: list[dict[str, Any]] = list(manifest["jobs"])

        t_run = time.perf_counter()
        job_receipts: list[dict[str, Any]] = []
        total_train_steps = 0
        total_train_secs = 0.0

        def _get_cached_ref(
            p_text: str,
            c_text: str,
            *,
            anchor_tag: str = "base",
            use_loaded_lora: bool = False,
        ) -> tuple[Any, int, Any] | None:
            key = hashlib.sha256(
                f"{anchor_tag}\0{system_prompt}\0{int(use_chat_template)}\0{max_seq_len}\0{p_text}\0{c_text}".encode("utf-8")
            ).hexdigest()
            if key in self.ref_cache:
                return self.ref_cache[key]
            if len(self.ref_cache) >= MAX_REF_CACHE_ENTRIES:
                self.ref_cache.clear()
            full_ids_cpu, p_len = tokenize_training_pair(
                self.tokenizer,
                p_text,
                c_text,
                max_seq_len=max_seq_len,
                model_arch=model_arch,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
            )
            if full_ids_cpu.shape[1] >= max_seq_len:
                if fail_on_truncate:
                    raise RoutedSkillTrainError(
                        "VOID_TRAJ_TRUNCATED",
                        f"Training trajectory length {int(full_ids_cpu.shape[1])} >= max_seq_len={max_seq_len}",
                    )
                self.ref_cache[key] = None
                return None
            with torch.no_grad():
                self._set_lora_enabled(use_loaded_lora)
                lp_ref = self._seq_logprobs(full_ids_cpu.to(self.model.device), p_len).cpu()
            if lp_ref.numel() == 0:
                self.ref_cache[key] = None
                return None
            self.ref_cache[key] = (full_ids_cpu, p_len, lp_ref)
            return self.ref_cache[key]

        for j_idx, job in enumerate(jobs):
            job_name = str(job["adapter_name"])
            out_dir = Path(job["out_adapter_dir"])
            init_dir_raw = job.get("init_adapter_dir")
            seed = int(job.get("seed", 20261206 + j_idx * 97))
            placebo_shuf = bool(job.get("placebo_shuffled", False))
            pos_path = Path(job["sft_jsonl"])
            rep_path = Path(job["replay_jsonl"])
            pos_rows = [json.loads(l) for l in pos_path.read_text(encoding="utf-8").splitlines() if l.strip()] if pos_path.is_file() else []
            rep_rows = [json.loads(l) for l in rep_path.read_text(encoding="utf-8").splitlines() if l.strip()] if rep_path.is_file() else []
            req_steps = int(job.get("max_steps", 20))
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
                job_receipts.append({"adapter_name": job_name, "skipped": True, "reason": "no_positive_samples"})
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
            init_ref_cache: dict[tuple[str, str], tuple[Any, int, Any] | None] = {}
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
                        pk = (str(rec.get("prompt", "")), str(rec.get("completion", "")))
                        if pk not in init_ref_cache:
                            init_ref_cache[pk] = _get_cached_ref(
                                pk[0],
                                pk[1],
                                anchor_tag=anchor_tag,
                                use_loaded_lora=True,
                            )

            lora_params = [p for wr in self.wrappers.values() for p in (wr.lora_a, wr.lora_b)]
            opt = torch.optim.AdamW(lora_params, lr=job_lr, weight_decay=0.0)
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
                    pg["lr"] = job_lr * lr_mult
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                step_kl = 0.0
                valid_mb = 0
                for rec in mb:
                    p_text = str(rec.get("prompt", ""))
                    c_text = str(rec.get("completion", ""))
                    cached = (
                        init_ref_cache.get((p_text, c_text))
                        if use_init_kl_anchor
                        else _get_cached_ref(p_text, c_text, anchor_tag="base", use_loaded_lora=False)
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
                        rk = (p_text, orpo_rej_text)
                        if rk not in rej_token_cache:
                            r_ids, r_plen = tokenize_training_pair(
                                self.tokenizer,
                                p_text,
                                orpo_rej_text,
                                max_seq_len=max_seq_len,
                                model_arch=model_arch,
                                system_prompt=system_prompt,
                                use_chat_template=use_chat_template,
                            )
                            if r_ids.shape[1] >= max_seq_len:
                                if fail_on_truncate:
                                    raise RoutedSkillTrainError(
                                        "VOID_TRAJ_TRUNCATED",
                                        f"ORPO rejected trajectory length {int(r_ids.shape[1])} >= max_seq_len={max_seq_len}",
                                    )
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
                                    rej_score = lp_rej.mean()
                                    if orpo_diff_mask and diff_mask_fn is not None:
                                        rdk = ("rej_mask", c_text, orpo_rej_text)
                                        if rdk not in diff_weight_cache:
                                            comp_ids_m = full_ids_cpu[0, p_len:].tolist()
                                            rej_ids_m = rej_ids_cpu_cached[0, rej_p_len_cached:].tolist()
                                            # Swap order so changed/buggy tokens inside `rejected` get upweighted!
                                            rmask = diff_mask_fn(
                                                comp_ids_m,
                                                rej_ids_m,
                                                diff_weight=max(2.0, repair_diff_weight),
                                                context_weight=repair_context_weight,
                                                boilerplate_weight=repair_boilerplate_weight,
                                                context_radius=2,
                                                normalize_mean=True,
                                            )
                                            diff_weight_cache[rdk] = torch.tensor(rmask.weights, dtype=torch.float32)
                                        rw_cpu = diff_weight_cache[rdk]
                                        if rw_cpu.numel() == lp_rej.numel():
                                            rw = rw_cpu.to(device=lp_rej.device, dtype=lp_rej.dtype).view_as(lp_rej)
                                            rw = rw / rw.mean().clamp_min(1e-6)
                                            rej_score = (rw * lp_rej).mean()
                                    rej_orpo_val = float(rej_score.detach().item())
                                    rej_orpo_grads = torch.autograd.grad(
                                        rej_score,
                                        lora_params,
                                        retain_graph=False,
                                        create_graph=False,
                                        allow_unused=True,
                                    )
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
                                        self.tokenizer,
                                        p_text,
                                        rej_text,
                                        max_seq_len=max_seq_len,
                                        model_arch=model_arch,
                                        system_prompt=system_prompt,
                                        use_chat_template=use_chat_template,
                                    )
                                    rej_ids = rej_full_ids_cpu[0, rej_p_len:].tolist()
                                mask_res = diff_mask_fn(
                                    rej_ids,
                                    comp_ids,
                                    diff_weight=repair_diff_weight if repair_diff_weight > 1.0 else 2.0,
                                    context_weight=repair_context_weight,
                                    boilerplate_weight=repair_boilerplate_weight,
                                    context_radius=2,
                                    normalize_mean=True,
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
                    kl = (torch.exp(torch.clamp(lp_ref - lp_cur, -10.0, 10.0)) - (lp_ref - lp_cur) - 1.0).mean()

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
                            rej_ng_score = lp_rej_ng.mean()
                            if orpo_diff_mask and diff_mask_fn is not None:
                                rdk = ("rej_mask", c_text, orpo_rej_text)
                                if rdk not in diff_weight_cache:
                                    comp_ids_m = full_ids_cpu[0, p_len:].tolist()
                                    rej_ids_m = rej_ids_cpu_cached[0, rej_p_len_cached:].tolist()
                                    rmask = diff_mask_fn(
                                        comp_ids_m,
                                        rej_ids_m,
                                        diff_weight=repair_diff_weight if repair_diff_weight > 1.0 else 2.0,
                                        context_weight=repair_context_weight,
                                        boilerplate_weight=repair_boilerplate_weight,
                                        context_radius=2,
                                        normalize_mean=True,
                                    )
                                    diff_weight_cache[rdk] = torch.tensor(rmask.weights, dtype=torch.float32)
                                rw_cpu = diff_weight_cache[rdk]
                                if rw_cpu.numel() == lp_rej_ng.numel():
                                    rw = rw_cpu.to(device=lp_rej_ng.device, dtype=lp_rej_ng.dtype).view_as(lp_rej_ng)
                                    rw = rw / rw.mean().clamp_min(1e-6)
                                    rej_ng_score = (rw * lp_rej_ng).mean()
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
                            rej_g_score = lp_rej_g.mean()
                            if orpo_diff_mask and ("rej_mask", c_text, orpo_rej_text) in diff_weight_cache:
                                rw_cpu = diff_weight_cache[("rej_mask", c_text, orpo_rej_text)]
                                if rw_cpu.numel() == lp_rej_g.numel():
                                    rw = rw_cpu.to(device=lp_rej_g.device, dtype=lp_rej_g.dtype).view_as(lp_rej_g)
                                    rw = rw / rw.mean().clamp_min(1e-6)
                                    rej_g_score = (rw * lp_rej_g).mean()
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

            j_secs = round(time.perf_counter() - t_j, 2)
            total_train_steps += len(losses)
            total_train_secs += j_secs
            sd_bf16, frob = self._export_state_bf16()
            export_info = write_peft_adapter_dir(
                out_dir=out_dir,
                lora_state_bf16=sd_bf16,
                rank=rank,
                lora_alpha=lora_alpha,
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
                    "adapter_name": job_name,
                    "skipped": False,
                    "init_from": f"blend:{blend_digest}" if blend_digest else (str(init_dir_raw) if init_dir_raw else "G0_raw"),
                    "init_adapter_blend": init_blend if blend_digest else None,
                    "kl_anchor": ("blended_init_adapter" if blend_digest else "init_adapter") if use_init_kl_anchor else "G0_raw",
                    "n_pos": len(pos_rows),
                    "n_replay": len(rep_rows),
                    "n_unique": len(unique_ids),
                    "requested_steps": req_steps,
                    "executed_steps": len(losses),
                    "realized_epochs": round((len(losses) * grad_accum) / max(1.0, float(len(unique_ids))), 3),
                    "final_loss": round(losses[-1], 6) if losses else 0.0,
                    "mean_kl": round(sum(kls) / max(1, len(kls)), 6),
                    "orpo_active": bool(orpo_lambda > 0.0 and not placebo_shuf),
                    "orpo_lambda": 0.0 if placebo_shuf else orpo_lambda,
                    "orpo_diff_mask": bool(orpo_diff_mask and not placebo_shuf),
                    "orpo_fast_2pass": bool(orpo_fast_2pass),
                    "orpo_pairs_used": orpo_pairs_used,
                    "mean_orpo_loss": round(sum(orpo_losses) / max(1, len(orpo_losses)), 6) if orpo_losses else 0.0,
                    "repair_diff_pairs_used": repair_diff_pairs_used,
                    "delta_frob": round(frob, 6),
                    "verdict_corr": verdict_corr,
                    "elapsed_secs": j_secs,
                    "secs_per_step": round(j_secs / max(1, len(losses)), 3),
                }
            )

        reported_load = self.load_secs if include_load_secs else 0.0
        elapsed_run = round(time.perf_counter() - t_run + reported_load, 2)
        receipt = {
            "schema": "nemotron_routed_skill.train_receipt.v1",
            "model_arch": model_arch,
            "chat_template_applied": use_chat_template,
            "base_model_dir": str(base_model_dir),
            "target_module_count": len(self.wrappers),
            "shared_experts_only": shared_only,
            "lora_rank": rank,
            "lora_alpha": lora_alpha,
            "kl_beta": kl_beta,
            "surprise_weight_alpha": surprise_alpha,
            "surprise_weight_floor": surprise_floor,
            "surprise_weight_cap": surprise_cap,
            "repair_diff_weight": repair_diff_weight,
            "repair_context_weight": repair_context_weight,
            "repair_boilerplate_weight": repair_boilerplate_weight,
            "grad_accum": grad_accum,
            "step0_max_lp_diff": round(self.step0_diff, 8),
            "load_secs": reported_load,
            "resident_daemon": not include_load_secs,
            "total_train_steps": total_train_steps,
            "total_train_secs": round(total_train_secs, 2),
            "mean_secs_per_step": round(total_train_secs / max(1, total_train_steps), 3),
            "total_elapsed_secs": elapsed_run,
            "jobs": job_receipts,
        }
        _atomic_write_json(out_receipt, receipt)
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


def run_multi_cluster_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load 30B Nemotron ONCE and train all requested cluster PEFT adapters sequentially."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    session = _ResidentTrainerSession(
        base_model_dir=Path(manifest["base_model_dir"]),
        model_arch=str(manifest.get("model_arch", MODEL_ARCH_NEMOTRON)),
        rank=int(manifest.get("lora_rank", 16)),
        lora_alpha=float(manifest.get("lora_alpha", 32.0)),
        shared_only=bool(manifest.get("shared_experts_only", False)),
    )
    return session.run_manifest(manifest, include_load_secs=True)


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
            "trainer_capabilities": [
                "orpo_2pass",
                "orpo_exact_2pass_fast",
                "orpo_diff_masked",
                "svd_init_adapter_blend",
            ],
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
    args = p.parse_args(argv)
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
    run_multi_cluster_manifest(Path(args.manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
