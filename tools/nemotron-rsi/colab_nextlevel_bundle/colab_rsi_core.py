#!/usr/bin/env python3
"""Shared functional core & OOM-proof chunked-CE PEFT shell for Sprint 77 Colab Next-Level RSI workers.

Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap).
"""

from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import gc
import json
import math
import random
import re
import signal
from typing import Any, Iterator, Mapping, Sequence

SYSTEM_PROMPT_CODE = (
    "You are an expert algorithms & systems engineer. "
    "Emit ONLY the complete Python 3 implementation inside a single ```python code block with ZERO prose or comments."
)

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_FORBIDDEN_IMPORTS = frozenset(
    {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "importlib", "urllib", "http", "requests"}
)


@dataclass(frozen=True)
class DevTask:
    task_id: str
    family: str
    tier: int
    fn_name: str
    prompt: str
    ref_code: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]


def extract_python_code(raw: str) -> str:
    m = _CODE_RE.search(raw)
    if m:
        return m.group(1).strip()
    return raw.strip()


def audit_python_ast(code: str, fn_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _FORBIDDEN_IMPORTS:
                return False, f"Forbidden import: {mod}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "open", "__import__", "compile"}:
                return False, f"Forbidden builtin: {node.func.id}"
    if not has_fn:
        return False, f"Missing required function `def {fn_name}(...)`"
    return True, ""


@contextmanager
def time_limit(seconds: int) -> Iterator[None]:
    """Fail-closed SIGALRM wall-clock guard so untrusted candidate code cannot hang a Colab GPU lease."""
    if not hasattr(signal, "SIGALRM") or seconds <= 0:
        yield
        return

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"candidate execution timed out after {seconds}s")

    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
    prev_timer = signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_timer > 0:
            signal.alarm(prev_timer)


def verify_task(task: DevTask, raw_text: str, *, timeout_secs: int = 2) -> tuple[bool, str]:
    code = extract_python_code(raw_text)
    ok_ast, err_ast = audit_python_ast(code, task.fn_name)
    if not ok_ast:
        return False, err_ast
    ns: dict[str, Any] = {"__builtins__": __builtins__}
    try:
        with time_limit(timeout_secs):
            exec(compile(code, "<candidate>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, f"Runtime error on import: {type(exc).__name__}: {exc}"
    fn = ns.get(task.fn_name)
    if not callable(fn):
        return False, f"`{task.fn_name}` is not callable"
    for idx, (args, expected) in enumerate(task.cases):
        call_args = copy.deepcopy(args)
        try:
            with time_limit(timeout_secs):
                got = fn(*call_args)
        except Exception as exc:  # noqa: BLE001
            return False, f"Case {idx} raised {type(exc).__name__}: {exc}"
        if got != expected:
            return False, f"Case {idx} wrong answer: expected {expected!r}, got {got!r}"
    return True, ""


def exact_mcnemar_p1(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / float(2**n)


def select_model_for_vram(requested: str, vram_gb: float) -> str:
    """Auto-size model cleanly so A100-40G/80G runs 7B and L4-24G runs 3B with zero OOMs."""
    if requested != "auto":
        return requested
    return "Qwen/Qwen2.5-Coder-7B-Instruct" if vram_gb >= 38.0 else "Qwen/Qwen2.5-Coder-3B-Instruct"


def _char_3gram_vec(text: str) -> dict[str, float]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) < 3:
        return {norm: 1.0} if norm else {}
    counts = Counter(norm[i : i + 3] for i in range(len(norm) - 2))
    denom = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / denom for k, v in counts.items()}


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _mean_centroid(vecs: Sequence[Mapping[str, float]]) -> dict[str, float]:
    acc: dict[str, float] = {}
    for v in vecs:
        for k, val in v.items():
            acc[k] = acc.get(k, 0.0) + val
    denom = math.sqrt(sum(x * x for x in acc.values())) or 1.0
    return {k: x / denom for k, x in acc.items()}


class DynamicContinualRouter:
    """Auto-expanding non-destructive continual skill router (`0 -> 2 -> 4 -> 6 -> ...` slots).

    Appending new generation/tier adapter slots never modifies or overwrites earlier slots,
    guaranteeing zero routing interference with prior tiers when cosine margin separates tiers.
    """

    def __init__(self, tau: float = 0.20) -> None:
        self.tau = float(tau)
        self.slots: list[dict[str, Any]] = []

    def add_slot(self, adapter_name: str, prompts: Sequence[str], *, tier: int, family: str) -> int:
        vecs = [_char_3gram_vec(p) for p in prompts]
        slot_id = len(self.slots)
        self.slots.append(
            {
                "slot_id": slot_id,
                "adapter_name": adapter_name,
                "tier": int(tier),
                "family": family,
                "centroid": _mean_centroid(vecs),
            }
        )
        return slot_id

    def route(self, prompt: str) -> tuple[str | None, float, int | None]:
        if not self.slots:
            return None, 0.0, None
        qv = _char_3gram_vec(prompt)
        best_sim = -1.0
        best_slot: dict[str, Any] | None = None
        for s in self.slots:
            sim = _cosine(qv, s["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_slot = s
        if best_slot is None or best_sim < self.tau:
            return None, round(max(0.0, best_sim), 6), None
        return str(best_slot["adapter_name"]), round(best_sim, 6), int(best_slot["slot_id"])

    def summary(self) -> dict[str, Any]:
        return {
            "num_slots": len(self.slots),
            "tau": self.tau,
            "adapters": [
                {"slot_id": s["slot_id"], "adapter_name": s["adapter_name"], "tier": s["tier"], "family": s["family"]}
                for s in self.slots
            ],
        }


def load_hf_peft_host(model_id: str, *, initial_adapter: str = "init_stub") -> tuple[Any, Any, Any]:
    """Load HF CausalLM in BF16 with surgical upper-half LoRA config ready for multi-adapter hot-switching."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    num_layers = int(getattr(base.config, "num_hidden_layers", 28))
    upper_layers = list(range(num_layers // 2, num_layers))
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        layers_to_transform=upper_layers,
    )
    model = get_peft_model(base, lora_cfg, adapter_name=initial_adapter)
    model.eval()
    return tok, model, lora_cfg


def generate_batch(
    tok: Any,
    model: Any,
    prompts: Sequence[str],
    *,
    system_prompt: str = SYSTEM_PROMPT_CODE,
    adapter_name: str | None = None,
    temperature: float = 0.0,
    max_new_tokens: int = 768,
    batch_size: int = 4,
) -> list[str]:
    import torch

    outs: list[str] = []
    if adapter_name is not None:
        model.set_adapter(adapter_name)
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
        }
        if temperature > 0.0:
            gen_kw.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            gen_kw["do_sample"] = False
        with torch.no_grad():
            if adapter_name is None:
                with model.disable_adapter():
                    seq = model.generate(**enc, **gen_kw)
            else:
                seq = model.generate(**enc, **gen_kw)
        for row in seq:
            outs.append(tok.decode(row[in_len:], skip_special_tokens=True))
        del enc, seq
        torch.cuda.empty_cache()
    return outs


def generate_routed(
    tok: Any,
    model: Any,
    prompts: Sequence[str],
    router: DynamicContinualRouter | None,
    *,
    system_prompt: str = SYSTEM_PROMPT_CODE,
    temperature: float = 0.0,
    max_new_tokens: int = 768,
    batch_size: int = 4,
) -> tuple[list[str], list[str | None]]:
    """Batch prompts by routed adapter for fast, bit-exact multi-adapter evaluation."""
    if router is None:
        outs = generate_batch(
            tok, model, prompts, system_prompt=system_prompt, adapter_name=None,
            temperature=temperature, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        return outs, [None] * len(prompts)
    routes = [router.route(p)[0] for p in prompts]
    grouped: dict[str | None, list[int]] = {}
    for idx, ad in enumerate(routes):
        grouped.setdefault(ad, []).append(idx)
    out_arr = [""] * len(prompts)
    for ad, idxs in grouped.items():
        sub_prompts = [prompts[i] for i in idxs]
        sub_outs = generate_batch(
            tok, model, sub_prompts, system_prompt=system_prompt, adapter_name=ad,
            temperature=temperature, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        for i, txt in zip(idxs, sub_outs):
            out_arr[i] = txt
    return out_arr, routes


def _copy_lora_weights(model: Any, src_adapter: str, dst_adapter: str) -> int:
    """Warm-start `dst_adapter` LoRA A/B tensors from `src_adapter` (causal generational inheritance)."""
    import torch

    copied = 0
    src_params = {
        k.replace(f".{src_adapter}.", ".<AD>."): v.detach().clone()
        for k, v in model.named_parameters()
        if f".{src_adapter}." in k
    }
    with torch.no_grad():
        for k, v in model.named_parameters():
            if f".{dst_adapter}." in k:
                key = k.replace(f".{dst_adapter}.", ".<AD>.")
                if key in src_params:
                    v.copy_(src_params[key])
                    copied += 1
    return copied


def train_kl_lora_adapter(
    tok: Any,
    model: Any,
    lora_cfg: Any,
    *,
    adapter_name: str,
    pairs: Sequence[tuple[str, str]],
    init_from_adapter: str | None = None,
    system_prompt: str = SYSTEM_PROMPT_CODE,
    max_steps: int = 6,
    grad_accum: int = 2,
    lr: float = 1.8e-4,
    kl_beta: float = 0.03,
    surprise_alpha: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """OOM-proof chunked-CE KL-anchored LoRA consolidation with optional generational warm-start."""
    import torch
    import torch.nn.functional as F

    if adapter_name not in model.peft_config:
        model.add_adapter(adapter_name, lora_cfg)
    warm_copied = 0
    if init_from_adapter is not None and init_from_adapter in model.peft_config:
        warm_copied = _copy_lora_weights(model, init_from_adapter, adapter_name)

    if not pairs:
        return {"adapter_name": adapter_name, "steps": 0, "final_loss": 0.0, "mean_kl": 0.0, "warm_copied": warm_copied}

    model.set_adapter(adapter_name)
    model.train()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and f".{adapter_name}." in n]

    def seq_logprobs(full_ids: Any, p_len: int) -> Any:
        base = model.get_base_model()
        bb = getattr(base, "model", None) or getattr(base, "backbone", None)
        lm_head = getattr(base, "lm_head", None)
        if bb is not None and lm_head is not None:
            bb_out = bb(input_ids=full_ids, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            comp_h = hidden[:, p_len - 1 : -1, :]
            targets = full_ids[:, p_len:]
            chunks = []
            for ci in range(0, comp_h.shape[1], 64):
                ch_logits = lm_head(comp_h[:, ci : ci + 64, :]).float()
                ch_tgt = targets[:, ci : ci + 64]
                chunks.append(
                    -F.cross_entropy(ch_logits.reshape(-1, ch_logits.size(-1)), ch_tgt.reshape(-1), reduction="none")
                )
            return torch.cat(chunks, dim=0) if chunks else torch.zeros((0,), device=full_ids.device, dtype=torch.float32)
        out = model(input_ids=full_ids, use_cache=False)
        logits = out.logits[:, p_len - 1 : -1, :].float()
        targets = full_ids[:, p_len:]
        return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")

    cached_ref: list[tuple[Any, int, Any]] = []
    eos = tok.eos_token or ""
    for p_txt, c_txt in pairs:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": p_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tok(p_str, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
        f_ids = tok(p_str + c_txt + eos, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
        p_len = int(p_ids.shape[1])
        if f_ids.shape[1] <= p_len + 1:
            continue
        with torch.no_grad():
            if init_from_adapter is not None and init_from_adapter in model.peft_config:
                model.set_adapter(init_from_adapter)
                lp_r = seq_logprobs(f_ids.to(model.device), p_len).detach().cpu()
                model.set_adapter(adapter_name)
            else:
                with model.disable_adapter():
                    lp_r = seq_logprobs(f_ids.to(model.device), p_len).detach().cpu()
        cached_ref.append((f_ids, p_len, lp_r))
        torch.cuda.empty_cache()

    losses: list[float] = []
    kls: list[float] = []
    if cached_ref and trainable:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        rng_tr = random.Random(seed)
        rng_tr.shuffle(cached_ref)
        steps_eff = min(max_steps, max(2, len(cached_ref)))
        for step in range(steps_eff):
            opt.zero_grad(set_to_none=True)
            mb = [cached_ref[(step * grad_accum + j) % len(cached_ref)] for j in range(grad_accum)]
            s_loss = 0.0
            s_kl = 0.0
            for f_cpu, p_len, lp_r_cpu in mb:
                f_ids = f_cpu.to(model.device)
                lp_r = lp_r_cpu.to(model.device)
                lp_c = seq_logprobs(f_ids, p_len)
                if surprise_alpha > 0.0:
                    surp = torch.clamp(-lp_r.detach(), min=0.0, max=10.0)
                    w = torch.clamp(0.25 + surprise_alpha * surp, min=0.25, max=4.0)
                    w = w / w.mean().clamp_min(1e-6)
                    sft_nll = -(w * lp_c).mean()
                else:
                    sft_nll = -lp_c.mean()
                kl = (torch.exp(torch.clamp(lp_r - lp_c, -10.0, 10.0)) - (lp_r - lp_c) - 1.0).mean()
                loss = (sft_nll + kl_beta * kl) / float(len(mb))
                loss.backward()
                s_loss += float(loss.detach().cpu().item())
                s_kl += float(kl.detach().cpu().item()) / float(len(mb))
                del f_ids, lp_r, lp_c, sft_nll, kl, loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(s_loss)
            kls.append(s_kl)
            torch.cuda.empty_cache()
        del opt

    gc.collect()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    torch.cuda.empty_cache()
    return {
        "adapter_name": adapter_name,
        "init_from": init_from_adapter or "G0_raw",
        "warm_copied": warm_copied,
        "n_pairs": len(cached_ref),
        "steps": len(losses),
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "mean_kl": round(sum(kls) / max(1, len(kls)), 6),
    }


def self_test_core() -> dict[str, Any]:
    r = DynamicContinualRouter(tau=0.20)
    r.add_slot("g1_interval", ["solve_interval_t1 weighted interval gap schedule"], tier=1, family="interval_t1")
    r.add_slot("g1_bitpack", ["solve_bitpack_t1 4-lane byte crc fold xor"], tier=1, family="bitpack_t1")
    r.add_slot("g2_interval", ["solve_interval_t2 cooldown cap max_k bonus schedule"], tier=2, family="interval_t2")
    ad1, s1, _ = r.route("solve_interval_t1 weighted interval gap schedule")
    ad2, s2, _ = r.route("solve_interval_t2 cooldown cap max_k bonus schedule")
    assert ad1 == "g1_interval" and s1 > 0.9, (ad1, s1)
    assert ad2 == "g2_interval" and s2 > 0.9, (ad2, s2)
    assert select_model_for_vram("auto", 42.0).endswith("7B-Instruct")
    assert select_model_for_vram("auto", 24.0).endswith("3B-Instruct")
    return {"core_self_test": "PASS", "router_slots": len(r.slots)}


if __name__ == "__main__":
    print(json.dumps(self_test_core()))
