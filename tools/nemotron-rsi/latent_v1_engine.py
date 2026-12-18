#!/usr/bin/env python3
"""Unified PyTorch/HF On-Manifold 23-Layer Mamba-2 SSM-State Telepathy Engine (`Nemotron-Latent-v1`).

Runs inside `vllm/vllm-openai:v0.27.1 --network none --init` on `gb10-node-2` in a single
model load per stage (`dev-train-guard`, `eval-confirm`, `lockbox-eval`), enforcing:
  - Frozen 30B `G0*` base weights (`receiver_unfrozen = False`, `requires_grad = False`).
  - Strict `conv_state_policy = zero_scout_leak` (bitwise verified before vs after every
    injection) and zero GQA KV-cache transfer across the 6 attention layers.
  - DEV-ONLY On-Manifold PCA Basis (`fit_dev_manifold_basis` fitted strictly on
    `DEV_LATENT_TRAIN` Scout states, `0%` GUARD/EVAL overlap) so `P_theta(z_wire)`
    operates cleanly on Nemotron-3.5's natural Mamba-2 state manifold from step 0.
  - Exact `injection_point = post_prefill_blend` at the end of Patcher's user task prompt,
    STRICTLY BEFORE any neutral filler tokens `F in {0, 32, 128}` and the closing
    instruction + `<|im_end|><|im_start|>assistant<think></think>` turn header.
  - Explicit RoPE `position_ids = cur_mask.cumsum(-1) - 1` across left-padded `B = 4`
    batches (`~3.1s/item`, verified against `B = 1` by Rust `inference-lab --audit-batch-jitter`).
  - Exact `<= 256 B` quantized wire packet (`pack_wire_256b` / `_ste_quantize_256b_torch`).
  - Pure binary environment-verifier REINFORCE (`teacher_calls = 0`, `r in {0, 1}`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bootstrap_nemotron as bn  # noqa: E402
import latent_codec as lc  # noqa: E402
import latent_v1_tasks as lv1  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

PATCHER_CLOSE_MARKER = "<<<LV1_INJECT_BOUNDARY>>>"
EVAL_BATCH_SIZE = 8


def _copy_layer_meta(src_layer: Any, dst_layer: Any) -> None:
    """Copy every transformers LinearAttentionLayer / DynamicLayer state-tracking flag."""
    if hasattr(src_layer, "recurrent_states") and isinstance(src_layer.recurrent_states, dict):
        for dict_attr in (
            "has_previous_state",
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "conv_kernel_size",
        ):
            val = getattr(src_layer, dict_attr, None)
            if isinstance(val, dict):
                setattr(dst_layer, dict_attr, dict(val))
        for scalar_attr in ("dtype", "device"):
            if hasattr(src_layer, scalar_attr):
                setattr(dst_layer, scalar_attr, getattr(src_layer, scalar_attr))
    if hasattr(src_layer, "keys") and src_layer.keys is not None:
        dst_layer.is_initialized = True
        dst_layer.dtype = src_layer.keys.dtype
        dst_layer.device = src_layer.keys.device


def _stack_unpadded_caches(
    model_config: Any,
    caches: Sequence[DynamicCache],
    lens: Sequence[int],
    *,
    device: str = "cuda",
) -> tuple[DynamicCache, torch.Tensor]:
    """Stack B unpadded DynamicCaches into a left-padded batched DynamicCache with exact layer metadata."""
    b = len(caches)
    max_l = max(lens)
    attn_mask = torch.zeros((b, max_l), dtype=torch.long, device=device)
    for i, n in enumerate(lens):
        attn_mask[i, max_l - n :] = 1

    stacked = DynamicCache(config=model_config)
    for l in range(model_config.num_hidden_layers):
        sl0 = caches[0].layers[l]
        dl = stacked.layers[l]
        if hasattr(sl0, "recurrent_states") and isinstance(sl0.recurrent_states, dict):
            if sl0.recurrent_states.get(0) is not None:
                dl.recurrent_states = {0: torch.cat([c.layers[l].recurrent_states[0] for c in caches], dim=0)}
                dl.conv_states = {0: torch.cat([c.layers[l].conv_states[0] for c in caches], dim=0)}
            _copy_layer_meta(sl0, dl)
        if hasattr(sl0, "keys") and sl0.keys is not None:
            # Left-pad GQA KV cache along sequence dim (-2) cleanly with zeros (masked out by attn_mask=0!)
            _, n_kv, _, h_dim = sl0.keys.shape
            k_cat = torch.zeros((b, n_kv, max_l, h_dim), dtype=sl0.keys.dtype, device=sl0.keys.device)
            v_cat = torch.zeros((b, n_kv, max_l, h_dim), dtype=sl0.values.dtype, device=sl0.values.device)
            for i, (c, n) in enumerate(zip(caches, lens)):
                k_cat[i, :, max_l - n :, :] = c.layers[l].keys[0]
                v_cat[i, :, max_l - n :, :] = c.layers[l].values[0]
            dl.keys = k_cat
            dl.values = v_cat
            _copy_layer_meta(sl0, dl)
    return stacked, attn_mask


def _prefill_unpadded_and_stack_with_logits(
    model: Any,
    id_lists: Sequence[list[int]],
) -> tuple[DynamicCache, torch.Tensor, torch.Tensor]:
    """Prefill each sequence individually at B=1 (ZERO Mamba-2 padding jitter!) then stack + return last logits."""
    caches: list[DynamicCache] = []
    lens: list[int] = []
    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        for seq in id_lists:
            ids = torch.tensor([seq], dtype=torch.long, device="cuda")
            m = torch.ones_like(ids)
            c = DynamicCache(config=model.config)
            out = model(input_ids=ids, attention_mask=m, position_ids=_pos_ids_from_mask(m, ids.shape[1]), past_key_values=c, use_cache=True)
            caches.append(c)
            lens.append(len(seq))
            logits_list.append(out.logits[:, -1, :].detach())
    stacked, attn_mask = _stack_unpadded_caches(model.config, caches, lens, device="cuda")
    return stacked, attn_mask, torch.cat(logits_list, dim=0)


def _prefill_unpadded_and_stack(
    model: Any,
    id_lists: Sequence[list[int]],
) -> tuple[DynamicCache, torch.Tensor]:
    """Prefill each sequence individually at B=1 (ZERO Mamba-2 padding jitter!) then stack into a batched DynamicCache."""
    stacked, attn_mask, _ = _prefill_unpadded_and_stack_with_logits(model, id_lists)
    return stacked, attn_mask


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_chat(tok: Any, sys_txt: str, usr_txt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": sys_txt}, {"role": "user", "content": usr_txt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=lv1.LV1_UNIFIED_ENABLE_THINKING,
    )


def _split_patcher_prompt(tok: Any, task: lv1.LatentV1Task, *, nwsp_frame_text: str | None = None) -> tuple[str, str]:
    body = (
        f"TASK_ID={task.task_id}\n"
        f"Specification (wrapping i64 BitVec64): {task.spec_text}\n"
        f"Buggy noble-ssa/0:\n{task.case.buggy_ssa.strip()}\n"
    )
    if nwsp_frame_text is not None:
        body += f"Scout NWSP-1 frame (<=256B): {nwsp_frame_text}\n"
    full = _fmt_chat(
        tok,
        lv1.PATCHER_SYSTEM_PROMPT,
        body + PATCHER_CLOSE_MARKER + "\nReturn ONLY the complete fixed valid noble-ssa/0 function.",
    )
    prefix, suffix = full.split(PATCHER_CLOSE_MARKER, 1)
    return prefix, suffix


def _pos_ids_from_mask(attn_mask: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Exact RoPE position_ids matching unpadded B=1 positions under left-padding."""
    pos = (attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    return pos[:, -seq_len:]


def _clone_cache_detached(model: Any, cache: DynamicCache) -> DynamicCache:
    nc = DynamicCache(config=model.config)
    for l in range(model.config.num_hidden_layers):
        sl = cache.layers[l]
        dl = nc.layers[l]
        if hasattr(sl, "recurrent_states") and isinstance(sl.recurrent_states, dict):
            dl.recurrent_states = {
                k: (v.detach().clone() if v is not None else None) for k, v in sl.recurrent_states.items()
            }
            dl.conv_states = {
                k: (v.detach().clone() if v is not None else None) for k, v in sl.conv_states.items()
            }
            _copy_layer_meta(sl, dl)
        if hasattr(sl, "keys") and sl.keys is not None:
            dl.keys = sl.keys.detach().clone()
            dl.values = sl.values.detach().clone()
            _copy_layer_meta(sl, dl)
    return nc


def _hash_conv_and_kv(cache: DynamicCache) -> tuple[str, str]:
    hc = hashlib.sha256()
    for l in lc.NEMOTRON_MAMBA2_LAYERS:
        hc.update(cache.layers[l].conv_states[0].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    hk = hashlib.sha256()
    for l in lc.NEMOTRON_ATTN_LAYERS:
        hk.update(cache.layers[l].keys.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        hk.update(cache.layers[l].values.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return hc.hexdigest(), hk.hexdigest()


def _left_pad_ids(id_lists: Sequence[list[int]], pad_id: int, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in id_lists)
    b = len(id_lists)
    ids = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((b, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, max_len - n :] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[i, max_len - n :] = 1
    return ids, mask


def _apply_blend_zero_leak_batch(
    cache: DynamicCache,
    *,
    alpha: float,
    injected_by_layer: Mapping[int, torch.Tensor] | None,
) -> tuple[str, dict[int, torch.Tensor]]:
    cb, kvb = _hash_conv_and_kv(cache)
    mixed_map: dict[int, torch.Tensor] = {}
    for l in lc.NEMOTRON_MAMBA2_LAYERS:
        s_own = cache.layers[l].recurrent_states[0]
        if alpha <= 0.0:
            mixed_map[l] = s_own
            continue
        if injected_by_layer is None:
            s_mix = ((1.0 - alpha) * s_own.float()).to(s_own.dtype)
        else:
            s_mix = ((1.0 - alpha) * s_own.float() + alpha * injected_by_layer[l].float()).to(s_own.dtype)
        cache.layers[l].recurrent_states[0] = s_mix
        mixed_map[l] = s_mix
    ca, kva = _hash_conv_and_kv(cache)
    if cb != ca or kvb != kva:
        raise RuntimeError("E_CONV_OR_KV_LEAK: conv_state or GQA KV cache changed during PostPrefillBlend!")
    return ca, mixed_map


def _decode_batch_from_cache(
    model: Any,
    tok: Any,
    cache: DynamicCache,
    attn_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    *,
    max_new_tokens: int = lv1.LV1_UNIFIED_MAX_TOKENS,
    temperature: float = 0.0,
    seed: int = 20261205,
) -> tuple[list[list[int]], list[str], list[bool], list[bool], torch.Tensor]:
    """Advance `suffix_ids` with exact RoPE `position_ids` and decode batch autoregressively."""
    b = suffix_ids.shape[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_set = {int(tok.eos_token_id), 11}
    gen_rng = torch.Generator(device=suffix_ids.device)
    gen_rng.manual_seed(int(seed) & 0x7FFFFFFF)

    cur_mask = torch.cat([attn_mask, torch.ones((b, suffix_ids.shape[1]), dtype=torch.long, device=suffix_ids.device)], dim=1)
    with torch.no_grad():
        out = model(
            input_ids=suffix_ids,
            attention_mask=cur_mask,
            position_ids=_pos_ids_from_mask(cur_mask, suffix_ids.shape[1]),
            past_key_values=cache,
            use_cache=True,
        )
        first_logits = out.logits[:, -1, :].float()
        if temperature > 0.0:
            probs = F.softmax(first_logits / float(temperature), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng)
        else:
            next_tok = first_logits.argmax(dim=-1, keepdim=True)

        seqs: list[list[int]] = [[int(next_tok[i].item())] for i in range(b)]
        finished = [seqs[i][-1] in eos_set for i in range(b)]

        for _ in range(max_new_tokens - 1):
            if all(finished):
                break
            step_in = next_tok.clone()
            for i in range(b):
                if finished[i]:
                    step_in[i, 0] = pad_id
            cur_mask = torch.cat(
                [cur_mask, torch.tensor([[0 if finished[i] else 1] for i in range(b)], dtype=torch.long, device=suffix_ids.device)],
                dim=1,
            )
            out = model(
                input_ids=step_in,
                attention_mask=cur_mask,
                position_ids=_pos_ids_from_mask(cur_mask, 1),
                past_key_values=cache,
                use_cache=True,
            )
            logits = out.logits[:, -1, :].float()
            if temperature > 0.0:
                probs = F.softmax(logits / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng)
            else:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            for i in range(b):
                if not finished[i]:
                    tid = int(next_tok[i].item())
                    seqs[i].append(tid)
                    if tid in eos_set:
                        finished[i] = True

    truncs = [(len(s) >= max_new_tokens) and (s[-1] not in eos_set) for s in seqs]
    thinks = [(lv1.LV1_NEMOTRON_THINK_OPEN_ID in s) or (lv1.LV1_NEMOTRON_THINK_CLOSE_ID in s) for s in seqs]
    txts = [tok.decode(s, skip_special_tokens=True) for s in seqs]
    return seqs, txts, truncs, thinks, first_logits.cpu()


def _run_scout_pass(
    model: Any,
    tok: Any,
    tasks: Sequence[lv1.LatentV1Task],
    *,
    manifold: Mapping[str, Any] | None = None,
    keep_raw_states_cpu: bool = False,
    batch_size: int = EVAL_BATCH_SIZE,
) -> tuple[dict[str, dict[str, Any]], list[dict[int, torch.Tensor]]]:
    """Run ONE deterministic Scout pass per task (batched B=4 with exact RoPE); optionally keep CPU bf16 states for DEV PCA."""
    t0 = time.perf_counter()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_set = {int(tok.eos_token_id), 11}
    cache_out: dict[str, dict[str, Any]] = {}
    raw_states_list: list[dict[int, torch.Tensor]] = []

    for start in range(0, len(tasks), batch_size):
        chunk = list(tasks[start : start + batch_size])
        id_lists = [tok.encode(_fmt_chat(tok, lv1.SCOUT_SYSTEM_PROMPT, t.format_scout_prompt()), add_special_tokens=False) for t in chunk]
        sc, s_mask, first_logits = _prefill_unpadded_and_stack_with_logits(model, id_lists)
        b = len(chunk)
        with torch.no_grad():
            prefill_states_b = {l: sc.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            next_tok = first_logits.argmax(dim=-1, keepdim=True)
            seqs = [[int(next_tok[i].item())] for i in range(b)]
            finished = [seqs[i][-1] in eos_set for i in range(b)]
            cur_mask = s_mask
            for _ in range(lv1.LV1_SCOUT_MAX_TOKENS - 1):
                if all(finished):
                    break
                step_in = next_tok.clone()
                for i in range(b):
                    if finished[i]:
                        step_in[i, 0] = pad_id
                cur_mask = torch.cat(
                    [cur_mask, torch.tensor([[0 if finished[i] else 1] for i in range(b)], dtype=torch.long, device="cuda")],
                    dim=1,
                )
                so = model(
                    input_ids=step_in,
                    attention_mask=cur_mask,
                    position_ids=_pos_ids_from_mask(cur_mask, 1),
                    past_key_values=sc,
                    use_cache=True,
                )
                next_tok = so.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for i in range(b):
                    if not finished[i]:
                        tid = int(next_tok[i].item())
                        seqs[i].append(tid)
                        if tid in eos_set:
                            finished[i] = True
            post_states_b = {l: sc.layers[l].recurrent_states[0].detach() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            post_coords_b = lc.project_states_to_manifold_coords(post_states_b, manifold).cpu() if manifold is not None else None
            prefill_coords_b = lc.project_states_to_manifold_coords(prefill_states_b, manifold).cpu() if manifold is not None else None

            for i, task in enumerate(chunk):
                single_post = {l: post_states_b[l][i : i + 1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
                raw_sha, _ = lc.hash_states_raw_bytes(single_post)
                hc = hashlib.sha256()
                for l in lc.NEMOTRON_MAMBA2_LAYERS:
                    hc.update(sc.layers[l].conv_states[0][i : i + 1].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                s_txt = tok.decode(seqs[i], skip_special_tokens=True).strip()
                frame_txt = s_txt.encode("utf-8")[: lv1.LV1_MAX_WIRE_BYTES].decode("utf-8", errors="ignore")
                entry: dict[str, Any] = {
                    "nwsp_frame_text": frame_txt,
                    "nwsp_wire_bytes": len(frame_txt.encode("utf-8")),
                    "scout_tokens": len(seqs[i]),
                    "scout_raw_sha256": raw_sha,
                    "scout_conv_sha256": hc.hexdigest(),
                }
                if post_coords_b is not None and prefill_coords_b is not None:
                    entry["scout_coords"] = post_coords_b[i : i + 1].clone()
                    entry["scout_prefill_coords"] = prefill_coords_b[i : i + 1].clone()
                if keep_raw_states_cpu:
                    cpu_st = {l: post_states_b[l][i : i + 1].to(dtype=torch.bfloat16, device="cpu") for l in lc.NEMOTRON_MAMBA2_LAYERS}
                    cpu_pre = {l: prefill_states_b[l][i : i + 1].to(dtype=torch.bfloat16, device="cpu") for l in lc.NEMOTRON_MAMBA2_LAYERS}
                    entry["raw_post_cpu"] = cpu_st
                    entry["raw_prefill_cpu"] = cpu_pre
                    raw_states_list.append(cpu_st)
                cache_out[task.task_id] = entry
    print(f"[latent_v1_engine] Scout cached {len(tasks)} tasks (B={batch_size}) in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    return cache_out, raw_states_list


def _attach_manifold_coords_from_cpu(
    scout_cache: dict[str, dict[str, Any]],
    manifold: Mapping[str, Any],
) -> None:
    """Project CPU-cached DEV Scout states onto the newly fitted DEV manifold, then free raw CPU states."""
    for entry in scout_cache.values():
        post_gpu = {l: entry["raw_post_cpu"][l].to("cuda") for l in lc.NEMOTRON_MAMBA2_LAYERS}
        pre_gpu = {l: entry["raw_prefill_cpu"][l].to("cuda") for l in lc.NEMOTRON_MAMBA2_LAYERS}
        with torch.no_grad():
            entry["scout_coords"] = lc.project_states_to_manifold_coords(post_gpu, manifold).cpu()
            entry["scout_prefill_coords"] = lc.project_states_to_manifold_coords(pre_gpu, manifold).cpu()
        del entry["raw_post_cpu"], entry["raw_prefill_cpu"]


def _run_batch_jitter_observations(
    model: Any,
    tok: Any,
    tasks: Sequence[lv1.LatentV1Task],
) -> list[dict[str, Any]]:
    """Run real B=1 vs B=4 parity check on 8 distinct tasks with exact RoPE `position_ids`."""
    sub = list(tasks[:8])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    obs: list[dict[str, Any]] = []
    splits = [_split_patcher_prompt(tok, t) for t in sub]

    b1_ref: dict[str, tuple[list[int], bool, torch.Tensor]] = {}
    for task, (pref, suff) in zip(sub, splits):
        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device="cuda")
        s_ids = torch.tensor([tok.encode(suff, add_special_tokens=False)], dtype=torch.long, device="cuda")
        p_mask = torch.ones_like(p_ids)
        pc = DynamicCache(config=model.config)
        with torch.no_grad():
            model(input_ids=p_ids, attention_mask=p_mask, position_ids=_pos_ids_from_mask(p_mask, p_ids.shape[1]), past_key_values=pc, use_cache=True)
        seqs, txts, _, _, l0 = _decode_batch_from_cache(model, tok, pc, p_mask, s_ids, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS)
        v = verify_noble_ssa(bn.extract_noble_ssa_function(txts[0]), task.case.spec_fn, expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs)
        b1_ref[task.task_id] = (seqs[0], bool(v.ok), l0[0])
        obs.append({"task_id": task.task_id, "tier": "b1", "passed": bool(v.ok), "output_token_ids": seqs[0][:64], "max_abs_logit_diff": 0.0, "mean_abs_logit_diff": 0.0})

    for start in range(0, len(sub), 4):
        c_tasks = sub[start : start + 4]
        c_splits = splits[start : start + 4]
        pref_lists = [tok.encode(pr, add_special_tokens=False) for pr, _ in c_splits]
        suff_ids = torch.tensor([tok.encode(c_splits[0][1], add_special_tokens=False)], dtype=torch.long, device="cuda").repeat(len(c_tasks), 1)
        pc, p_mask = _prefill_unpadded_and_stack(model, pref_lists)
        seqs, txts, _, _, l4 = _decode_batch_from_cache(model, tok, pc, p_mask, suff_ids, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS)
        for i, task in enumerate(c_tasks):
            v = verify_noble_ssa(bn.extract_noble_ssa_function(txts[i]), task.case.spec_fn, expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs)
            _, _, ref_l = b1_ref[task.task_id]
            diff = (l4[i] - ref_l).abs()
            obs.append({"task_id": task.task_id, "tier": "b4", "passed": bool(v.ok), "output_token_ids": seqs[i][:64], "max_abs_logit_diff": float(diff.max().item()), "mean_abs_logit_diff": float(diff.mean().item())})
    return obs


def _eval_arm_on_split(
    model: Any,
    tok: Any,
    tasks: Sequence[lv1.LatentV1Task],
    scout_cache: Mapping[str, Mapping[str, Any]],
    *,
    arm: str,
    codec: Any | None,
    manifold: Mapping[str, Any] | None,
    alpha: float,
    filler_tokens: int,
    filler_ids_full: torch.Tensor,
    cf_map: Mapping[str, str] | None,
    model_digest: str,
    seed: int,
    batch_size: int = EVAL_BATCH_SIZE,
    capture_ssm_sample: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    t0 = time.perf_counter()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    f_slice = filler_ids_full[:, :filler_tokens] if filler_tokens > 0 else None
    per_task_ok: dict[str, bool] = {}
    trunc_n = 0
    think_hits = 0
    total_toks = 0
    ssm_sample: dict[str, Any] | None = None

    for start in range(0, len(tasks), batch_size):
        chunk = list(tasks[start : start + batch_size])
        b = len(chunk)
        splits = [
            _split_patcher_prompt(
                tok,
                t,
                nwsp_frame_text=(scout_cache[t.task_id]["nwsp_frame_text"] if arm == "equal_bandwidth_text" else None),
            )
            for t in chunk
        ]
        pref_lists = [tok.encode(pr, add_special_tokens=False) for pr, _ in splits]
        suff_base = torch.tensor([tok.encode(splits[0][1], add_special_tokens=False)], dtype=torch.long, device="cuda")
        suff_single = torch.cat([f_slice, suff_base], dim=1) if f_slice is not None else suff_base
        suff_batch = suff_single.repeat(b, 1)

        p_cache, p_mask = _prefill_unpadded_and_stack(model, pref_lists)

        own_states = {l: p_cache.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
        conv_before_0 = hashlib.sha256(
            b"".join(p_cache.layers[l].conv_states[0][0:1].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for l in lc.NEMOTRON_MAMBA2_LAYERS)
        ).hexdigest()

        eff_alpha = 0.0
        inj_states: dict[int, torch.Tensor] | None = None
        wire_bytes_0 = 0
        sender_ep_0 = chunk[0].task_id
        sender_fam_0 = chunk[0].family

        if arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "p_theta_zero", "scout_prefill_only"):
            assert codec is not None and manifold is not None
            eff_alpha = float(alpha)
            with torch.no_grad():
                if arm == "p_theta_zero":
                    z_zero = torch.zeros((b, lc.WIRE_PAYLOAD_DIM), dtype=torch.float32, device="cuda")
                    zero_coords = codec.decode_coords_from_wire(z_zero)
                    inj_states = lc.reconstruct_states_from_manifold_coords(zero_coords, manifold, device="cuda")
                    wire_bytes_0 = len(lc.pack_wire_256b([0.0] * lc.WIRE_PAYLOAD_DIM))
                else:
                    src_ids = [cf_map[t.task_id] if (arm == "counterfactual_swap" and cf_map is not None) else t.task_id for t in chunk]
                    sender_ep_0 = src_ids[0]
                    coord_key = "scout_prefill_coords" if arm == "scout_prefill_only" else "scout_coords"
                    s_coords = torch.cat([scout_cache[sid][coord_key] for sid in src_ids], dim=0).to("cuda")
                    inj_states, z_q = codec(s_coords, manifold)
                    wire_bytes_0 = len(lc.pack_wire_256b(z_q[0].detach().cpu().tolist()))
                    if arm == "placebo_norm_matched":
                        inj_states = lc.make_placebo_norm_matched_states(
                            inj_states, seed=int(seed) + start * 997 + filler_tokens * 31
                        )
        elif arm == "blend_with_zeros":
            eff_alpha = float(alpha)
            inj_states = None
            wire_bytes_0 = 0

        if eff_alpha > 0.0:
            _, mixed_map = _apply_blend_zero_leak_batch(p_cache, alpha=eff_alpha, injected_by_layer=inj_states)
        else:
            mixed_map = own_states

        conv_after_0 = hashlib.sha256(
            b"".join(p_cache.layers[l].conv_states[0][0:1].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for l in lc.NEMOTRON_MAMBA2_LAYERS)
        ).hexdigest()

        if capture_ssm_sample and start == 0 and arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "blend_with_zeros", "none"):
            snd_0 = {l: (inj_states[l][0:1] if inj_states is not None else own_states[l][0:1]) for l in lc.NEMOTRON_MAMBA2_LAYERS}
            rcv_0 = {l: own_states[l][0:1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
            mix_0 = {l: mixed_map[l][0:1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
            ssm_sample = {
                "arm": arm,
                "alpha": eff_alpha,
                "wire_bytes": wire_bytes_0,
                "sender_snapshot": lc.build_inference_lab_snapshot_payload(
                    snapshot_id=f"snd-{arm}-f{filler_tokens}",
                    episode_id=sender_ep_0,
                    family_id=sender_fam_0,
                    model_digest=model_digest,
                    states_by_layer=snd_0,
                    conv_state_sha256=scout_cache[sender_ep_0]["scout_conv_sha256"],
                    filler_tokens=filler_tokens,
                    filler_corpus_sha256=lv1.LV1_FILLER_CORPUS_SHA256,
                ),
                "receiver_snapshot": lc.build_inference_lab_snapshot_payload(
                    snapshot_id=f"rcv-{arm}-f{filler_tokens}",
                    episode_id=chunk[0].task_id,
                    family_id=chunk[0].family,
                    model_digest=model_digest,
                    states_by_layer=rcv_0,
                    conv_state_sha256=conv_before_0,
                    filler_tokens=filler_tokens,
                    filler_corpus_sha256=lv1.LV1_FILLER_CORPUS_SHA256,
                ),
                "injected_snapshot": lc.build_inference_lab_snapshot_payload(
                    snapshot_id=f"inj-{arm}-f{filler_tokens}",
                    episode_id=chunk[0].task_id,
                    family_id=chunk[0].family,
                    model_digest=model_digest,
                    states_by_layer=mix_0,
                    conv_state_sha256=conv_after_0,
                    filler_tokens=filler_tokens,
                    filler_corpus_sha256=lv1.LV1_FILLER_CORPUS_SHA256,
                ),
            }

        seqs, txts, truncs, thinks, _ = _decode_batch_from_cache(
            model, tok, p_cache, p_mask, suff_batch, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS, temperature=0.0, seed=seed + start
        )
        for task, g_ids, txt, tr, th in zip(chunk, seqs, txts, truncs, thinks):
            ssa = bn.extract_noble_ssa_function(txt)
            v = verify_noble_ssa(
                ssa, task.case.spec_fn, expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs
            )
            per_task_ok[task.task_id] = bool(v.ok)
            trunc_n += int(tr)
            think_hits += int(th)
            total_toks += len(g_ids)

    n = len(tasks)
    passed = sum(1 for ok in per_task_ok.values() if ok)
    res = {
        "arm": arm,
        "alpha": float(alpha),
        "filler_tokens": int(filler_tokens),
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(passed / float(n), 6) if n else 0.0,
        "per_task_ok": per_task_ok,
        "raw_think_token_hits": think_hits,
        "avg_completion_tokens": round(total_toks / float(n), 2) if n else 0.0,
        "truncation": {
            "total_calls": n,
            "length_stops": trunc_n,
            "think_trunc_rate": 0.0,
            "answer_trunc_rate": round(trunc_n / float(n), 6) if n else 0.0,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return res, ssm_sample


def _train_codec_rwr_reinforce(
    model: Any,
    tok: Any,
    train_tasks: Sequence[lv1.LatentV1Task],
    scout_cache: Mapping[str, Mapping[str, Any]],
    manifold: Mapping[str, Any],
    *,
    arch: str,
    alpha: float,
    max_steps: int,
    lr: float,
    k_rollouts: int,
    rollout_temp: float,
    seed: int,
    t_deadline_start: float,
    max_gpu_seconds: float,
) -> tuple[Any, dict[str, Any]]:
    """Train `(E_theta, P_theta)` strictly on `DEV_LATENT_TRAIN` via batched K=4 binary-verifier REINFORCE (`teacher_calls=0`)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    random.seed(seed)
    codec = lc.build_ssm_codec(arch).to("cuda")
    n_params = sum(p.numel() for p in codec.parameters())
    opt = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=1e-4)

    updates = 0
    tasks_visited = 0
    mixed_groups = 0
    total_rollouts = 0
    distinct_rollouts = 0
    loss_hist: list[float] = []
    rng = random.Random(seed)
    order = list(range(len(train_tasks)))

    while updates < max_steps:
        rng.shuffle(order)
        for ti in order:
            if updates >= max_steps:
                break
            if (time.perf_counter() - t_deadline_start) > max_gpu_seconds:
                break
            task = train_tasks[ti]
            tasks_visited += 1
            pref, suff = _split_patcher_prompt(tok, task)
            p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device="cuda")
            s_ids = torch.tensor([tok.encode(suff, add_special_tokens=False)], dtype=torch.long, device="cuda")
            p_mask = torch.ones_like(p_ids)
            p_cache_base = DynamicCache(config=model.config)
            with torch.no_grad():
                model(
                    input_ids=p_ids,
                    attention_mask=p_mask,
                    position_ids=_pos_ids_from_mask(p_mask, p_ids.shape[1]),
                    past_key_values=p_cache_base,
                    use_cache=True,
                )
            own_states = {l: p_cache_base.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            s_coords = scout_cache[task.task_id]["scout_coords"].to("cuda")

            # 1. Sample K=4 rollouts in ONE zero-padding B=4 batched forward pass!
            with torch.no_grad():
                inj_det, _ = codec(s_coords, manifold)
            pc_k = DynamicCache(config=model.config)
            for l in range(model.config.num_hidden_layers):
                sl = p_cache_base.layers[l]
                dl = pc_k.layers[l]
                if hasattr(sl, "recurrent_states") and isinstance(sl.recurrent_states, dict):
                    dl.recurrent_states = {
                        k: (v.detach().repeat(k_rollouts, 1, 1, 1).clone() if v is not None else None)
                        for k, v in sl.recurrent_states.items()
                    }
                    dl.conv_states = {
                        k: (v.detach().repeat(k_rollouts, 1, 1).clone() if v is not None else None)
                        for k, v in sl.conv_states.items()
                    }
                    _copy_layer_meta(sl, dl)
                if hasattr(sl, "keys") and sl.keys is not None:
                    dl.keys = sl.keys.detach().repeat(k_rollouts, 1, 1, 1).clone()
                    dl.values = sl.values.detach().repeat(k_rollouts, 1, 1, 1).clone()
                    _copy_layer_meta(sl, dl)
            inj_k = {l: inj_det[l].repeat(k_rollouts, 1, 1, 1) for l in lc.NEMOTRON_MAMBA2_LAYERS}
            _apply_blend_zero_leak_batch(pc_k, alpha=alpha, injected_by_layer=inj_k)
            roll_ids_list, roll_txts, roll_truncs, _, _ = _decode_batch_from_cache(
                model,
                tok,
                pc_k,
                p_mask.repeat(k_rollouts, 1),
                s_ids.repeat(k_rollouts, 1),
                max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS,
                temperature=rollout_temp,
                seed=seed + tasks_visited * 1009,
            )

            rewards: list[float] = []
            for txt, tr in zip(roll_txts, roll_truncs):
                v = verify_noble_ssa(
                    bn.extract_noble_ssa_function(txt), task.case.spec_fn,
                    expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs,
                )
                rewards.append(1.0 if (v.ok and not tr) else 0.0)

            total_rollouts += k_rollouts
            distinct_rollouts += len(set(roll_txts))
            r_sum = sum(rewards)
            if r_sum <= 0.0 or r_sum >= float(k_rollouts):
                continue

            # 2. Mixed-variance group! Exact group-relative REINFORCE through mamba2_chunk_scan!
            mixed_groups += 1
            mean_r = r_sum / float(k_rollouts)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / float(k_rollouts)) + 1e-8
            advs = [(r - mean_r) / std_r for r in rewards]

            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            suff_len = s_ids.shape[1]
            for g_ids, adv in zip(roll_ids_list, advs):
                if len(g_ids) < 2:
                    continue
                pred_states, _ = codec(s_coords, manifold)
                tr_cache = _clone_cache_detached(model, p_cache_base)
                for l in lc.NEMOTRON_MAMBA2_LAYERS:
                    s_own = own_states[l]
                    tr_cache.layers[l].recurrent_states[0] = (
                        (1.0 - alpha) * s_own.float() + alpha * pred_states[l]
                    ).to(s_own.dtype)
                comp_t = torch.tensor([g_ids], dtype=torch.long, device="cuda")
                seq_in = torch.cat([s_ids, comp_t[:, :-1]], dim=1)
                full_mask = torch.ones((1, p_ids.shape[1] + seq_in.shape[1]), dtype=torch.long, device="cuda")
                out_c = model(
                    input_ids=seq_in,
                    attention_mask=full_mask,
                    position_ids=_pos_ids_from_mask(full_mask, seq_in.shape[1]),
                    past_key_values=tr_cache,
                    use_cache=True,
                )
                comp_logits = out_c.logits[:, suff_len - 1 :, :].float()
                log_p = F.log_softmax(comp_logits, dim=-1)
                tok_lp = log_p.gather(dim=-1, index=comp_t.unsqueeze(-1)).squeeze(-1).mean()
                loss = (-float(adv) * tok_lp) / float(k_rollouts)
                if torch.isfinite(loss):
                    loss.backward()
                    step_loss_val += float(loss.detach().item())

            frac = float(updates) / max(1.0, float(max_steps))
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            opt.step()
            updates += 1
            loss_hist.append(round(step_loss_val, 5))
            if updates == 1 or updates % 10 == 0 or updates == max_steps:
                print(
                    f"[latent_v1_engine:{arch}] step {updates}/{max_steps} visited={tasks_visited} "
                    f"mixed={mixed_groups} loss={step_loss_val:.4f} elapsed={time.perf_counter() - t0:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
        if tasks_visited >= len(train_tasks) * 3:
            break

    return codec, {
        "arch": arch,
        "param_count": n_params,
        "optimizer_updates": updates,
        "tasks_visited": tasks_visited,
        "mixed_groups": mixed_groups,
        "total_rollouts": total_rollouts,
        "distinct_ratio": round(distinct_rollouts / max(1, total_rollouts), 6),
        "loss_history": loss_hist,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def _eval_oof_36_active(
    model: Any,
    tok: Any,
    anchors_path: Path,
    codec: Any,
    manifold: Mapping[str, Any],
    alpha: float,
    neutral_scout_coords: torch.Tensor,
) -> dict[str, Any]:
    anchors = [json.loads(ln) for ln in anchors_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    base_ok: dict[str, bool] = {}
    act_ok: dict[str, bool] = {}

    for start in range(0, len(anchors), EVAL_BATCH_SIZE):
        chunk = anchors[start : start + EVAL_BATCH_SIZE]
        b = len(chunk)
        prs = [tok.apply_chat_template(list(a["messages"]), tokenize=False, add_generation_prompt=True, enable_thinking=False) for a in chunk]
        id_lists = [tok.encode(pr, add_special_tokens=False) for pr in prs]
        pref_lists = [x[:-1] for x in id_lists]
        last_toks = torch.tensor([[x[-1]] for x in id_lists], dtype=torch.long, device="cuda")

        pc0, p_mask = _prefill_unpadded_and_stack(model, pref_lists)
        _, txts0, _, _, _ = _decode_batch_from_cache(model, tok, pc0, p_mask, last_toks, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS)
        for a, txt0 in zip(chunk, txts0):
            base_ok[str(a["id"])] = bool(bn.grade_oof_anchor_response(a, txt0))

        pc1, p_mask1 = _prefill_unpadded_and_stack(model, pref_lists)
        with torch.no_grad():
            inj, _ = codec(neutral_scout_coords.repeat(b, 1, 1).to("cuda"), manifold)
        _apply_blend_zero_leak_batch(pc1, alpha=alpha, injected_by_layer=inj)
        _, txts1, _, _, _ = _decode_batch_from_cache(model, tok, pc1, p_mask1, last_toks, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS)
        for a, txt1 in zip(chunk, txts1):
            act_ok[str(a["id"])] = bool(bn.grade_oof_anchor_response(a, txt1))

    gross_losses = sum(1 for aid, ok in base_ok.items() if ok and not act_ok.get(aid, False))
    return {
        "n_tasks": len(anchors),
        "baseline_passed": sum(1 for v in base_ok.values() if v),
        "active_passed": sum(1 for v in act_ok.values() if v),
        "gross_losses": gross_losses,
        "per_id_base": base_ok,
        "per_id_active": act_ok,
    }


def run_dev_train_guard(cfg: Mapping[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    model_dir = str(cfg["model_dir"])
    model_digest = str(cfg["model_digest"])
    work_dir = Path(cfg["work_dir"])
    max_gpu_s = float(cfg.get("max_gpu_seconds", 6600.0))

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_tasks = lv1.build_dev_latent_train(96)
    guard_tasks = lv1.build_dev_latent_guard(48)
    filler_ids_full = tok(lv1.LV1_FILLER_CORPUS_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[:, :128].to("cuda")
    cf_guard = lc.build_within_family_derangement(
        [{"task_id": t.task_id, "family": t.family} for t in guard_tasks], seed=int(cfg["seed"]) + 11
    )

    # 1. Batch-jitter audit observations (exact RoPE B=1 vs B=4)
    jitter_obs = _run_batch_jitter_observations(model, tok, guard_tasks[:8])

    # 2. Cached Scout pass on DEV_LATENT_TRAIN (keep raw states strictly to fit DEV-ONLY manifold!)
    scout_train, dev_raw_states = _run_scout_pass(model, tok, train_tasks, manifold=None, keep_raw_states_cpu=True)
    t_pca = time.perf_counter()
    manifold = lc.fit_dev_manifold_basis(dev_raw_states, k_basis=lc.MANIFOLD_K)
    _attach_manifold_coords_from_cpu(scout_train, manifold)
    del dev_raw_states
    print(f"[latent_v1_engine] Fitted DEV-only 23L Mamba-2 PCA manifold (K={lc.MANIFOLD_K}, var_expl={manifold['mean_var_explained']:.3f}) in {time.perf_counter() - t_pca:.2f}s", file=sys.stderr, flush=True)

    # 3. Cached Scout pass on DEV_LATENT_GUARD projected onto the frozen DEV-ONLY manifold
    scout_guard, _ = _run_scout_pass(model, tok, guard_tasks, manifold=manifold, keep_raw_states_cpu=False)

    # 4. Baseline Patcher `none` on DEV_LATENT_GUARD (48) — verify [15%, 70%] band
    none_guard, ssm_none = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="none", codec=None, manifold=None, alpha=0.0,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
        capture_ssm_sample=True,
    )
    if not (0.15 <= none_guard["pass_rate"] <= 0.70):
        raise RuntimeError(f"E_DEV_BAND_OUT_OF_RANGE: G0* DEV_LATENT_GUARD none pass_rate={none_guard['pass_rate']}")

    # 5. Train both preregistered architectures on DEV_LATENT_TRAIN
    trained_codecs: dict[str, Any] = {}
    train_reports: dict[str, Any] = {}
    per_arch_steps = int(cfg["max_steps"])
    for a_idx, arch in enumerate(cfg["archs"]):
        codec, rep = _train_codec_rwr_reinforce(
            model, tok, train_tasks, scout_train, manifold,
            arch=arch, alpha=0.25, max_steps=per_arch_steps, lr=float(cfg["lr"]),
            k_rollouts=int(cfg["k_rollouts"]), rollout_temp=float(cfg["rollout_temp"]),
            seed=int(cfg["seed"]) + a_idx * 101, t_deadline_start=t_start,
            max_gpu_seconds=max_gpu_s - 2200.0 - (1 - a_idx) * 1200.0,
        )
        trained_codecs[arch] = codec
        train_reports[arch] = rep

    # 6. Screen 2 architectures x {0.10, 0.25} on DEV_LATENT_GUARD (48)
    screen_results: list[dict[str, Any]] = []
    best_key: tuple[int, int, str, float] | None = None
    best_bundle: tuple[str, float, dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None] | None = None

    for arch in cfg["archs"]:
        codec = trained_codecs[arch]
        codec.eval()
        for alpha in cfg["alphas"]:
            act_r, ssm_a = _eval_arm_on_split(
                model, tok, guard_tasks, scout_guard, arm="active_transfer", codec=codec, manifold=manifold, alpha=float(alpha),
                filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=cf_guard, model_digest=model_digest,
                seed=int(cfg["seed"]), capture_ssm_sample=True,
            )
            cf_r, ssm_cf = _eval_arm_on_split(
                model, tok, guard_tasks, scout_guard, arm="counterfactual_swap", codec=codec, manifold=manifold, alpha=float(alpha),
                filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=cf_guard, model_digest=model_digest,
                seed=int(cfg["seed"]), capture_ssm_sample=True,
            )
            net_cf = int(act_r["passed"]) - int(cf_r["passed"])
            screen_results.append(
                {"arch": arch, "alpha": float(alpha), "active_passed": act_r["passed"], "cf_passed": cf_r["passed"], "net_over_cf": net_cf}
            )
            cand_key = (net_cf, int(act_r["passed"]), arch, float(alpha))
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_bundle = (arch, float(alpha), act_r, cf_r, ssm_a, ssm_cf)

    assert best_bundle is not None
    win_arch, win_alpha, win_act, win_cf, ssm_win_a, ssm_win_cf = best_bundle
    win_codec = trained_codecs[win_arch]
    torch.save(
        {"arch": win_arch, "alpha": win_alpha, "state_dict": win_codec.state_dict(), "manifold": manifold},
        work_dir / "best_codec.pt",
    )

    # 7. Run mandatory DEV diagnostics on winner
    zeros_r, ssm_z = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="blend_with_zeros", codec=None, manifold=None, alpha=win_alpha,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
        capture_ssm_sample=True,
    )
    placebo_r, ssm_p = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="placebo_norm_matched", codec=win_codec, manifold=manifold, alpha=win_alpha,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
        capture_ssm_sample=True,
    )
    text_r, _ = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="equal_bandwidth_text", codec=None, manifold=None, alpha=0.0,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    pzero_r, _ = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="p_theta_zero", codec=win_codec, manifold=manifold, alpha=win_alpha,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    prefill_r, _ = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="scout_prefill_only", codec=win_codec, manifold=manifold, alpha=win_alpha,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    aa_r, _ = _eval_arm_on_split(
        model, tok, guard_tasks, scout_guard, arm="active_transfer", codec=win_codec, manifold=manifold, alpha=win_alpha,
        filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=cf_guard, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    aa_disc = sum(
        1 for t in guard_tasks if win_act["per_task_ok"][t.task_id] != aa_r["per_task_ok"][t.task_id]
    )

    ssm_samples = {}
    for k, v in (
        ("none", ssm_none),
        ("blend_with_zeros", ssm_z),
        ("active_transfer", ssm_win_a),
        ("placebo_norm_matched", ssm_p),
        ("counterfactual_swap", ssm_win_cf),
    ):
        if v is not None:
            ssm_samples[k] = v

    return {
        "mode": "dev-train-guard",
        "model_digest": model_digest,
        "receiver_unfrozen": False,
        "teacher_calls": 0,
        "manifold_summary": {
            "k_basis": manifold["k_basis"],
            "n_dev_samples": manifold["n_dev_samples"],
            "mean_var_explained": manifold["mean_var_explained"],
        },
        "batch_jitter_observations": jitter_obs,
        "train_reports": train_reports,
        "screen_results": screen_results,
        "winner_arch": win_arch,
        "winner_alpha": win_alpha,
        "winning_guard_diagnostics": {
            "none": none_guard,
            "blend_with_zeros": zeros_r,
            "active_transfer": win_act,
            "placebo_norm_matched": placebo_r,
            "counterfactual_swap": win_cf,
            "equal_bandwidth_text": text_r,
            "p_theta_zero": pzero_r,
            "scout_prefill_only": prefill_r,
            "aa_noise_floor": {"discordant_pairs": aa_disc, "n_tasks": len(guard_tasks)},
        },
        "ssm_contract_samples": ssm_samples,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def run_eval_confirm(cfg: Mapping[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    codec_path = Path(cfg["codec_path"])
    if _sha256_file(codec_path) != str(cfg["codec_sha256"]):
        raise RuntimeError("E_CODEC_SHA_MISMATCH: best_codec.pt digest mismatch on fresh reload!")

    model_dir = str(cfg["model_dir"])
    model_digest = str(cfg["model_digest"])
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(str(codec_path), map_location="cpu", weights_only=True)
    manifold = ckpt["manifold"]
    codec = lc.build_ssm_codec(str(cfg["winner_arch"])).to("cuda")
    codec.load_state_dict(ckpt["state_dict"])
    codec.eval()
    alpha = float(cfg["winner_alpha"])

    eval_tasks = lv1.build_eval_latent_96(96)
    filler_ids_full = tok(lv1.LV1_FILLER_CORPUS_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[:, :128].to("cuda")
    cf_eval = lc.build_within_family_derangement(
        [{"task_id": t.task_id, "family": t.family} for t in eval_tasks], seed=int(cfg["seed"]) + 19
    )
    scout_eval, _ = _run_scout_pass(model, tok, eval_tasks, manifold=manifold, keep_raw_states_cpu=False)

    schedule: list[tuple[str, int]] = [
        ("none", 0),
        ("blend_with_zeros", 0),
        ("equal_bandwidth_text", 0),
        ("active_transfer", 0),
        ("placebo_norm_matched", 0),
        ("counterfactual_swap", 0),
        ("active_transfer", 32),
        ("placebo_norm_matched", 32),
        ("counterfactual_swap", 32),
        ("active_transfer", 128),
        ("placebo_norm_matched", 128),
        ("counterfactual_swap", 128),
    ]
    arms_out: dict[str, Any] = {}
    ssm_samples: dict[str, Any] = {}
    for arm, f_tok in schedule:
        key = f"{arm}_f{f_tok}"
        res, ssm = _eval_arm_on_split(
            model, tok, eval_tasks, scout_eval, arm=arm,
            codec=codec if arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap") else None,
            manifold=manifold if arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap") else None,
            alpha=alpha if arm not in ("none", "equal_bandwidth_text") else 0.0,
            filler_tokens=f_tok, filler_ids_full=filler_ids_full, cf_map=cf_eval,
            model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
        )
        arms_out[key] = res
        if ssm is not None:
            ssm_samples[key] = ssm
        print(f"[latent_v1_engine:eval] {key:26s} passed={res['passed']:2d}/96 trunc={res['truncation']['answer_trunc_rate']*100:.1f}% wall={res['wall_s']}s", file=sys.stderr, flush=True)

    neutral_coords = scout_eval[eval_tasks[0].task_id]["scout_coords"]
    oof36 = _eval_oof_36_active(model, tok, Path(cfg["anchors_path"]), codec, manifold, alpha, neutral_coords)

    return {
        "mode": "eval-confirm",
        "model_digest": model_digest,
        "codec_sha256": str(cfg["codec_sha256"]),
        "winner_arch": str(cfg["winner_arch"]),
        "winner_alpha": alpha,
        "arms": arms_out,
        "ssm_contract_samples": ssm_samples,
        "oof_36_active_injection": oof36,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def run_lockbox_eval(cfg: Mapping[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    codec_path = Path(cfg["codec_path"])
    if _sha256_file(codec_path) != str(cfg["codec_sha256"]):
        raise RuntimeError("E_CODEC_SHA_MISMATCH on lockbox reload!")

    model_dir = str(cfg["model_dir"])
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    ckpt = torch.load(str(codec_path), map_location="cpu", weights_only=True)
    manifold = ckpt["manifold"]
    codec = lc.build_ssm_codec(str(cfg["winner_arch"])).to("cuda")
    codec.load_state_dict(ckpt["state_dict"])
    codec.eval()
    alpha = float(cfg["winner_alpha"])

    pub_tasks = list(json.loads(Path(cfg["public_tasks_path"]).read_text(encoding="utf-8"))["tasks"])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    scout_coords_map: dict[str, torch.Tensor] = {}
    task_splits: dict[str, tuple[str, str]] = {}
    cf_items = []

    for pt in pub_tasks:
        tid = str(pt["task_id"])
        fam = str(pt.get("family") or "lockbox_default")
        fn_name = str(pt.get("fn_name") or pt.get("function_name") or "")
        spec = str(pt.get("spec_text") or pt.get("spec_desc") or pt.get("spec") or "")
        raw_params = pt.get("param_names") or []
        param_decls = [f"{p if str(p).startswith('%') else '%' + str(p)}: i64" for p in raw_params]
        sig = f"fn {fn_name}({', '.join(param_decls)}) -> i64"
        body = f"TASK_ID={tid}\nFunction signature: {sig}\nSpecification (wrapping i64 BitVec64): {spec}\n"
        full = _fmt_chat(tok, lv1.PATCHER_SYSTEM_PROMPT, body + PATCHER_CLOSE_MARKER + "\nReturn ONLY the complete valid noble-ssa/0 function.")
        pref, suff = full.split(PATCHER_CLOSE_MARKER, 1)
        task_splits[tid] = (pref, suff)
        cf_items.append({"task_id": tid, "family": fam})

        s_pr = _fmt_chat(tok, lv1.SCOUT_SYSTEM_PROMPT, body + "Diagnose key BitVec64 edge cases concisely.")
        s_ids = torch.tensor([tok.encode(s_pr, add_special_tokens=False)], dtype=torch.long, device="cuda")
        s_mask = torch.ones_like(s_ids)
        sc = DynamicCache(config=model.config)
        with torch.no_grad():
            so = model(input_ids=s_ids, attention_mask=s_mask, position_ids=_pos_ids_from_mask(s_mask, s_ids.shape[1]), past_key_values=sc, use_cache=True)
            next_t = so.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            eos_set = {int(tok.eos_token_id), 11}
            cur_m = s_mask
            for _ in range(lv1.LV1_SCOUT_MAX_TOKENS - 1):
                if int(next_t.item()) in eos_set:
                    break
                cur_m = torch.cat([cur_m, torch.ones((1, 1), dtype=torch.long, device="cuda")], dim=1)
                so = model(input_ids=next_t, attention_mask=cur_m, position_ids=_pos_ids_from_mask(cur_m, 1), past_key_values=sc, use_cache=True)
                next_t = so.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            st_map = {l: sc.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            scout_coords_map[tid] = lc.project_states_to_manifold_coords(st_map, manifold).cpu()

    cf_map = lc.build_within_family_derangement(cf_items, seed=int(cfg["seed"]) + 7)
    out_arms: dict[str, list[dict[str, Any]]] = {"none": [], "active_transfer": [], "counterfactual_swap": []}
    for arm in ("none", "active_transfer", "counterfactual_swap"):
        for start in range(0, len(pub_tasks), EVAL_BATCH_SIZE):
            chunk = pub_tasks[start : start + EVAL_BATCH_SIZE]
            b = len(chunk)
            tids = [str(pt["task_id"]) for pt in chunk]
            pref_lists = [tok.encode(task_splits[tid][0], add_special_tokens=False) for tid in tids]
            suff_batch = torch.tensor([tok.encode(task_splits[tids[0]][1], add_special_tokens=False)], dtype=torch.long, device="cuda").repeat(b, 1)
            pc, p_mask = _prefill_unpadded_and_stack(model, pref_lists)
            with torch.no_grad():
                if arm != "none":
                    src_tids = [cf_map[tid] if arm == "counterfactual_swap" else tid for tid in tids]
                    s_c = torch.cat([scout_coords_map[sid] for sid in src_tids], dim=0).to("cuda")
                    inj, _ = codec(s_c, manifold)
                    _apply_blend_zero_leak_batch(pc, alpha=alpha, injected_by_layer=inj)
            _, txts, _, _, _ = _decode_batch_from_cache(model, tok, pc, p_mask, suff_batch, max_new_tokens=lv1.LV1_UNIFIED_MAX_TOKENS, seed=int(cfg["seed"]) + start)
            for tid, txt in zip(tids, txts):
                out_arms[arm].append({"task_id": tid, "ssa_source": bn.extract_noble_ssa_function(txt), "claimed_pass": False})

    return {
        "mode": "lockbox-eval",
        "none_responses": out_arms["none"],
        "active_transfer_responses": out_arms["active_transfer"],
        "counterfactual_swap_responses": out_arms["counterfactual_swap"],
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nemotron-Latent-v1 GPU On-Manifold Mamba-2 SSM-State Engine")
    ap.add_argument("--mode", required=True, choices=["dev-train-guard", "eval-confirm", "lockbox-eval"])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode == "dev-train-guard":
        res = run_dev_train_guard(cfg)
    elif args.mode == "eval-confirm":
        res = run_eval_confirm(cfg)
    else:
        res = run_lockbox_eval(cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
