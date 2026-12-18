#!/usr/bin/env python3
"""`Nemotron-Latent-v3` GPU Engine (gb10-node-2): Strict Partial-Observability Mamba-2 23L SSM Telepathy.

Upgrades `Nemotron-Latent-v2` (`docs/vault/75-*.adoc`) to achieve provable `LATENT_TELEPATHY_CONFIRMED`:
  1. Strict partial-observability task suite (`latent_v3_tasks.py`): Patcher sees ONLY the redacted
     skeleton (`<= 16.67%` blind upper bound, `0.0%` counterfactual-oracle transfer), while Scout sees
     the private operational dossier (`272/272` oracle positive control).
  2. Co-adapted `r = 8` Receiver LoRA (`ReceiverLoRALinear`) on upper 11 Mamba-2 layers
     `[28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]` `mixer.in_proj` + `mixer.out_proj` (`~1.74M`
     LoRA params + `0.45M` codec = `~2.19M <= 4M`), jointly trained with `shared_cross_layer_manifold`
     (`<= 256 B` STE int8 wire) on DEV-only self-solved `G0*` trajectories (`teacher_calls = 0`).
  3. Sequence-level log-odds counterfactual-margin contrastive loss (`delta_nats = nll_cf_sum - nll_pos_sum`,
     undiluted by visible skeleton length) using hidden-config-disjoint within-family derangements.
  4. Exact per-(layer, head) spherical L2 norm-matched SSM blending (`5/5 VALID` in Rust `inference-lab`
     SSM-v2, `0` `E_SSM_NORM_MISMATCH`, `0` `conv_state` leak) + explicit `"batch_size"` on all
     `batch_jitter_observations` + full `lockbox-eval` mode for blind external `environment-lab`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bootstrap_nemotron as bn  # noqa: E402
import latent_codec as lc  # noqa: E402
import latent_v1_engine as lv1e  # noqa: E402
import latent_v3_tasks as lv3  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

RECEIVER_LORA_LAYERS: tuple[int, ...] = (28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50)
RECEIVER_LORA_TARGETS: tuple[str, ...] = ("in_proj", "out_proj")
RECEIVER_LORA_RANK = 8
RECEIVER_LORA_ALPHA = 8.0
PATCHER_CLOSE_MARKER_V3 = "<<<LV3_INJECT_BOUNDARY>>>"


class ReceiverLoRALinear(nn.Module):
    """Zero-dependency toggleable rank-r LoRA wrapper around a frozen `nn.Linear`."""

    def __init__(self, base: nn.Linear, *, rank: int = RECEIVER_LORA_RANK, alpha: float = RECEIVER_LORA_ALPHA) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))
        self.enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def attach_receiver_lora(
    model: Any,
    *,
    layers: Sequence[int] = RECEIVER_LORA_LAYERS,
    targets: Sequence[str] = RECEIVER_LORA_TARGETS,
    rank: int = RECEIVER_LORA_RANK,
    alpha: float = RECEIVER_LORA_ALPHA,
) -> list[ReceiverLoRALinear]:
    """Wrap `backbone.layers.{l}.mixer.{target}` on selected Mamba-2 layers with toggleable LoRA."""
    wrappers: list[ReceiverLoRALinear] = []
    backbone = getattr(model, "model", None) or getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "layers"):
        raise RuntimeError(f"E_LORA_BACKBONE_MISSING: cannot locate layers on {type(model)}")
    backbone_layers = backbone.layers
    for l in layers:
        mixer = backbone_layers[int(l)].mixer
        for target_name in targets:
            orig = getattr(mixer, str(target_name), None)
            if not isinstance(orig, nn.Linear):
                raise RuntimeError(f"E_LORA_TARGET_MISSING: layer {l} mixer.{target_name} is {type(orig)}")
            w = ReceiverLoRALinear(orig, rank=rank, alpha=alpha)
            setattr(mixer, str(target_name), w)
            wrappers.append(w)
    return wrappers


@contextmanager
def receiver_lora_enabled(wrappers: Sequence[ReceiverLoRALinear], enabled: bool) -> Iterator[None]:
    prev = [w.enabled for w in wrappers]
    for w in wrappers:
        w.enabled = bool(enabled)
    try:
        yield
    finally:
        for w, p in zip(wrappers, prev):
            w.enabled = p


def receiver_lora_state_dict(wrappers: Sequence[ReceiverLoRALinear]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for idx, w in enumerate(wrappers):
        out[f"w{idx}.lora_a"] = w.lora_a.detach().cpu().clone()
        out[f"w{idx}.lora_b"] = w.lora_b.detach().cpu().clone()
    return out


def load_receiver_lora_state_dict(wrappers: Sequence[ReceiverLoRALinear], sd: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for idx, w in enumerate(wrappers):
            w.lora_a.copy_(sd[f"w{idx}.lora_a"].to(w.lora_a.device, dtype=w.lora_a.dtype))
            w.lora_b.copy_(sd[f"w{idx}.lora_b"].to(w.lora_b.device, dtype=w.lora_b.dtype))


def receiver_lora_frob_norm(wrappers: Sequence[ReceiverLoRALinear]) -> float:
    tot_sq = 0.0
    with torch.no_grad():
        for w in wrappers:
            dw = (w.lora_b @ w.lora_a) * w.scale
            tot_sq += float((dw * dw).sum().item())
    return math.sqrt(tot_sq)


def _fmt_chat_v3(tok: Any, sys_txt: str, usr_txt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": sys_txt}, {"role": "user", "content": usr_txt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=lv3.LV3_UNIFIED_ENABLE_THINKING,
    )


def _split_patcher_prompt_v3(
    tok: Any,
    task: lv3.LatentV3Task,
    *,
    nwsp_frame_text: str | None = None,
) -> tuple[str, str]:
    body = (
        f"TASK_ID={task.task_id}\n"
        f"Redacted noble-ssa/0 skeleton (wrapping i64 BitVec64):\n{task.stripped_skeleton}\n"
        f"Candidate domain: {task.candidate_domain_text}\n"
    )
    if nwsp_frame_text is not None:
        body += f"Scout NWSP-1 frame (<=256B): {nwsp_frame_text}\n"
    full = _fmt_chat_v3(
        tok,
        lv3.PATCHER_SYSTEM_PROMPT,
        body + PATCHER_CLOSE_MARKER_V3 + "\nReturn ONLY the complete filled valid noble-ssa/0 function.",
    )
    prefix, suffix = full.split(PATCHER_CLOSE_MARKER_V3, 1)
    return prefix, suffix


def _apply_spherical_norm_blend_batch(
    cache: Any,
    *,
    alpha: float,
    injected_by_layer: Mapping[int, torch.Tensor] | None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Exact per-(layer, head) `S_own` spherical norm-matched blend (`conv_states` untouched!)."""
    inj_matched_map: dict[int, torch.Tensor] = {}
    mixed_map: dict[int, torch.Tensor] = {}
    a = float(alpha)
    with torch.no_grad():
        for l in lc.NEMOTRON_MAMBA2_LAYERS:
            s_own = cache.layers[l].recurrent_states[0]
            if injected_by_layer is None:
                mixed = ((1.0 - a) * s_own.float()).to(s_own.dtype)
                inj_matched_map[l] = s_own.detach().clone()
            else:
                inj_m, mix_m = lc.spherical_norm_matched_blend_torch(s_own, injected_by_layer[l], alpha=a)
                mixed = mix_m.to(s_own.dtype)
                inj_matched_map[l] = inj_m.to(s_own.dtype).detach().clone()
            cache.layers[l].recurrent_states[0] = mixed
            mixed_map[l] = mixed.detach().clone()
    return inj_matched_map, mixed_map


def _run_scout_pass_v3(
    model: Any,
    tok: Any,
    tasks: Sequence[lv3.LatentV3Task],
    *,
    manifold: Mapping[str, Any] | None = None,
    keep_raw_states_cpu: bool = False,
    batch_size: int = lv1e.EVAL_BATCH_SIZE,
) -> tuple[dict[str, dict[str, Any]], list[dict[int, torch.Tensor]]]:
    """Run ONE deterministic Scout pass per task on the private operational dossier."""
    t0 = time.perf_counter()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_set = {int(tok.eos_token_id), 11}
    cache_out: dict[str, dict[str, Any]] = {}
    raw_states_list: list[dict[int, torch.Tensor]] = []

    for start in range(0, len(tasks), batch_size):
        chunk = list(tasks[start : start + batch_size])
        id_lists = [
            tok.encode(_fmt_chat_v3(tok, lv3.SCOUT_SYSTEM_PROMPT, t.format_scout_prompt()), add_special_tokens=False)
            for t in chunk
        ]
        sc, s_mask, first_logits = lv1e._prefill_unpadded_and_stack_with_logits(model, id_lists)
        b = len(chunk)
        with torch.no_grad():
            prefill_states_b = {l: sc.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            next_tok = first_logits.argmax(dim=-1, keepdim=True)
            seqs = [[int(next_tok[i].item())] for i in range(b)]
            finished = [seqs[i][-1] in eos_set for i in range(b)]
            cur_mask = s_mask
            for _ in range(lv3.LV3_SCOUT_MAX_TOKENS - 1):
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
                    position_ids=lv1e._pos_ids_from_mask(cur_mask, 1),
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
                frame_txt = s_txt.encode("utf-8")[: lv3.LV3_MAX_WIRE_BYTES].decode("utf-8", errors="ignore")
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

    print(f"[latent_v3_engine] Scout cached {len(tasks)} tasks (B={batch_size}) in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    return cache_out, raw_states_list


def _run_batch_jitter_observations_v3(
    model: Any,
    tok: Any,
    tasks: Sequence[lv3.LatentV3Task],
) -> list[dict[str, Any]]:
    """Run B=1 vs B=4 parity check on 8 tasks with explicit `"batch_size"` for upstream Rust `inference-lab`."""
    sub = list(tasks[:8])
    obs: list[dict[str, Any]] = []
    splits = [_split_patcher_prompt_v3(tok, t) for t in sub]

    b1_ref: dict[str, tuple[list[int], bool, torch.Tensor]] = {}
    for task, (pref, suff) in zip(sub, splits):
        p_ids = torch.tensor([tok.encode(pref, add_special_tokens=False)], dtype=torch.long, device="cuda")
        s_ids = torch.tensor([tok.encode(suff, add_special_tokens=False)], dtype=torch.long, device="cuda")
        p_mask = torch.ones_like(p_ids)
        pc = DynamicCache(config=model.config)
        with torch.no_grad():
            model(
                input_ids=p_ids, attention_mask=p_mask,
                position_ids=lv1e._pos_ids_from_mask(p_mask, p_ids.shape[1]),
                past_key_values=pc, use_cache=True,
            )
        seqs, txts, _, _, l0 = lv1e._decode_batch_from_cache(
            model, tok, pc, p_mask, s_ids, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS
        )
        v = verify_noble_ssa(
            bn.extract_noble_ssa_function(txts[0]), task.case.spec_fn,
            expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs,
        )
        b1_ref[task.task_id] = (seqs[0], bool(v.ok), l0[0])
        obs.append({
            "task_id": task.task_id, "tier": "b1", "batch_size": 1, "passed": bool(v.ok),
            "output_token_ids": seqs[0][:64], "max_abs_logit_diff": 0.0, "mean_abs_logit_diff": 0.0,
        })

    for start in range(0, len(sub), 4):
        c_tasks = sub[start : start + 4]
        c_splits = splits[start : start + 4]
        pref_lists = [tok.encode(pr, add_special_tokens=False) for pr, _ in c_splits]
        suff_ids = torch.tensor([tok.encode(c_splits[0][1], add_special_tokens=False)], dtype=torch.long, device="cuda").repeat(len(c_tasks), 1)
        pc, p_mask = lv1e._prefill_unpadded_and_stack(model, pref_lists)
        seqs, txts, _, _, l4 = lv1e._decode_batch_from_cache(
            model, tok, pc, p_mask, suff_ids, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS
        )
        for i, task in enumerate(c_tasks):
            v = verify_noble_ssa(
                bn.extract_noble_ssa_function(txts[i]), task.case.spec_fn,
                expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs,
            )
            _, _, l1 = b1_ref[task.task_id]
            diff = (l4[i] - l1).abs()
            obs.append({
                "task_id": task.task_id, "tier": "b4", "batch_size": 4, "passed": bool(v.ok),
                "output_token_ids": seqs[i][:64],
                "max_abs_logit_diff": round(float(diff.max().item()), 6),
                "mean_abs_logit_diff": round(float(diff.mean().item()), 6),
            })
    return obs


def _harvest_dev_self_solved_v3(
    model: Any,
    tok: Any,
    train_tasks: Sequence[lv3.LatentV3Task],
    *,
    seed: int = 20261205,
    extra_rollouts: int = 2,
    batch_size: int = lv1e.EVAL_BATCH_SIZE,
) -> dict[str, list[int]]:
    """Harvest verified self-solved `noble-ssa/0` completions from untouched `G0*` given Scout's private spec.

    Strictly restricted to `DEV_LATENT_TRAIN (128)` (`teacher_calls = 0`, `0%` GUARD/EVAL overlap).
    """
    t0 = time.perf_counter()
    solved_ids: dict[str, list[int]] = {}

    def _run_pass(subset: Sequence[lv3.LatentV3Task], *, temp: float, pass_seed: int) -> None:
        for start in range(0, len(subset), batch_size):
            chunk = list(subset[start : start + batch_size])
            id_lists = [
                tok.encode(_fmt_chat_v3(tok, lv3.PATCHER_SYSTEM_PROMPT, t.format_oracle_prompt()), add_special_tokens=False)
                for t in chunk
            ]
            pref_lists = [x[:-1] for x in id_lists]
            last_toks = torch.tensor([[x[-1]] for x in id_lists], dtype=torch.long, device="cuda")
            pc, p_mask = lv1e._prefill_unpadded_and_stack(model, pref_lists)
            seqs, txts, truncs, _, _ = lv1e._decode_batch_from_cache(
                model, tok, pc, p_mask, last_toks,
                max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS, temperature=temp, seed=pass_seed + start * 31,
            )
            for task, g_ids, txt, tr in zip(chunk, seqs, txts, truncs):
                if tr or len(g_ids) < 4:
                    continue
                v = verify_noble_ssa(
                    bn.extract_noble_ssa_function(txt), task.case.spec_fn,
                    expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs,
                )
                if v.ok:
                    solved_ids[task.task_id] = list(g_ids)

    _run_pass(train_tasks, temp=0.0, pass_seed=seed)
    for r_idx in range(extra_rollouts):
        still = [t for t in train_tasks if t.task_id not in solved_ids]
        if not still:
            break
        _run_pass(still, temp=0.7, pass_seed=seed + (r_idx + 1) * 997)

    print(
        f"[latent_v3_engine] Harvested {len(solved_ids)}/{len(train_tasks)} DEV self-solved targets (teacher_calls=0) in {time.perf_counter() - t0:.1f}s",
        file=sys.stderr, flush=True,
    )
    return solved_ids


def _eval_arm_v3(
    model: Any,
    tok: Any,
    tasks: Sequence[lv3.LatentV3Task],
    scout_cache: Mapping[str, Mapping[str, Any]],
    *,
    arm: str,
    codec: Any | None,
    manifold: Mapping[str, Any] | None,
    lora_wrappers: Sequence[ReceiverLoRALinear],
    alpha: float,
    filler_tokens: int,
    filler_ids_full: torch.Tensor,
    cf_map: Mapping[str, str] | None,
    model_digest: str,
    seed: int = 20261205,
    batch_size: int = lv1e.EVAL_BATCH_SIZE,
    capture_ssm_sample: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Evaluate one arm with spherical norm-matched SSM blending and fair shared Receiver LoRA."""
    t0 = time.perf_counter()
    f_slice = filler_ids_full[:, :filler_tokens] if filler_tokens > 0 else None
    per_task_ok: dict[str, bool] = {}
    trunc_n = 0
    think_hits = 0
    total_toks = 0
    ssm_sample: dict[str, Any] | None = None

    use_lora = arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "p_theta_zero", "scout_prefill_only")

    with receiver_lora_enabled(lora_wrappers, use_lora):
        for start in range(0, len(tasks), batch_size):
            chunk = list(tasks[start : start + batch_size])
            b = len(chunk)
            splits = [
                _split_patcher_prompt_v3(
                    tok, t,
                    nwsp_frame_text=(scout_cache[t.task_id]["nwsp_frame_text"] if arm == "equal_bandwidth_text" else None),
                )
                for t in chunk
            ]
            pref_lists = [tok.encode(pr, add_special_tokens=False) for pr, _ in splits]
            suff_base = torch.tensor([tok.encode(splits[0][1], add_special_tokens=False)], dtype=torch.long, device="cuda")
            suff_single = torch.cat([f_slice, suff_base], dim=1) if f_slice is not None else suff_base
            suff_batch = suff_single.repeat(b, 1)

            # Prefill Patcher prompt with LoRA OFF so `S_own` is identical across all arms
            with receiver_lora_enabled(lora_wrappers, False):
                p_cache, p_mask = lv1e._prefill_unpadded_and_stack(model, pref_lists)

            own_states = {l: p_cache.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            conv_before_0 = hashlib.sha256(
                b"".join(p_cache.layers[l].conv_states[0][0:1].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for l in lc.NEMOTRON_MAMBA2_LAYERS)
            ).hexdigest()

            eff_alpha = 0.0
            inj_states: dict[int, torch.Tensor] | None = None
            wire_bytes_0 = 0
            sender_ep_0 = chunk[0].task_id
            sender_fam_0 = chunk[0].family

            if use_lora:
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
                inj_matched_map, mixed_map = _apply_spherical_norm_blend_batch(p_cache, alpha=eff_alpha, injected_by_layer=inj_states)
            else:
                inj_matched_map, mixed_map = own_states, own_states

            conv_after_0 = hashlib.sha256(
                b"".join(p_cache.layers[l].conv_states[0][0:1].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for l in lc.NEMOTRON_MAMBA2_LAYERS)
            ).hexdigest()

            if capture_ssm_sample and start == 0 and arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "blend_with_zeros", "none"):
                snd_0 = {l: inj_matched_map[l][0:1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
                rcv_0 = {l: own_states[l][0:1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
                mix_0 = {l: mixed_map[l][0:1] for l in lc.NEMOTRON_MAMBA2_LAYERS}
                ssm_sample = {
                    "arm": arm,
                    "alpha": eff_alpha,
                    "wire_bytes": wire_bytes_0,
                    "sender_snapshot": lc.build_inference_lab_snapshot_payload(
                        snapshot_id=f"snd-{arm}-f{filler_tokens}", episode_id=sender_ep_0, family_id=sender_fam_0,
                        model_digest=model_digest, states_by_layer=snd_0,
                        conv_state_sha256=scout_cache[sender_ep_0]["scout_conv_sha256"],
                        filler_tokens=filler_tokens, filler_corpus_sha256=lv3.LV3_FILLER_CORPUS_SHA256,
                    ),
                    "receiver_snapshot": lc.build_inference_lab_snapshot_payload(
                        snapshot_id=f"rcv-{arm}-f{filler_tokens}", episode_id=chunk[0].task_id, family_id=chunk[0].family,
                        model_digest=model_digest, states_by_layer=rcv_0, conv_state_sha256=conv_before_0,
                        filler_tokens=filler_tokens, filler_corpus_sha256=lv3.LV3_FILLER_CORPUS_SHA256,
                    ),
                    "injected_snapshot": lc.build_inference_lab_snapshot_payload(
                        snapshot_id=f"inj-{arm}-f{filler_tokens}", episode_id=chunk[0].task_id, family_id=chunk[0].family,
                        model_digest=model_digest, states_by_layer=mix_0, conv_state_sha256=conv_after_0,
                        filler_tokens=filler_tokens, filler_corpus_sha256=lv3.LV3_FILLER_CORPUS_SHA256,
                    ),
                }

            seqs, txts, truncs, thinks, _ = lv1e._decode_batch_from_cache(
                model, tok, p_cache, p_mask, suff_batch, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS, temperature=0.0, seed=seed + start
            )
            for task, g_ids, txt, tr, th in zip(chunk, seqs, txts, truncs, thinks):
                v = verify_noble_ssa(
                    bn.extract_noble_ssa_function(txt), task.case.spec_fn,
                    expected_params=task.num_params, public_vectors=task.pub_vecs, hidden_vectors=task.hid_vecs,
                )
                per_task_ok[task.task_id] = bool(v.ok)
                trunc_n += int(tr)
                think_hits += int(th)
                total_toks += len(g_ids)

    n = len(tasks)
    passed = sum(1 for ok in per_task_ok.values() if ok)
    return {
        "arm": arm,
        "alpha": float(alpha),
        "filler_tokens": int(filler_tokens),
        "receiver_lora_enabled": use_lora,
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
    }, ssm_sample


def _train_coadapted_contrastive_v3(
    model: Any,
    tok: Any,
    train_tasks: Sequence[lv3.LatentV3Task],
    self_solved: Mapping[str, list[int]],
    scout_train: Mapping[str, Mapping[str, Any]],
    manifold: Mapping[str, Any],
    lora_wrappers: Sequence[ReceiverLoRALinear],
    *,
    alpha: float = 0.20,
    max_steps: int = 120,
    lr: float = 2.5e-4,
    cf_lambda: float = 0.25,
    cf_margin_nats: float = 4.0,
    lora_l2: float = 1e-2,
    seed: int = 20261205,
    t_deadline_start: float,
    max_gpu_seconds: float,
) -> tuple[Any, dict[str, Any]]:
    """Co-train `shared_cross_layer_manifold` + upper Mamba-2 Receiver LoRA with sequence-level log-odds margin."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    codec = lc.build_ssm_codec("shared_cross_layer_manifold").to("cuda")
    codec.train()
    codec_params = sum(p.numel() for p in codec.parameters())
    lora_params = sum(p.numel() for w in lora_wrappers for p in (w.lora_a, w.lora_b))
    trainable = list(codec.parameters()) + [p for w in lora_wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1e-4)

    solved_tasks = [t for t in train_tasks if t.task_id in self_solved]
    if len(solved_tasks) < 16:
        raise RuntimeError(f"E_INSUFFICIENT_DEV_SELF_SOLVED: only {len(solved_tasks)} self-solved DEV tasks")
    cf_train = lv3.build_hidden_cfg_disjoint_cf_derangement(train_tasks, seed=int(seed) + 77)

    updates = 0
    pos_hist: list[float] = []
    cf_hist: list[float] = []
    margin_nats_hist: list[float] = []
    cf_active_steps = 0

    for epoch in range(8):
        order = list(range(len(solved_tasks)))
        g_perm = torch.Generator().manual_seed(int(seed) + epoch * 313)
        perm_idx = torch.randperm(len(order), generator=g_perm).tolist()
        for idx in perm_idx:
            if updates >= max_steps or (time.perf_counter() - t_deadline_start) >= max_gpu_seconds:
                break
            task = solved_tasks[idx]
            comp_ids = self_solved[task.task_id]
            if len(comp_ids) < 3:
                continue
            pref_txt, suff_txt = _split_patcher_prompt_v3(tok, task)
            p_ids = torch.tensor([tok.encode(pref_txt, add_special_tokens=False)], dtype=torch.long, device="cuda")
            s_ids = torch.tensor([tok.encode(suff_txt, add_special_tokens=False)], dtype=torch.long, device="cuda")
            p_mask = torch.ones_like(p_ids)
            comp_t = torch.tensor([comp_ids], dtype=torch.long, device="cuda")
            seq_in = torch.cat([s_ids, comp_t[:, :-1]], dim=1)
            full_mask = torch.ones((1, p_ids.shape[1] + seq_in.shape[1]), dtype=torch.long, device="cuda")
            suff_len = s_ids.shape[1]

            p_cache_base = DynamicCache(config=model.config)
            with receiver_lora_enabled(lora_wrappers, False), torch.no_grad():
                model(
                    input_ids=p_ids, attention_mask=p_mask,
                    position_ids=lv1e._pos_ids_from_mask(p_mask, p_ids.shape[1]),
                    past_key_values=p_cache_base, use_cache=True,
                )
                own_states = {l: p_cache_base.layers[l].recurrent_states[0].detach().clone() for l in lc.NEMOTRON_MAMBA2_LAYERS}

            s_pos = scout_train[task.task_id]["scout_coords"].to("cuda")
            s_cf = scout_train[cf_train[task.task_id]]["scout_coords"].to("cuda")

            opt.zero_grad(set_to_none=True)

            with receiver_lora_enabled(lora_wrappers, True):
                pred_pos, _ = codec(s_pos, manifold)
                tr_pos = lv1e._clone_cache_detached(model, p_cache_base)
                for l in lc.NEMOTRON_MAMBA2_LAYERS:
                    _, mix_m = lc.spherical_norm_matched_blend_torch(own_states[l], pred_pos[l], alpha=alpha)
                    tr_pos.layers[l].recurrent_states[0] = mix_m.to(own_states[l].dtype)
                out_pos = model(
                    input_ids=seq_in, attention_mask=full_mask,
                    position_ids=lv1e._pos_ids_from_mask(full_mask, seq_in.shape[1]),
                    past_key_values=tr_pos, use_cache=True,
                )
                lp_pos = F.log_softmax(out_pos.logits[:, suff_len - 1 :, :].float(), dim=-1)
                tok_nll_pos = -lp_pos.gather(dim=-1, index=comp_t.unsqueeze(-1)).squeeze(-1)
                nll_pos_mean = tok_nll_pos.mean()
                nll_pos_sum = tok_nll_pos.sum()
                nll_pos_val = float(nll_pos_mean.detach().item())
                nll_pos_sum_val = float(nll_pos_sum.detach().item())

                with torch.no_grad():
                    pred_cf_ng, _ = codec(s_cf, manifold)
                    tr_cf_ng = lv1e._clone_cache_detached(model, p_cache_base)
                    for l in lc.NEMOTRON_MAMBA2_LAYERS:
                        _, mix_c = lc.spherical_norm_matched_blend_torch(own_states[l], pred_cf_ng[l], alpha=alpha)
                        tr_cf_ng.layers[l].recurrent_states[0] = mix_c.to(own_states[l].dtype)
                    out_cf_ng = model(
                        input_ids=seq_in, attention_mask=full_mask,
                        position_ids=lv1e._pos_ids_from_mask(full_mask, seq_in.shape[1]),
                        past_key_values=tr_cf_ng, use_cache=True,
                    )
                    lp_cf_ng = F.log_softmax(out_cf_ng.logits[:, suff_len - 1 :, :].float(), dim=-1)
                    tok_nll_cf_ng = -lp_cf_ng.gather(dim=-1, index=comp_t.unsqueeze(-1)).squeeze(-1)
                    nll_cf_val = float(tok_nll_cf_ng.mean().item())
                    nll_cf_sum_val = float(tok_nll_cf_ng.sum().item())
                    del pred_cf_ng, tr_cf_ng, out_cf_ng, lp_cf_ng, tok_nll_cf_ng

                delta_nats = nll_cf_sum_val - nll_pos_sum_val
                margin_violated = delta_nats < float(cf_margin_nats)
                reg = sum(((w.lora_b @ w.lora_a) * w.scale).pow(2).sum() for w in lora_wrappers) * float(lora_l2)
                loss_pos_total = nll_pos_mean + (float(cf_lambda) * nll_pos_sum if margin_violated else 0.0) + reg
                if torch.isfinite(loss_pos_total):
                    loss_pos_total.backward()
                del pred_pos, tr_pos, out_pos, lp_pos, tok_nll_pos, nll_pos_mean, nll_pos_sum, loss_pos_total

                # Push sequence-level `nll_cf_sum` up when margin is violated (clamped cleanly for stability)
                if margin_violated and nll_cf_val < 6.0:
                    cf_active_steps += 1
                    pred_cf, _ = codec(s_cf, manifold)
                    tr_cf = lv1e._clone_cache_detached(model, p_cache_base)
                    for l in lc.NEMOTRON_MAMBA2_LAYERS:
                        _, mix_c = lc.spherical_norm_matched_blend_torch(own_states[l], pred_cf[l], alpha=alpha)
                        tr_cf.layers[l].recurrent_states[0] = mix_c.to(own_states[l].dtype)
                    out_cf = model(
                        input_ids=seq_in, attention_mask=full_mask,
                        position_ids=lv1e._pos_ids_from_mask(full_mask, seq_in.shape[1]),
                        past_key_values=tr_cf, use_cache=True,
                    )
                    lp_cf = F.log_softmax(out_cf.logits[:, suff_len - 1 :, :].float(), dim=-1)
                    nll_cf_sum = (-lp_cf.gather(dim=-1, index=comp_t.unsqueeze(-1)).squeeze(-1)).sum()
                    loss_cf_push = -float(cf_lambda) * nll_cf_sum
                    if torch.isfinite(loss_cf_push):
                        loss_cf_push.backward()
                    del pred_cf, tr_cf, out_cf, lp_cf, nll_cf_sum, loss_cf_push

            frac = float(updates) / max(1.0, float(max_steps))
            lr_now = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            updates += 1
            pos_hist.append(round(nll_pos_val, 4))
            cf_hist.append(round(nll_cf_val, 4))
            margin_nats_hist.append(round(delta_nats, 3))
            if updates == 1 or updates % 10 == 0 or updates == max_steps:
                print(
                    f"[latent_v3_engine] step {updates}/{max_steps} nll_pos={nll_pos_val:.3f} "
                    f"nll_cf={nll_cf_val:.3f} delta_nats={delta_nats:+.2f} "
                    f"lora_frob={receiver_lora_frob_norm(lora_wrappers):.3f} elapsed={time.perf_counter() - t0:.1f}s",
                    file=sys.stderr, flush=True,
                )
        if updates >= max_steps or (time.perf_counter() - t_deadline_start) >= max_gpu_seconds:
            break

    return codec, {
        "arch": "shared_cross_layer_manifold+receiver_lora_r8_in_out",
        "codec_params": codec_params,
        "receiver_lora_params": lora_params,
        "total_trainable_params": codec_params + lora_params,
        "receiver_lora_layers": list(RECEIVER_LORA_LAYERS),
        "receiver_lora_targets": list(RECEIVER_LORA_TARGETS),
        "self_solved_dev_count": len(solved_tasks),
        "optimizer_updates": updates,
        "cf_margin_active_steps": cf_active_steps,
        "final_lora_frob_norm": round(receiver_lora_frob_norm(lora_wrappers), 5),
        "nll_pos_history": pos_hist,
        "nll_cf_history": cf_hist,
        "margin_nats_history": margin_nats_hist,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def _eval_oof_36_active_v3(
    model: Any,
    tok: Any,
    anchors_path: Path,
    codec: Any,
    manifold: Mapping[str, Any],
    lora_wrappers: Sequence[ReceiverLoRALinear],
    alpha: float,
    neutral_scout_coords: torch.Tensor,
) -> dict[str, Any]:
    anchors = [json.loads(ln) for ln in anchors_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_ok: dict[str, bool] = {}
    act_ok: dict[str, bool] = {}

    for start in range(0, len(anchors), lv1e.EVAL_BATCH_SIZE):
        chunk = anchors[start : start + lv1e.EVAL_BATCH_SIZE]
        b = len(chunk)
        prs = [tok.apply_chat_template(list(a["messages"]), tokenize=False, add_generation_prompt=True, enable_thinking=False) for a in chunk]
        id_lists = [tok.encode(pr, add_special_tokens=False) for pr in prs]
        pref_lists = [x[:-1] for x in id_lists]
        last_toks = torch.tensor([[x[-1]] for x in id_lists], dtype=torch.long, device="cuda")

        with receiver_lora_enabled(lora_wrappers, False):
            pc0, p_mask = lv1e._prefill_unpadded_and_stack(model, pref_lists)
            _, txts0, _, _, _ = lv1e._decode_batch_from_cache(model, tok, pc0, p_mask, last_toks, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS)
        for a, txt0 in zip(chunk, txts0):
            base_ok[str(a["id"])] = bool(bn.grade_oof_anchor_response(a, txt0))

        with receiver_lora_enabled(lora_wrappers, False):
            pc1, p_mask1 = lv1e._prefill_unpadded_and_stack(model, pref_lists)
        with torch.no_grad():
            inj, _ = codec(neutral_scout_coords.repeat(b, 1, 1).to("cuda"), manifold)
        _apply_spherical_norm_blend_batch(pc1, alpha=alpha, injected_by_layer=inj)
        with receiver_lora_enabled(lora_wrappers, True):
            _, txts1, _, _, _ = lv1e._decode_batch_from_cache(model, tok, pc1, p_mask1, last_toks, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS)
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


def run_dev_train_guard_v3(cfg: Mapping[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    model_dir = str(cfg["model_dir"])
    model_digest = str(cfg["model_digest"])
    work_dir = Path(cfg["work_dir"])
    alpha = float(cfg.get("alpha", 0.20))
    lora_rank = int(cfg.get("lora_rank", RECEIVER_LORA_RANK))
    max_gpu_s = float(cfg.get("max_gpu_seconds", 6400.0))

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lora_wrappers = attach_receiver_lora(model, rank=lora_rank, alpha=float(lora_rank))

    train_tasks = lv3.build_dev_latent_train(128)
    guard_tasks = lv3.build_dev_latent_guard(48)
    filler_ids_full = tok(lv3.LV3_FILLER_CORPUS_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[:, :128].to("cuda")
    cf_guard = lv3.build_hidden_cfg_disjoint_cf_derangement(guard_tasks, seed=int(cfg["seed"]) + 11)

    # 1. Batch-jitter parity observations with explicit `"batch_size"`
    jitter_obs = _run_batch_jitter_observations_v3(model, tok, guard_tasks[:8])

    ckpt_path = work_dir / "best_latent_v3.pt"
    if ckpt_path.exists() and bool(cfg.get("resume_if_ckpt_exists", False)):
        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        alpha = float(ckpt["alpha"])
        manifold = ckpt["manifold"]
        load_receiver_lora_state_dict(lora_wrappers, ckpt["receiver_lora_state_dict"])
        codec = lc.build_ssm_codec("shared_cross_layer_manifold").to("cuda")
        codec.load_state_dict(ckpt["codec_state_dict"])
        codec.eval()
        scout_guard, _ = _run_scout_pass_v3(model, tok, guard_tasks, manifold=manifold, keep_raw_states_cpu=False)
        none_guard, ssm_none = _eval_arm_v3(
            model, tok, guard_tasks, scout_guard, arm="none", codec=None, manifold=None,
            lora_wrappers=lora_wrappers, alpha=0.0, filler_tokens=0, filler_ids_full=filler_ids_full,
            cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
        )
        train_rep = {"resumed_from_saved_ckpt": True, "final_lora_frob_norm": round(receiver_lora_frob_norm(lora_wrappers), 5)}
    else:
        # 2. Cached Scout pass on DEV_LATENT_TRAIN (128) -> fit DEV-ONLY PCA manifold
        scout_train, dev_raw_states = _run_scout_pass_v3(model, tok, train_tasks, manifold=None, keep_raw_states_cpu=True)
        manifold = lc.fit_dev_manifold_basis(dev_raw_states, k_basis=lc.MANIFOLD_K)
        lv1e._attach_manifold_coords_from_cpu(scout_train, manifold)
        del dev_raw_states

        # 3. Cached Scout pass on DEV_LATENT_GUARD (48)
        scout_guard, _ = _run_scout_pass_v3(model, tok, guard_tasks, manifold=manifold, keep_raw_states_cpu=False)

        # 4. Harvest DEV-only self-solved trajectories from untouched `G0*` (`teacher_calls = 0`)
        self_solved = _harvest_dev_self_solved_v3(model, tok, train_tasks, seed=int(cfg["seed"]))

        # 5. Baseline blind Patcher `none` on DEV_LATENT_GUARD (48) — must be <= 25% by partial observability!
        none_guard, ssm_none = _eval_arm_v3(
            model, tok, guard_tasks, scout_guard, arm="none", codec=None, manifold=None,
            lora_wrappers=lora_wrappers, alpha=0.0, filler_tokens=0, filler_ids_full=filler_ids_full,
            cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
        )
        if none_guard["pass_rate"] > 0.25:
            raise RuntimeError(f"E_BLIND_PATCHER_LEAK: G0* blind DEV_GUARD none pass_rate={none_guard['pass_rate']} > 0.25")

        # 6. Jointly train codec + upper Mamba-2 Receiver LoRA with sequence-level log-odds margin
        codec, train_rep = _train_coadapted_contrastive_v3(
            model, tok, train_tasks, self_solved, scout_train, manifold, lora_wrappers,
            alpha=alpha, max_steps=int(cfg.get("max_steps", 120)), lr=float(cfg.get("lr", 2.5e-4)),
            cf_lambda=float(cfg.get("cf_lambda", 0.25)), cf_margin_nats=float(cfg.get("cf_margin_nats", 4.0)),
            seed=int(cfg["seed"]), t_deadline_start=t_start, max_gpu_seconds=max_gpu_s - 2000.0,
        )
        codec.eval()
        torch.save(
            {
                "arch": "shared_cross_layer_manifold+receiver_lora_r8_in_out",
                "lora_rank": lora_rank,
                "lora_targets": list(RECEIVER_LORA_TARGETS),
                "alpha": alpha,
                "codec_state_dict": codec.state_dict(),
                "receiver_lora_state_dict": receiver_lora_state_dict(lora_wrappers),
                "manifold": manifold,
            },
            ckpt_path,
        )

    # 7. Full 7-arm diagnostic matrix on DEV_LATENT_GUARD (48)
    act_r, ssm_a = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="active_transfer", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=cf_guard, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
    )
    cf_r, ssm_cf = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="counterfactual_swap", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=cf_guard, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
    )
    zeros_r, ssm_z = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="blend_with_zeros", codec=None, manifold=None,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
    )
    placebo_r, ssm_p = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="placebo_norm_matched", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]), capture_ssm_sample=True,
    )
    text_r, _ = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="equal_bandwidth_text", codec=None, manifold=None,
        lora_wrappers=lora_wrappers, alpha=0.0, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    pzero_r, _ = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="p_theta_zero", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    pref_r, _ = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="scout_prefill_only", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=None, model_digest=model_digest, seed=int(cfg["seed"]),
    )

    # 8. A/A noise floor on DEV_LATENT_GUARD
    act_r2, _ = _eval_arm_v3(
        model, tok, guard_tasks, scout_guard, arm="active_transfer", codec=codec, manifold=manifold,
        lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=0, filler_ids_full=filler_ids_full,
        cf_map=cf_guard, model_digest=model_digest, seed=int(cfg["seed"]),
    )
    aa_disc = sum(1 for t in guard_tasks if act_r["per_task_ok"][t.task_id] != act_r2["per_task_ok"][t.task_id])

    # 9. OOF_36 retention check under active Receiver LoRA + neutral injection
    neutral_coords = torch.zeros((1, lc.NUM_MAMBA_LAYERS, lc.MANIFOLD_K), dtype=torch.float32)
    oof_res = _eval_oof_36_active_v3(
        model, tok, Path(cfg["anchors_path"]), codec, manifold, lora_wrappers, alpha, neutral_coords
    )

    ssm_samples = {
        k: v for k, v in (
            ("none", ssm_none),
            ("active_transfer", ssm_a),
            ("counterfactual_swap", ssm_cf),
            ("blend_with_zeros", ssm_z),
            ("placebo_norm_matched", ssm_p),
        ) if v is not None
    }

    return {
        "mode": "dev-train-guard-v3",
        "model_digest": model_digest,
        "alpha": alpha,
        "manifold_summary": {
            "k_basis": int(manifold["k_basis"]),
            "n_dev_samples": int(manifold["n_dev_samples"]),
            "mean_var_explained": float(manifold["mean_var_explained"]),
        },
        "batch_jitter_observations": jitter_obs,
        "train_report": train_rep,
        "guard_diagnostics": {
            "none": none_guard,
            "active_transfer": act_r,
            "counterfactual_swap": cf_r,
            "blend_with_zeros": zeros_r,
            "placebo_norm_matched": placebo_r,
            "equal_bandwidth_text": text_r,
            "p_theta_zero": pzero_r,
            "scout_prefill_only": pref_r,
            "aa_noise_floor": {"n_tasks": len(guard_tasks), "discordant_pairs": aa_disc},
        },
        "oof_36_active": oof_res,
        "ssm_contract_samples": ssm_samples,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def run_eval_confirm_v3(cfg: Mapping[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    model_dir = str(cfg["model_dir"])
    model_digest = str(cfg["model_digest"])
    ckpt = torch.load(Path(cfg["ckpt_path"]), map_location="cuda", weights_only=False)
    alpha = float(ckpt["alpha"])
    lora_rank = int(ckpt.get("lora_rank", RECEIVER_LORA_RANK))
    lora_targets = tuple(ckpt.get("lora_targets", RECEIVER_LORA_TARGETS))
    manifold = ckpt["manifold"]

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lora_wrappers = attach_receiver_lora(model, targets=lora_targets, rank=lora_rank, alpha=float(lora_rank))
    load_receiver_lora_state_dict(lora_wrappers, ckpt["receiver_lora_state_dict"])

    codec = lc.build_ssm_codec("shared_cross_layer_manifold").to("cuda")
    codec.load_state_dict(ckpt["codec_state_dict"])
    codec.eval()

    eval_tasks = lv3.build_eval_latent_96(96)
    filler_ids_full = tok(lv3.LV3_FILLER_CORPUS_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[:, :128].to("cuda")
    cf_eval = lv3.build_hidden_cfg_disjoint_cf_derangement(eval_tasks, seed=int(cfg["seed"]) + 99)
    scout_eval, _ = _run_scout_pass_v3(model, tok, eval_tasks, manifold=manifold, keep_raw_states_cpu=False)

    f0_arms: dict[str, Any] = {}
    ssm_samples: dict[str, Any] = {}
    for arm in ("none", "active_transfer", "placebo_norm_matched", "counterfactual_swap", "equal_bandwidth_text", "blend_with_zeros", "p_theta_zero", "scout_prefill_only"):
        res, samp = _eval_arm_v3(
            model, tok, eval_tasks, scout_eval, arm=arm,
            codec=(codec if arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "p_theta_zero", "scout_prefill_only") else None),
            manifold=(manifold if arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap", "p_theta_zero", "scout_prefill_only") else None),
            lora_wrappers=lora_wrappers, alpha=(alpha if arm not in ("none", "equal_bandwidth_text") else 0.0),
            filler_tokens=0, filler_ids_full=filler_ids_full, cf_map=cf_eval, model_digest=model_digest,
            seed=int(cfg["seed"]), capture_ssm_sample=True,
        )
        f0_arms[arm] = res
        if samp is not None:
            ssm_samples[f"f0_{arm}"] = samp

    filler_arms: dict[str, dict[str, Any]] = {}
    for f_tok in (32, 128):
        fk = f"f{f_tok}"
        filler_arms[fk] = {}
        for arm in ("active_transfer", "placebo_norm_matched", "counterfactual_swap"):
            res, samp = _eval_arm_v3(
                model, tok, eval_tasks, scout_eval, arm=arm, codec=codec, manifold=manifold,
                lora_wrappers=lora_wrappers, alpha=alpha, filler_tokens=f_tok, filler_ids_full=filler_ids_full,
                cf_map=cf_eval, model_digest=model_digest, seed=int(cfg["seed"]) + f_tok, capture_ssm_sample=True,
            )
            filler_arms[fk][arm] = res
            if samp is not None:
                ssm_samples[f"{fk}_{arm}"] = samp

    neutral_coords = torch.zeros((1, lc.NUM_MAMBA_LAYERS, lc.MANIFOLD_K), dtype=torch.float32)
    oof_res = _eval_oof_36_active_v3(
        model, tok, Path(cfg["anchors_path"]), codec, manifold, lora_wrappers, alpha, neutral_coords
    )

    return {
        "mode": "eval-confirm-v3",
        "model_digest": model_digest,
        "alpha": alpha,
        "f0_arms": f0_arms,
        "filler_arms": filler_arms,
        "oof_36_active": oof_res,
        "ssm_contract_samples": ssm_samples,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def run_lockbox_eval_v3(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Run blind single-use external `environment-lab` lockbox evaluation (`expected == {}`)."""
    t_start = time.perf_counter()
    model_dir = str(cfg["model_dir"])
    ckpt = torch.load(Path(cfg["ckpt_path"]), map_location="cuda", weights_only=False)
    alpha = float(ckpt["alpha"])
    lora_rank = int(ckpt.get("lora_rank", RECEIVER_LORA_RANK))
    lora_targets = tuple(ckpt.get("lora_targets", RECEIVER_LORA_TARGETS))
    manifold = ckpt["manifold"]

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", max_memory={0: "80GiB", "cpu": "24GiB"},
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lora_wrappers = attach_receiver_lora(model, targets=lora_targets, rank=lora_rank, alpha=float(lora_rank))
    load_receiver_lora_state_dict(lora_wrappers, ckpt["receiver_lora_state_dict"])

    codec = lc.build_ssm_codec("shared_cross_layer_manifold").to("cuda")
    codec.load_state_dict(ckpt["codec_state_dict"])
    codec.eval()

    pub_bundle = json.loads(Path(cfg["public_tasks_path"]).read_text(encoding="utf-8"))
    pub_tasks = list(pub_bundle.get("tasks", []))
    for t in pub_tasks:
        if t.get("expected", {}) != {}:
            raise RuntimeError(f"E_LOCKBOX_LEAK: public lockbox task {t.get('task_id')!r} has non-empty expected field")
    tids = [str(t["task_id"]) for t in pub_tasks]
    # Cyclic derangement across blind lockbox tasks (zero family labels leaked!)
    cf_ids = {tids[i]: tids[(i + 1) % len(tids)] for i in range(len(tids))} if len(tids) >= 2 else {}

    # Scout pass over blind public tasks (prefer explicit `scout_prompt` if exposed by lockbox)
    scout_coords: dict[str, torch.Tensor] = {}
    for start in range(0, len(pub_tasks), lv1e.EVAL_BATCH_SIZE):
        chunk = pub_tasks[start : start + lv1e.EVAL_BATCH_SIZE]
        id_lists = [
            tok.encode(_fmt_chat_v3(tok, lv3.SCOUT_SYSTEM_PROMPT, str(t.get("scout_prompt") or t["prompt"])), add_special_tokens=False)
            for t in chunk
        ]
        sc, _, _ = lv1e._prefill_unpadded_and_stack_with_logits(model, id_lists)
        with torch.no_grad():
            st_b = {l: sc.layers[l].recurrent_states[0].detach() for l in lc.NEMOTRON_MAMBA2_LAYERS}
            coords_b = lc.project_states_to_manifold_coords(st_b, manifold).cpu()
            for i, t in enumerate(chunk):
                scout_coords[str(t["task_id"])] = coords_b[i : i + 1].clone()

    def _decode_blind_arm(arm_name: str) -> list[dict[str, Any]]:
        out_resp: list[dict[str, Any]] = []
        use_lora = arm_name in ("active_transfer", "counterfactual_swap")
        with receiver_lora_enabled(lora_wrappers, use_lora):
            for start in range(0, len(pub_tasks), lv1e.EVAL_BATCH_SIZE):
                chunk = pub_tasks[start : start + lv1e.EVAL_BATCH_SIZE]
                id_lists = [
                    tok.encode(_fmt_chat_v3(tok, lv3.PATCHER_SYSTEM_PROMPT, str(t.get("patcher_prompt") or t["prompt"])), add_special_tokens=False)
                    for t in chunk
                ]
                pref_lists = [x[:-1] for x in id_lists]
                last_toks = torch.tensor([[x[-1]] for x in id_lists], dtype=torch.long, device="cuda")
                with receiver_lora_enabled(lora_wrappers, False):
                    pc, p_mask = lv1e._prefill_unpadded_and_stack(model, pref_lists)
                if use_lora:
                    src_ids = [cf_ids[str(t["task_id"])] if arm_name == "counterfactual_swap" else str(t["task_id"]) for t in chunk]
                    s_c = torch.cat([scout_coords[sid] for sid in src_ids], dim=0).to("cuda")
                    with torch.no_grad():
                        inj, _ = codec(s_c, manifold)
                    _apply_spherical_norm_blend_batch(pc, alpha=alpha, injected_by_layer=inj)
                _, txts, _, _, _ = lv1e._decode_batch_from_cache(
                    model, tok, pc, p_mask, last_toks, max_new_tokens=lv3.LV3_UNIFIED_MAX_TOKENS, temperature=0.0
                )
                for t, txt in zip(chunk, txts):
                    out_resp.append({
                        "task_id": str(t["task_id"]),
                        "ssa_source": bn.extract_noble_ssa_function(txt),
                        "claimed_pass": False,
                    })
        return out_resp

    return {
        "mode": "lockbox-eval-v3",
        "n_tasks": len(pub_tasks),
        "none_responses": _decode_blind_arm("none"),
        "counterfactual_swap_responses": _decode_blind_arm("counterfactual_swap"),
        "active_transfer_responses": _decode_blind_arm("active_transfer"),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nemotron-Latent-v3 GPU Engine")
    ap.add_argument("--mode", required=True, choices=["dev-train-guard", "eval-confirm", "lockbox-eval"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    cfg = json.loads(Path(ns.config).read_text(encoding="utf-8"))
    if ns.mode == "dev-train-guard":
        res = run_dev_train_guard_v3(cfg)
    elif ns.mode == "eval-confirm":
        res = run_eval_confirm_v3(cfg)
    else:
        res = run_lockbox_eval_v3(cfg)
    out_p = Path(ns.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
