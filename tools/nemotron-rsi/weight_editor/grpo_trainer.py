"""Surgical GPU On-Policy & Decoupled-IS GRPO / RLVR Trainer + P_null/WiSE-FT Compiler.

Implements pure binary-verifier Group Relative Policy Optimization (GRPO / RLVR)
over `SurgicalLoRALinear` adapters on `Nemotron-3.5-Lightning-30B-A3B-BF16`
with ZERO extra VRAM for reference log-probs (`lora_enabled = False / True`),
incorporating all Stage-0 adversarial audit fixes (`p4-rev-claude` `#533`):
  - Exact sampled-token IDs (`sampled_token_ids`) with zero re-tokenization skew (M6).
  - Decoupled PPO/GRPO with truncated IS weighting (`cap = 2.0`) on `behavior_logprobs`
    for off-policy `frozen_G0_GRPO` rollouts (M1).
  - Temperature-scaled logprobs `logits / sampling_temperature` matching vLLM (R1).
  - Step-0 on-policy assertion (`max|lp_new - lp_ref| < 1e-3`, `E_GRPO_ON_POLICY_SKEW`)
    in `model.eval()` mode (M6).
  - Unbiased uniform within-group reward permutation placebo (`E[corr] = 0.0`, M2).
  - Group-contiguous batching (`grad_accum = G = 6` = 1 prompt group per step, R2).
  - Shared reference log-probs between arms with identical rollout sequences (`G2` &
    `reward_shuffled_placebo`), fail-fast `len(records) < grad_accum` check (M3),
    and deadline checks during PCA/merge (M4).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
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
    from .clone_manager import apply_shard_edits
    from .edit_plan import EditPlan, validate_edit_plan
    from .lora_trainer import (
        IGNORE_INDEX,
        TrainerError,
        _apply_chat_template_safe,
        _tokenize_anchor_record,
        _tokenize_train_record,
        attach_surgical_lora,
        build_completion_only_labels,
        cosine_lr_multiplier,
        load_jsonl_records,
        verify_plan_inputs,
    )
    from .pnull_wiseft import (
        MergeStats,
        build_pca_basis_from_gram,
        summarize_and_check_budgets,
        wiseft_merge_bf16,
    )
except ImportError:
    from clone_manager import apply_shard_edits  # type: ignore[no-redef]
    from edit_plan import EditPlan, validate_edit_plan  # type: ignore[no-redef]
    from lora_trainer import (  # type: ignore[no-redef]
        IGNORE_INDEX,
        TrainerError,
        _apply_chat_template_safe,
        _tokenize_anchor_record,
        _tokenize_train_record,
        attach_surgical_lora,
        build_completion_only_labels,
        cosine_lr_multiplier,
        load_jsonl_records,
        verify_plan_inputs,
    )
    from pnull_wiseft import (  # type: ignore[no-redef]
        MergeStats,
        build_pca_basis_from_gram,
        summarize_and_check_budgets,
        wiseft_merge_bf16,
    )


@dataclass
class GrpoConfig:
    """Hyperparameters and safety guards for GRPO / RLVR."""

    exact_steps: int = 24
    learning_rate: float = 1.5e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.1
    grad_accum_steps: int = 6
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    is_weight_cap: float = 2.0
    sampling_temperature: float = 1.05
    max_seq_len: int = 2048
    anchor_max_seq_len: int = 512
    max_anchor_samples: int = 72
    seed: int = 42
    max_gpu_seconds: float = 3600.0
    forbid_train_truncation: bool = True


# ---------------------------------------------------------------------------
# Pure-Python GRPO core (100% unit-testable on CPU without PyTorch)
# ---------------------------------------------------------------------------

def compute_group_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-8,
    std_normalize: bool = True,
) -> list[float]:
    """Compute GRPO group-relative advantages: `(r_i - mean) / (std + eps)` or Dr. GRPO `r_i - mean`."""
    n = len(rewards)
    if n == 0:
        raise TrainerError("E_GRPO_EMPTY_GROUP", "Cannot compute GRPO advantages for empty group")
    vals = [float(r) for r in rewards]
    mean = sum(vals) / float(n)
    var = sum((v - mean) ** 2 for v in vals) / float(n)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in vals]
    if not std_normalize:
        return [v - mean for v in vals]
    return [(v - mean) / (std + eps) for v in vals]


def filter_and_attach_grpo_advantages(
    rollout_records: Sequence[Mapping[str, Any]],
    *,
    std_normalize: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exclude `finish_reason == 'length'` rollouts, keep mixed-variance groups, attach exact `advantage`."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    excluded_length = 0
    for rec in rollout_records:
        if str(rec.get("finish_reason") or "").lower() == "length":
            excluded_length += 1
            continue
        gid = str(rec.get("group_id") or rec.get("task_id") or "")
        if not gid:
            raise TrainerError("E_GRPO_MISSING_GROUP_ID", "GRPO rollout record missing group_id/task_id")
        if "reward" not in rec:
            raise TrainerError("E_GRPO_MISSING_REWARD", f"GRPO rollout record {gid} missing binary reward")
        r = float(rec["reward"])
        if r not in (0.0, 1.0):
            raise TrainerError("E_GRPO_NON_BINARY_REWARD", f"Expected binary reward in {{0, 1}}, got {r}")
        groups.setdefault(gid, []).append(rec)

    kept: list[dict[str, Any]] = []
    mixed_groups = 0
    all_pass_groups = 0
    all_fail_groups = 0
    for gid in sorted(groups.keys()):
        g_recs = groups[gid]
        if len(g_recs) < 2:
            continue
        rews = [float(r["reward"]) for r in g_recs]
        s = sum(rews)
        if s == 0.0:
            all_fail_groups += 1
            continue
        if s == float(len(rews)):
            all_pass_groups += 1
            continue
        mixed_groups += 1
        advs = compute_group_advantages(rews, std_normalize=std_normalize)
        for rec, adv in zip(g_recs, advs):
            nr = dict(rec)
            nr["group_id"] = gid
            nr["advantage"] = round(float(adv), 8)
            kept.append(nr)

    stats = {
        "total_groups": len(groups),
        "mixed_variance_groups": mixed_groups,
        "all_pass_groups": all_pass_groups,
        "all_fail_groups": all_fail_groups,
        "excluded_length_rollouts": excluded_length,
        "kept_rollouts": len(kept),
        "positive_rollouts": sum(1 for r in kept if float(r["reward"]) == 1.0),
        "negative_rollouts": sum(1 for r in kept if float(r["reward"]) == 0.0),
        "std_normalize": std_normalize,
    }
    return kept, stats


def build_reward_shuffled_placebo_rollouts(
    mixed_rollouts: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261206,
    min_mixed_groups: int = 4,
    std_normalize: bool = True,
    max_abs_corr: float | None = None,
    max_seed_tries: int = 32,
    provenance: str = "phase4_grpo_uniform_reward_placebo",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build unbiased verdict-blind RLVR placebo via unconditional uniform permutation within each group (M2/M5).

    When `max_abs_corr` is set, deterministically steps `seed + k` (`k = 0..max_seed_tries-1`)
    and selects the first permutation with `|realized_advantage_pearson_corr| <= max_abs_corr`,
    failing closed with `E_PLACEBO_CORR_EXCEEDED` if none qualifies.
    """
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for rec in mixed_rollouts:
        gid = str(rec.get("group_id") or rec.get("task_id") or "")
        by_group.setdefault(gid, []).append(rec)

    mixed_gids = [
        gid for gid in sorted(by_group.keys())
        if sum(float(r["reward"]) for r in by_group[gid]) not in (0.0, float(len(by_group[gid])))
    ]
    if len(mixed_gids) < min_mixed_groups:
        raise TrainerError(
            "E_PLACEBO_NO_VARIANCE",
            f"Reward-shuffled placebo requires >= {min_mixed_groups} mixed groups, got {len(mixed_gids)}",
        )

    def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
        m_n = len(xs)
        mx = sum(xs) / float(m_n)
        my = sum(ys) / float(m_n)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0

    tries = max(1, int(max_seed_tries)) if max_abs_corr is not None else 1
    last_corr = 0.0
    for k_try in range(tries):
        cur_seed = int(seed) + k_try
        rng = random.Random(cur_seed)
        out: list[dict[str, Any]] = []
        orig_all: list[float] = []
        perm_all: list[float] = []
        orig_adv_all: list[float] = []
        perm_adv_all: list[float] = []
        matches = 0

        for gid in mixed_gids:
            g_recs = by_group[gid]
            orig_rews = [float(r["reward"]) for r in g_recs]
            orig_advs = compute_group_advantages(orig_rews, std_normalize=std_normalize)
            perm_rews = list(orig_rews)
            rng.shuffle(perm_rews)
            advs = compute_group_advantages(perm_rews, std_normalize=std_normalize)
            for rec, orig_r, new_r, orig_a, adv in zip(g_recs, orig_rews, perm_rews, orig_advs, advs):
                orig_all.append(orig_r)
                perm_all.append(new_r)
                orig_adv_all.append(orig_a)
                perm_adv_all.append(adv)
                if orig_r == new_r:
                    matches += 1
                nr = dict(rec)
                nr["original_reward"] = orig_r
                nr["reward"] = new_r
                nr["advantage"] = round(float(adv), 8)
                nr["provenance"] = provenance
                out.append(nr)

        n = len(orig_all)
        rew_corr = _pearson(orig_all, perm_all)
        adv_corr = _pearson(orig_adv_all, perm_adv_all)
        last_corr = adv_corr
        if max_abs_corr is None or abs(adv_corr) <= float(max_abs_corr):
            meta = {
                "mixed_groups": len(mixed_gids),
                "total_rollouts": n,
                "reward_matches": matches,
                "reward_match_rate": round(matches / float(n), 6) if n else 0.0,
                "realized_pearson_corr": round(adv_corr, 6),
                "realized_advantage_pearson_corr": round(adv_corr, 6),
                "realized_reward_pearson_corr": round(rew_corr, 6),
                "permutation_seed": cur_seed,
                "seed_tries_used": k_try + 1,
                "std_normalize": std_normalize,
            }
            return out, meta

    raise TrainerError(
        "E_PLACEBO_CORR_EXCEEDED",
        f"Failed to find unbiased placebo permutation with |r_adv| <= {max_abs_corr} in {tries} tries (last={last_corr:.4f})",
    )


def compute_grpo_scalar_surrogate_and_kl(
    logp_new: Sequence[float],
    logp_ref: Sequence[float],
    advantage: float,
    *,
    logp_beh: Sequence[float] | None = None,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    is_weight_cap: float = 2.0,
    dr_grpo_norm_len: float | None = None,
) -> tuple[float, float, float]:
    """Pure-Python reference for on-policy & decoupled-IS clipped GRPO / Dr. GRPO loss + unweighted Schulman KL (M2/M6)."""
    n = len(logp_new)
    if n == 0 or len(logp_ref) != n or (logp_beh is not None and len(logp_beh) != n):
        raise TrainerError("E_GRPO_SHAPE_MISMATCH", "Mismatched token logprob lengths")
    pg_sum = 0.0
    kl_sum = 0.0
    for i in range(n):
        ln, lr = logp_new[i], logp_ref[i]
        w_is = 1.0
        if logp_beh is not None:
            w_is = min(is_weight_cap, math.exp(max(-5.0, min(5.0, lr - logp_beh[i]))))
        ratio = math.exp(max(-5.0, min(5.0, ln - lr)))
        clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
        pg_sum += w_is * (-min(ratio * advantage, clipped * advantage))
        diff = max(-10.0, min(10.0, lr - ln))
        # M6: KL regularizes D_KL(pi_new || pi_ref) uniformly without w_is distortion.
        kl_sum += math.exp(diff) - diff - 1.0
    denom = float(dr_grpo_norm_len) if (dr_grpo_norm_len is not None and dr_grpo_norm_len > 0.0) else float(n)
    pg = pg_sum / denom
    kl = kl_sum / denom
    return pg + kl_beta * kl, pg, kl


def validate_arm_rollout_count(records: Sequence[Mapping[str, Any]], *, grad_accum: int, arm_id: str) -> None:
    """Fail-fast guard preventing empty-arm infinite loops (M3)."""
    if len(records) < grad_accum:
        raise TrainerError(
            "E_GRPO_INSUFFICIENT_ROLLOUTS",
            f"GRPO arm {arm_id} has {len(records)} rollouts < grad_accum={grad_accum}",
        )


# ---------------------------------------------------------------------------
# PyTorch GPU helpers
# ---------------------------------------------------------------------------

def _encode_grpo_record(
    tokenizer: Any,
    rec: Mapping[str, Any],
    max_seq_len: int,
) -> tuple[list[int], list[int], list[float] | None]:
    """Encode GRPO rollout using exact vLLM `sampled_token_ids` when present (zero re-tok skew, M6)."""
    sampled_ids = rec.get("sampled_token_ids")
    beh_lps = rec.get("behavior_logprobs")
    if isinstance(sampled_ids, list) and len(sampled_ids) > 0 and "messages" in rec:
        msgs = list(rec["messages"])
        prompt_msgs = msgs[:-1] if msgs and msgs[-1].get("role") == "assistant" else msgs
        prompt_text = _apply_chat_template_safe(tokenizer, prompt_msgs, add_generation_prompt=True)
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        c_ids = [int(t) for t in sampled_ids]
        # Do NOT append phantom EOS — `c_ids` are the literal sampled token IDs from vLLM!
        inp_ids, lbl_ids = build_completion_only_labels(p_ids, c_ids, max_seq_len, eos_token_id=None)
        beh_list: list[float] | None = None
        if isinstance(beh_lps, list) and len(beh_lps) == len(c_ids):
            n_sup = sum(1 for x in lbl_ids if x != IGNORE_INDEX)
            beh_list = [float(x) for x in beh_lps[:n_sup]]
        return inp_ids, lbl_ids, beh_list

    inp_ids, lbl_ids = _tokenize_train_record(tokenizer, rec, max_seq_len)
    return inp_ids, lbl_ids, None


def _completion_token_logprobs(
    model: Any,
    inp_ids: list[int],
    lbl_ids: list[int],
    device: Any,
    *,
    temperature: float,
    return_t1: bool = False,
) -> tuple[Any, int] | tuple[Any, Any, int]:
    """Return 1D float32 temperature-scaled completion token logprobs (and optional T=1.0 logprobs matching vLLM)."""
    input_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
    label_t = torch.tensor([lbl_ids], dtype=torch.long, device=device)
    out = model(input_ids=input_t, use_cache=False)
    raw_logits = out.logits[:, :-1, :].float()
    shift_labels = label_t[:, 1:]
    mask = shift_labels != IGNORE_INDEX
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        raise TrainerError("E_GRPO_EMPTY_COMPLETION", "GRPO sample has 0 supervised completion tokens")
    safe_labels = shift_labels.clamp(min=0)
    log_probs_t = F.log_softmax(raw_logits / float(temperature), dim=-1)
    tok_logp_t = log_probs_t.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)[mask]
    if return_t1:
        log_probs_1 = F.log_softmax(raw_logits, dim=-1)
        tok_logp_1 = log_probs_1.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)[mask]
        return tok_logp_t, tok_logp_1, n_tok
    return tok_logp_t, n_tok


def _build_shuffled_groups(records: Sequence[Mapping[str, Any]], rng: random.Random) -> list[list[int]]:
    """Return shuffled list of complete prompt groups (R2: whole-group accumulation never splits a group)."""
    by_group: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        gid = str(rec.get("group_id") or rec.get("task_id") or idx)
        by_group.setdefault(gid, []).append(idx)
    gids = sorted(by_group.keys())
    rng.shuffle(gids)
    groups: list[list[int]] = []
    for gid in gids:
        idxs = list(by_group[gid])
        rng.shuffle(idxs)
        groups.append(idxs)
    return groups


def _build_group_contiguous_order(records: Sequence[Mapping[str, Any]], rng: random.Random) -> list[int]:
    """Shuffle prompt groups while keeping rollouts of each group contiguous (R2: 1 group/step)."""
    order: list[int] = []
    for grp in _build_shuffled_groups(records, rng):
        order.extend(grp)
    return order


def _run_grpo_arm_loop(
    *,
    model: Any,
    wrapped: Mapping[str, Any],
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    device: Any,
    exact_steps: int,
    lr: float,
    grad_accum: int,
    clip_eps: float,
    kl_beta: float,
    is_weight_cap: float,
    sampling_temperature: float,
    is_off_policy: bool,
    max_seq_len: int,
    forbid_trunc: bool,
    seed: int,
    t_deadline_start: float,
    max_gpu_seconds: float,
    arm_tag: str,
    ref_logps_cache: dict[str, list[Any]],
    ref_cache_key: str,
    dr_grpo_norm_len: float | None = None,
    whole_group_accum: bool = False,
) -> dict[str, Any]:
    """Run exact GRPO/RLVR updates in `model.eval()` mode with step-0 on-policy assertion (M6)."""
    validate_arm_rollout_count(records, grad_accum=grad_accum, arm_id=arm_tag)
    t_arm = time.perf_counter()
    encoded: list[tuple[list[int], list[int], float, list[float] | None]] = []
    trunc_n = 0
    for rec in records:
        inp_ids, lbl_ids, beh_lps = _encode_grpo_record(tokenizer, rec, max_seq_len)
        if len(inp_ids) >= max_seq_len:
            trunc_n += 1
        if is_off_policy and beh_lps is None:
            raise TrainerError(
                "E_GRPO_MISSING_BEHAVIOR_LOGPROBS",
                f"Off-policy arm {arm_tag} requires exact sampled_token_ids & behavior_logprobs for decoupled IS (M1)",
            )
        encoded.append((inp_ids, lbl_ids, float(rec["advantage"]), beh_lps))
    if forbid_trunc and trunc_n > 0:
        raise TrainerError(
            "E_TRAIN_RECORD_TRUNCATED",
            f"GRPO arm {arm_tag}: {trunc_n}/{len(encoded)} records hit max_seq_len={max_seq_len}",
        )

    # 1. Precompute (or reuse cached!) exact reference logprobs (both T=sampling_temp and T=1.0 matching vLLM).
    model.eval()
    if ref_cache_key in ref_logps_cache:
        ref_logps_cpu = ref_logps_cache[ref_cache_key]
        reused_ref = True
    else:
        for w in wrapped.values():
            w.lora_enabled = False
        ref_logps_cpu = []
        with torch.no_grad():
            for inp_ids, lbl_ids, _, _ in encoded:
                if (time.perf_counter() - t_deadline_start) > max_gpu_seconds:
                    raise TrainerError("E_GPU_CAP_EXCEEDED", f"Exceeded max_gpu_seconds during ref logprobs ({arm_tag})")
                lp_ref_t, lp_ref_t1, _ = _completion_token_logprobs(
                    model, inp_ids, lbl_ids, device, temperature=sampling_temperature, return_t1=True
                )
                ref_logps_cpu.append((lp_ref_t.detach().cpu(), lp_ref_t1.detach().cpu()))
        ref_logps_cache[ref_cache_key] = ref_logps_cpu
        reused_ref = False

    # 2. Fresh deterministic LoRA reset & AdamW setup (stay in eval() mode for bitwise ref/policy parity, M6).
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for w in wrapped.values():
        w.reset_lora_parameters()
        w.lora_enabled = True

    trainable_params = [p for w in wrapped.values() for p in (w.lora_A, w.lora_B) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    warmup_steps = int(round(exact_steps * 0.1))
    min_lr_ratio = 0.1

    model.eval()
    optimizer.zero_grad(set_to_none=True)
    optimizer_updates = 0
    loss_history: list[float] = []
    kl_history: list[float] = []
    accum_loss = 0.0
    accum_kl = 0.0
    accum_count = 0
    step0_max_diff: float | None = None
    is_w_sum = 0.0
    is_w2_sum = 0.0
    is_w_clip_n = 0
    is_w_tok_n = 0
    rng = random.Random(seed)

    while optimizer_updates < exact_steps:
        if whole_group_accum:
            batches = _build_shuffled_groups(records, rng)
        else:
            flat = _build_group_contiguous_order(records, rng)
            batches = [flat[i : i + grad_accum] for i in range(0, len(flat), grad_accum) if len(flat[i : i + grad_accum]) == grad_accum]

        for batch_idxs in batches:
            if optimizer_updates >= exact_steps:
                break
            b_div = float(len(batch_idxs))
            for idx in batch_idxs:
                if (time.perf_counter() - t_deadline_start) > max_gpu_seconds:
                    raise TrainerError("E_GPU_CAP_EXCEEDED", f"Exceeded max_gpu_seconds in GRPO arm {arm_tag}")

                inp_ids, lbl_ids, adv, beh_lps = encoded[idx]
                lp_ref_t_cpu, lp_ref_t1_cpu = ref_logps_cpu[idx]
                lp_ref = lp_ref_t_cpu.to(device=device)
                lp_new, _ = _completion_token_logprobs(
                    model, inp_ids, lbl_ids, device, temperature=sampling_temperature
                )

                # Step-0 on-policy assertion (`lora_B == 0` -> lp_new MUST equal lp_ref within 1e-3, M6!)
                if step0_max_diff is None:
                    step0_max_diff = float((lp_new.detach() - lp_ref).abs().max().item())
                    if step0_max_diff >= 1e-3:
                        raise TrainerError(
                            "E_GRPO_ON_POLICY_SKEW",
                            f"Step-0 max|lp_new - lp_ref|={step0_max_diff:.6f} >= 1e-3 in {arm_tag}",
                        )

                # Decoupled truncated IS weighting using exact matched T=1.0 logprobs (`lp_ref_t1 - lp_beh_t1`, M1/M6!)
                if is_off_policy and beh_lps is not None:
                    lp_ref_t1 = lp_ref_t1_cpu.to(device=device)
                    lp_beh = torch.tensor(beh_lps, dtype=torch.float32, device=device)
                    if lp_beh.shape != lp_ref_t1.shape:
                        raise TrainerError(
                            "E_GRPO_SHAPE_MISMATCH",
                            f"behavior_logprobs len {lp_beh.shape} != lp_ref len {lp_ref_t1.shape} in {arm_tag}",
                        )
                    raw_w = torch.exp(torch.clamp(lp_ref_t1 - lp_beh, min=-5.0, max=5.0))
                    w_is = torch.clamp(raw_w, max=is_weight_cap).detach()
                    is_w_sum += float(w_is.sum().item())
                    is_w2_sum += float((w_is * w_is).sum().item())
                    is_w_clip_n += int((raw_w >= is_weight_cap).sum().item())
                    is_w_tok_n += int(w_is.numel())
                else:
                    w_is = torch.ones_like(lp_ref)

                log_ratio = torch.clamp(lp_new - lp_ref, min=-5.0, max=5.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, min=1.0 - clip_eps, max=1.0 + clip_eps)
                pg_tok = -torch.minimum(ratio * adv, clipped_ratio * adv)

                kl_diff = torch.clamp(lp_ref - lp_new, min=-10.0, max=10.0)
                kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

                # M2 & M6: matched PG & KL denominators (zero length hacking) and unweighted KL!
                if dr_grpo_norm_len is not None and dr_grpo_norm_len > 0.0:
                    denom = float(dr_grpo_norm_len)
                    pg_loss = (w_is * pg_tok).sum() / denom
                    kl_mean = kl_tok.sum() / denom
                else:
                    pg_loss = (w_is * pg_tok).mean()
                    kl_mean = kl_tok.mean()
                loss = pg_loss + kl_beta * kl_mean

                if not torch.isfinite(loss):
                    raise TrainerError("E_NON_FINITE_LOSS", f"Non-finite GRPO loss in {arm_tag}: {loss}")

                (loss / b_div).backward()
                accum_loss += float(loss.detach().item())
                accum_kl += float(kl_mean.detach().item())
                accum_count += 1

            mult = cosine_lr_multiplier(optimizer_updates, exact_steps, warmup_steps, min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr * mult
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_updates += 1
            step_loss = accum_loss / max(1.0, float(accum_count))
            step_kl = accum_kl / max(1.0, float(accum_count))
            loss_history.append(step_loss)
            kl_history.append(step_kl)
            if optimizer_updates == 1 or optimizer_updates % 5 == 0 or optimizer_updates == exact_steps:
                print(
                    f"[grpo_trainer:{arm_tag}] step {optimizer_updates}/{exact_steps} "
                    f"loss={step_loss:.4f} kl={step_kl:.5f} lr={lr * mult:.2e} "
                    f"off_policy={is_off_policy} elapsed={time.perf_counter() - t_arm:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            accum_loss = 0.0
            accum_kl = 0.0
            accum_count = 0

    if optimizer_updates != exact_steps:
        raise TrainerError(
            "E_EXACT_STEPS_MISMATCH",
            f"GRPO arm {arm_tag}: expected exact_steps={exact_steps}, observed {optimizer_updates}",
        )

    deltas_cpu = {name: w.extract_delta_w_f64_cpu() for name, w in wrapped.items()}
    del optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    is_mean_w = (is_w_sum / float(is_w_tok_n)) if is_w_tok_n > 0 else 1.0
    is_clip_frac = (is_w_clip_n / float(is_w_tok_n)) if is_w_tok_n > 0 else 0.0
    is_ess_ratio = ((is_w_sum * is_w_sum) / (float(is_w_tok_n) * is_w2_sum)) if (is_w_tok_n > 0 and is_w2_sum > 0.0) else 1.0

    return {
        "deltas_cpu": deltas_cpu,
        "optimizer_updates": optimizer_updates,
        "loss_history": loss_history,
        "kl_history": kl_history,
        "mean_final_kl": round(sum(kl_history[-5:]) / max(1, len(kl_history[-5:])), 6) if kl_history else 0.0,
        "step0_max_lp_diff": round(float(step0_max_diff or 0.0), 8),
        "reused_ref_logprobs": reused_ref,
        "is_off_policy_decoupled": is_off_policy,
        "is_diagnostics": {
            "is_mean_w": round(is_mean_w, 6),
            "is_clip_frac": round(is_clip_frac, 6),
            "is_ess_ratio": round(is_ess_ratio, 6),
            "is_tokens": is_w_tok_n,
        },
        "dr_grpo_norm_len": dr_grpo_norm_len,
        "whole_group_accum": whole_group_accum,
        "truncated_train_records": trunc_n,
        "train_loop_seconds": round(time.perf_counter() - t_arm, 3),
    }


def _load_model_and_capture_grams(
    parent_dir: Path,
    ref_plan: EditPlan,
    anchor_records: Sequence[Mapping[str, Any]],
    *,
    anchor_max_seq_len: int,
    device: Any,
    gradient_checkpointing: bool = False,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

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

    wrapped = attach_surgical_lora(model, ref_plan)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    h_parent = hashlib.sha256()
    bases_cpu: dict[str, Any] = {}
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
    return tokenizer, model, wrapped, bases_cpu, gram_by_tensor, parent_content_sha, shared_gram_sha


def train_grpo_batch(manifest_path: str | Path) -> dict[str, Any]:
    """Single-load GRPO/RLVR trainer supporting 1 arm (Gen-1) or 3 arms (Stage-B batch)."""
    if torch is None or nn is None:
        raise TrainerError("E_NO_TORCH", "PyTorch + CUDA required for GPU GRPO training")

    t_start = time.perf_counter()
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    parent_dir = Path(spec["parent_dir"]).resolve()
    anchor_path = Path(spec["anchors"]).resolve()
    exact_steps = int(spec["exact_steps"])
    if exact_steps <= 0:
        raise TrainerError("E_INVALID_EXACT_STEPS", f"exact_steps must be > 0, got {exact_steps}")
    lr = float(spec["lr"])
    grad_accum = int(spec.get("grad_accum", 6))
    clip_eps = float(spec.get("clip_eps", 0.2))
    kl_beta = float(spec.get("kl_beta", 0.04))
    is_weight_cap = float(spec.get("is_weight_cap", 2.0))
    sampling_temp = float(spec.get("sampling_temperature", 1.05))
    max_seq_len = int(spec.get("max_seq_len", 2048))
    anchor_max_seq_len = int(spec.get("anchor_max_seq_len", 512))
    max_anchor_samples = int(spec.get("max_anchor_samples", 72))
    seed = int(spec.get("seed", 42))
    max_gpu_seconds = float(spec.get("max_gpu_seconds", 3600.0))
    forbid_trunc = bool(spec.get("forbid_train_truncation", True))
    overwrite_clone = bool(spec.get("overwrite_clone", True))
    raw_dr_norm = spec.get("dr_grpo_norm_len")
    dr_grpo_norm_len = float(raw_dr_norm) if raw_dr_norm is not None else None
    whole_group_accum = bool(spec.get("whole_group_accum", False))
    gradient_checkpointing = bool(spec.get("gradient_checkpointing", False))
    arms_spec = list(spec["arms"])
    if not arms_spec:
        raise TrainerError("E_EMPTY_BATCH", "GRPO manifest has 0 arms")

    # 1. Fail-fast preflight ALL arms BEFORE loading 66 GB model (M3).
    plans: list[tuple[dict[str, Any], EditPlan, dict[str, Any], list[dict[str, Any]]]] = []
    ref_targets: list[str] | None = None
    ref_pnull: tuple[int, float] | None = None
    for arm in arms_spec:
        ep = EditPlan.load(arm["plan"], validate=True)
        pf = verify_plan_inputs(ep, parent_dir, arm["dataset"], anchor_path, verify_file_hashes=True)
        recs = load_jsonl_records(arm["dataset"])
        validate_arm_rollout_count(recs, grad_accum=grad_accum, arm_id=str(arm["arm_id"]))
        for r in recs:
            if "advantage" not in r:
                raise TrainerError("E_GRPO_MISSING_ADVANTAGE", f"Arm {arm['arm_id']} record missing advantage")
        tlist = sorted(validate_edit_plan(ep))
        pn = (int(ep.pnull_max_rows), float(ep.pnull_energy_keep))
        if ref_targets is None:
            ref_targets = tlist
            ref_pnull = pn
        elif tlist != ref_targets or pn != ref_pnull:
            raise TrainerError("E_BATCH_PLAN_MISMATCH", f"Arm {arm['arm_id']} targets/P_null differ")
        plans.append((arm, ep, pf, recs))

    anchor_records = load_jsonl_records(anchor_path)[:max_anchor_samples]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_plan = plans[0][1]

    tokenizer, model, wrapped, bases_cpu, gram_by_tensor, parent_content_sha, shared_gram_sha = (
        _load_model_and_capture_grams(
            parent_dir,
            ref_plan,
            anchor_records,
            anchor_max_seq_len=anchor_max_seq_len,
            device=device,
            gradient_checkpointing=gradient_checkpointing,
        )
    )
    load_and_gram_s = round(time.perf_counter() - t_start, 3)
    print(
        f"[grpo_trainer] Loaded parent + P_null Grams ONCE (sha={shared_gram_sha[:12]}) "
        f"in {load_and_gram_s:.1f}s for {len(plans)} arm(s)",
        file=sys.stderr,
        flush=True,
    )

    ref_logps_cache: dict[str, list[Any]] = {}
    arm_outputs: dict[str, dict[str, Any]] = {}
    for arm, ep, pf, recs in plans:
        arm_id = str(arm["arm_id"])
        # Content key over rollout token sequences ONLY (so G2 and placebo share exact ref logprobs, M4!)
        seq_sig = hashlib.sha256(
            json.dumps(
                [(r.get("group_id"), r.get("sampled_token_ids") or r.get("messages")) for r in recs],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        arm_outputs[arm_id] = _run_grpo_arm_loop(
            model=model,
            wrapped=wrapped,
            tokenizer=tokenizer,
            records=recs,
            device=device,
            exact_steps=exact_steps,
            lr=lr,
            grad_accum=grad_accum,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            is_weight_cap=is_weight_cap,
            sampling_temperature=sampling_temp,
            is_off_policy=bool(arm.get("is_off_policy", False)),
            max_seq_len=max_seq_len,
            forbid_trunc=forbid_trunc,
            seed=seed,
            t_deadline_start=t_start,
            max_gpu_seconds=max_gpu_seconds,
            arm_tag=arm_id,
            ref_logps_cache=ref_logps_cache,
            ref_cache_key=seq_sig,
            dr_grpo_norm_len=dr_grpo_norm_len,
            whole_group_accum=whole_group_accum,
        )

    del wrapped, model, ref_logps_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_basis = time.perf_counter()
    shared_bases: dict[str, Any] = {}
    for tname in sorted(bases_cpu.keys()):
        if (time.perf_counter() - t_start) > max_gpu_seconds:
            raise TrainerError("E_GPU_CAP_EXCEEDED", "Exceeded max_gpu_seconds during P_null PCA basis")
        g = gram_by_tensor.get(tname)
        if g is not None and ref_plan.pnull_max_rows > 0 and ref_plan.pnull_energy_keep > 0.0:
            shared_bases[tname] = build_pca_basis_from_gram(
                g, energy_keep=ref_plan.pnull_energy_keep, max_rows=ref_plan.pnull_max_rows
            )
        else:
            shared_bases[tname] = None
    basis_s = round(time.perf_counter() - t_basis, 3)

    receipts_by_arm: dict[str, dict[str, Any]] = {}
    for arm, ep, pf, recs in plans:
        if (time.perf_counter() - t_start) > max_gpu_seconds:
            raise TrainerError("E_GPU_CAP_EXCEEDED", f"Exceeded max_gpu_seconds before merging {arm['arm_id']}")
        arm_id = str(arm["arm_id"])
        clone_dir = Path(arm["clone_dir"]).resolve()
        t_merge = time.perf_counter()
        ao = arm_outputs[arm_id]
        edited_tensors: dict[str, Any] = {}
        merge_stats_list: list[MergeStats] = []
        for tname in sorted(bases_cpu.keys()):
            b_res = shared_bases[tname]
            merged_bf16, m_stats = wiseft_merge_bf16(
                bases_cpu[tname],
                ao["deltas_cpu"][tname],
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
            "schema_version": "nemotron_grpo_train_receipt.v1",
            "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "objective": "grpo_rlvr_binary_verifier",
            "arm_id": arm_id,
            "plan_id": ep.plan_id,
            "edit_plan_sha256": ep.sha256(),
            "parent_dir": str(parent_dir),
            "clone_dir": str(clone_dir),
            "parent_content_sha256": parent_content_sha,
            "shared_gram_sha256": shared_gram_sha,
            "dataset_sha256": pf["dataset_sha256"],
            "anchor_set_sha256": pf["anchor_set_sha256"],
            "num_rollouts": len(recs),
            "num_anchor_records": len(anchor_records),
            "optimizer_updates": ao["optimizer_updates"],
            "exact_steps_requested": exact_steps,
            "clip_eps": clip_eps,
            "kl_beta": kl_beta,
            "is_weight_cap": is_weight_cap,
            "sampling_temperature": sampling_temp,
            "is_off_policy_decoupled": ao["is_off_policy_decoupled"],
            "is_diagnostics": ao["is_diagnostics"],
            "dr_grpo_norm_len": ao["dr_grpo_norm_len"],
            "whole_group_accum": ao["whole_group_accum"],
            "gradient_checkpointing": gradient_checkpointing,
            "reused_ref_logprobs": ao["reused_ref_logprobs"],
            "step0_max_lp_diff": ao["step0_max_lp_diff"],
            "mean_final_kl": ao["mean_final_kl"],
            "truncated_train_records": ao["truncated_train_records"],
            "loss_history": [round(x, 6) for x in ao["loss_history"]],
            "kl_history": [round(x, 6) for x in ao["kl_history"]],
            "train_loop_seconds": ao["train_loop_seconds"],
            "merge_and_shard_seconds": merge_s,
            "shared_load_and_gram_seconds": load_and_gram_s,
            "shared_pnull_basis_seconds": basis_s,
            "elapsed_seconds": round(ao["train_loop_seconds"] + merge_s, 3),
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
        "schema_version": "nemotron_grpo_batch_receipt.v1",
        "parent_dir": str(parent_dir),
        "parent_content_sha256": parent_content_sha,
        "shared_gram_sha256": shared_gram_sha,
        "exact_steps": exact_steps,
        "clip_eps": clip_eps,
        "kl_beta": kl_beta,
        "sampling_temperature": sampling_temp,
        "load_and_gram_seconds": load_and_gram_s,
        "pnull_basis_seconds": basis_s,
        "total_batch_seconds": round(time.perf_counter() - t_start, 3),
        "arms": receipts_by_arm,
    }


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nemotron-3.5 On-Policy & Decoupled-IS GRPO / RLVR Trainer")
    parser.add_argument("--manifest", required=True, type=Path, help="GRPO batch manifest JSON")
    args = parser.parse_args(argv)
    rec = train_grpo_batch(args.manifest)
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
