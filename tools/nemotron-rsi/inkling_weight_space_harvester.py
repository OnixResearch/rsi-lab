#!/usr/bin/env python3
"""Forward-Only `attn.wo_ud` Activation Harvester & Zero-Gradient Closed-Form Solver for Inkling-2-Mini.

Runs directly inside `vllm/vllm-openai:qwen4` on DGX Spark GB10 (`--device nvidia.com/gpu=all`,
`enforce_eager=True`, `language_model_only=True`, `optimizer_updates = 0`, `~19.5 GiB` VRAM).

Harvests exact `(X_in [T, 3072], Y_out [T, 2304])` pairs at `model.layers.{L}.attn.wo_ud` across
`target_layers = [0, 11, 12, 16, 17]` by hooking `vllm.models.inkling2.nvidia.attention.add_linear_lora`
during single-token prefill passes (`SamplingParams(max_tokens=1)`):
  - Positive pairs: DEV tasks where `G0` failed Turn-0 (`turn0_rejected`) and recovered via verifier
    repair (`verified_fix`). Steering target `dY_pos = mu(Y_fix) - Y_rej` on `X_rej` completion tokens
    (and decision boundary tokens) pushes `attn.wo_ud` away from the failing trajectory toward the fix.
  - Nullspace states `X_zero`: Turn-0-solved DEV tasks + in-sample rolling anchor suite (`anchor_gen1_tier1`
    with verified completions; `anchor_gen2_tier2` is strictly held out from `X_zero`), projected into the
    ridge nullspace so already-mastered skills suffer minimal drift.

Solves exact closed-form ridge + nullspace rank-`r` updates via `weight_space_rsi.py` for each requested
scale (e.g. `0.5, 1.0, 2.0`), exporting PEFT/vLLM-compatible `treatment/` and exact norm-matched
orthogonal `control/` LoRA directories (`model.llm.layers.{L}.attn.wo_ud.lora_{A,B}.weight`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import weight_space_rsi as wsr  # noqa: E402


DEFAULT_TARGET_LAYERS = (0, 11, 12, 16, 17)
DEFAULT_TARGET_PASSES = (1, 2)


def _format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str, effort: str) -> str:
    return str(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
    )


def _slice_completion_indices(prompt_len: int, total_len: int, max_tokens: int) -> tuple[int, int]:
    """Return `[start, end)` token slice covering the prompt decision boundary + first `max_tokens` completion tokens."""
    start = max(0, prompt_len - 2)
    end = min(total_len, prompt_len + max_tokens)
    if end <= start:
        start = max(0, total_len - 1)
        end = total_len
    return start, end


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Forward-Only wo_ud Harvester + Closed-Form Solver")
    ap.add_argument("--model-dir", default="/models/inkling-2-mini-thinkingless")
    ap.add_argument("--pairs-jsonl", required=True, help="DEV (prompt, verified_fix, turn0_rejected) pairs JSONL")
    ap.add_argument("--nullspace-jsonl", required=True, help="DEV Turn-0-solved + anchor nullspace prompts JSONL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="0,11,12,16,17")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--zero-weight", type=float, default=2.0)
    ap.add_argument("--scales", default="0.15,0.35,0.75")
    ap.add_argument("--min-pairs", type=int, default=4)
    ap.add_argument("--max-comp-tokens", type=int, default=96)
    ap.add_argument("--effort", default="minimal")
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    t0 = time.perf_counter()
    target_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_rows = [json.loads(l) for l in Path(args.pairs_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    null_rows = [json.loads(l) for l in Path(args.nullspace_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not pair_rows:
        raise RuntimeError("E_WS_NO_PAIRS: pairs-jsonl is empty")

    # Force single-process in-proc EngineCore so our forward hook runs in this exact Python process!
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm.models.inkling2.nvidia.attention as ink_attn

    # Active capture context populated per single-prompt prefill call
    capture_state: dict[str, Any] = {
        "enabled": False,
        "slice_start": 0,
        "slice_end": 0,
        "current_pass": 0,
        "current_positions": None,
        "hook_calls": 0,
        "by_layer": {},  # layer_id -> list of (x_np, y_np, pass_idx)
    }

    orig_attn_fwd = ink_attn.Inkling2Attention.forward
    orig_add_lora = ink_attn.add_linear_lora

    def _wrapped_attn_fwd(self: Any, *f_args: Any, **f_kwargs: Any) -> Any:
        if "pass_idx" in f_kwargs:
            p_idx = f_kwargs["pass_idx"]
        elif len(f_args) >= 7:
            p_idx = f_args[6]
        else:
            p_idx = 0
        capture_state["current_pass"] = int(p_idx or 0)
        if capture_state["enabled"]:
            pos_t = f_args[0] if len(f_args) >= 1 else f_kwargs.get("positions")
            capture_state["current_positions"] = pos_t
        return orig_attn_fwd(self, *f_args, **f_kwargs)

    def _wrapped_add_lora(
        layer_mod: Any,
        out: torch.Tensor,
        inp: torch.Tensor,
        *extra_args: Any,
        **extra_kwargs: Any,
    ) -> None:
        orig_add_lora(layer_mod, out, inp, *extra_args, **extra_kwargs)
        if not capture_state["enabled"]:
            return
        lid = getattr(layer_mod, "_ws_layer_id", None)
        if lid is None:
            return
        capture_state["hook_calls"] += 1
        p_idx = int(capture_state["current_pass"])
        # Prelude layers (L < 6) run only pass 0; loop core layers (6..17) run passes 0, 1, 2
        if lid >= 6 and p_idx not in DEFAULT_TARGET_PASSES:
            return
        s0 = int(capture_state["slice_start"])
        s1 = int(capture_state["slice_end"])
        pos_t = capture_state.get("current_positions")
        n_tok = int(inp.shape[0])
        if pos_t is not None and int(pos_t.shape[0]) == n_tok:
            mask = (pos_t >= s0) & (pos_t < s1)
            if not bool(mask.any().item()):
                return
            x_slice = inp[mask].detach().to(torch.float32).cpu().numpy()
            y_slice = out[mask].detach().to(torch.float32).cpu().numpy()
        else:
            if n_tok < s1:
                return
            x_slice = inp[s0:s1].detach().to(torch.float32).cpu().numpy()
            y_slice = out[s0:s1].detach().to(torch.float32).cpu().numpy()
        capture_state["by_layer"].setdefault(lid, []).append((x_slice, y_slice, p_idx))

    ink_attn.Inkling2Attention.forward = _wrapped_attn_fwd
    ink_attn.add_linear_lora = _wrapped_add_lora

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    llm = LLM(
        model=args.model_dir,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
        language_model_only=True,
        enable_prefix_caching=False,
    )

    # Tag `wo_ud` submodules with their exact layer IDs inside the live vLLM model
    model_obj = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model
    tagged_layers: list[int] = []
    for lid, layer in enumerate(model_obj.model.layers):
        if lid in target_layers:
            layer.attn.wo_ud._ws_layer_id = lid
            tagged_layers.append(lid)
    if sorted(tagged_layers) != sorted(target_layers):
        raise RuntimeError(f"E_WS_TAG_MISMATCH: expected {target_layers}, tagged {tagged_layers}")

    sp_one = SamplingParams(max_tokens=1, temperature=0.0)

    def _prefill_and_capture(prompt_text: str, completion_text: str) -> dict[int, dict[int, tuple[np.ndarray, np.ndarray]]]:
        """Return `{layer_id: {pass_idx: (x_np, y_np)}}` strictly grouped by recurrent pass index."""
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_text = prompt_text + completion_text
        f_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(f_ids) > args.max_model_len - 8:
            f_ids = f_ids[: args.max_model_len - 8]
        s0, s1 = _slice_completion_indices(len(p_ids), len(f_ids), args.max_comp_tokens)
        capture_state["by_layer"] = {}
        capture_state["slice_start"] = s0
        capture_state["slice_end"] = s1
        capture_state["enabled"] = True
        try:
            llm.generate([{"prompt_token_ids": f_ids}], sp_one, use_tqdm=False)
        finally:
            capture_state["enabled"] = False
        out_map: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        for lid, chunks in capture_state["by_layer"].items():
            by_pass: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            for x_arr, y_arr, p_idx in chunks:
                xs_l, ys_l = by_pass.setdefault(int(p_idx), ([], []))
                xs_l.append(x_arr)
                ys_l.append(y_arr)
            out_map[lid] = {
                p_idx: (np.concatenate(xs_l, axis=0), np.concatenate(ys_l, axis=0))
                for p_idx, (xs_l, ys_l) in sorted(by_pass.items())
            }
        return out_map

    # 1. Harvest paired positive contrastive states strictly aligned per `(layer, pass_idx)`
    x_pos_by_layer: dict[int, list[np.ndarray]] = {lid: [] for lid in target_layers}
    dy_pos_by_layer: dict[int, list[np.ndarray]] = {lid: [] for lid in target_layers}
    pairs_used = 0
    for row in pair_rows:
        sys_p = str(row.get("system_prompt") or "")
        usr_p = str(row["prompt"])
        fix_txt = str(row["verified_fix"])
        rej_txt = str(row["turn0_rejected"])
        if not fix_txt.strip() or not rej_txt.strip():
            continue
        p_chat = _format_chat_prompt(tokenizer, sys_p, usr_p, args.effort)
        fix_caps = _prefill_and_capture(p_chat, fix_txt)
        rej_caps = _prefill_and_capture(p_chat, rej_txt)
        if not all(lid in fix_caps and lid in rej_caps for lid in target_layers):
            continue
        for lid in target_layers:
            common_passes = sorted(set(fix_caps[lid].keys()) & set(rej_caps[lid].keys()))
            for p_idx in common_passes:
                _x_f, y_f = fix_caps[lid][p_idx]
                x_r, y_r = rej_caps[lid][p_idx]
                # Stage-0 Blocker #3 Fix: Align tokens strictly within the SAME pass_idx (zero Pass-1/Pass-2 mixing!)
                mu_fix = np.mean(y_f, axis=0, keepdims=True)
                mu_rej = np.mean(y_r, axis=0, keepdims=True)
                shift = mu_fix - mu_rej  # [1, d_out]
                dy_r = np.repeat(shift, x_r.shape[0], axis=0)
                m_align = min(int(y_f.shape[0]), int(y_r.shape[0]))
                if m_align > 0:
                    dy_r[:m_align] = 0.5 * (y_f[:m_align] - y_r[:m_align]) + 0.5 * shift
                x_pos_by_layer[lid].append(x_r)
                dy_pos_by_layer[lid].append(dy_r)
        pairs_used += 1

    # 2. Harvest nullspace states `X_zero` from already-solved DEV tasks + in-sample anchor (`anchor_gen1_tier1`)
    x_zero_by_layer: dict[int, list[np.ndarray]] = {lid: [] for lid in target_layers}
    null_used = 0
    for row in null_rows:
        sys_p = str(row.get("system_prompt") or "")
        usr_p = str(row["prompt"])
        comp_txt = str(row.get("completion") or "")
        p_chat = _format_chat_prompt(tokenizer, sys_p, usr_p, args.effort)
        caps = _prefill_and_capture(p_chat, comp_txt)
        if not all(lid in caps for lid in target_layers):
            continue
        for lid in target_layers:
            for p_idx in sorted(caps[lid].keys()):
                x_zero_by_layer[lid].append(caps[lid][p_idx][0])
        null_used += 1

    if pairs_used < int(args.min_pairs):
        raise RuntimeError(
            f"E_WS_INSUFFICIENT_PAIRS: harvested {pairs_used} pairs < min_pairs={args.min_pairs} "
            f"(hook_calls={capture_state['hook_calls']}, tagged={tagged_layers}, pairs_in={len(pair_rows)})"
        )

    # 3. Solve exact closed-form ridge + nullspace rank-r edits (`optimizer_updates = 0`) for each scale
    scale_receipts: list[dict[str, Any]] = []
    min_r_eff_seen = float(args.rank)
    for sc in scales:
        edits: list[wsr.LayerWeightEdit] = []
        for lid in target_layers:
            xp = np.concatenate(x_pos_by_layer[lid], axis=0)
            dyp = np.concatenate(dy_pos_by_layer[lid], axis=0)
            xz = np.concatenate(x_zero_by_layer[lid], axis=0) if x_zero_by_layer[lid] else None
            # Exact vLLM Inkling2 LoRA checkpoint key format (`model.llm.layers.{L}.attn.wo_ud`)
            ed = wsr.solve_closed_form_weight_edit(
                layer_key=f"model.llm.layers.{lid}.attn.wo_ud",
                x_pos=xp,
                dy_pos=dyp,
                x_zero=xz,
                rank=args.rank,
                lam=args.lam,
                zero_weight=args.zero_weight,
                scale=sc,
                control_seed=20261227 + lid * 97,
            )
            min_r_eff_seen = min(min_r_eff_seen, float(ed.metrics.get("r_eff", 0.0)))
            edits.append(ed)
        tag = f"ws_r{args.rank}_s{str(sc).replace('.', 'p')}"
        rcpt = wsr.export_weight_space_lora_pair(
            edits=edits,
            out_dir=out_dir / tag,
            adapter_name=tag,
            target_modules=("wo_ud",),
            base_model_id=args.model_dir,
            extra_meta={
                "scale": sc,
                "lam": args.lam,
                "zero_weight": args.zero_weight,
                "pairs_used": pairs_used,
                "null_used": null_used,
                "target_layers": target_layers,
            },
        )
        rcpt["scale"] = sc
        rcpt["tag"] = tag
        scale_receipts.append(rcpt)

    req_rank = min(int(args.rank), pairs_used)
    if min_r_eff_seen < float(req_rank):
        raise RuntimeError(
            f"E_WS_RANK_COLLAPSE: min_r_eff={min_r_eff_seen} < required {req_rank} "
            f"(pairs_used={pairs_used}, rank={args.rank})"
        )

    summary = {
        "schema": "rsi_lab.inkling_weight_space_harvest.v2",
        "optimizer_updates": 0,
        "pairs_used": pairs_used,
        "null_used": null_used,
        "min_r_eff": round(min_r_eff_seen, 4),
        "target_layers": target_layers,
        "rank": args.rank,
        "lam": args.lam,
        "zero_weight": args.zero_weight,
        "scales": scale_receipts,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "harvest_receipt.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
