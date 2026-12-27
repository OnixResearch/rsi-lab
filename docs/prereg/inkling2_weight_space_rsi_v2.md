# Stage-0 Preregistration: Audited Zero-Gradient Closed-Form Weight-Space RSI on `Inkling-2-Mini-Thinkingless` (`v2`)

- **Date:** 2026-12-27
- **Backbone:** `Ash-Eriga/Inkling-2-Mini-Thinkingless` (`26.4B` MoE / `3.5B` active, `3`-pass recurrent loop, Apache-2.0, native NVFP4/MXFP8 on 1× DGX Spark GB10 via `vllm/vllm-openai:qwen4 --language-model-only --reasoning-parser inkling`)
- **Regime:** Zero-Gradient Closed-Form Weight-Space Programming (`optimizer_updates = 0`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent)
- **Evolving Artifact:** Closed-form ridge + nullspace-constrained rank-`4` F32 LoRA edit on the 5 unquantized BF16 attention output projections `model.llm.layers.{0,11,12,16,17}.attn.wo_ud` (`weight_space_rsi.py`), leaving all 128 NVFP4/MXFP8 MoE experts completely untouched.
- **Orchestration:** Typed 9-node Lattice Nickel DAG ([inkling2_weight_space_rsi_v2.ncl](../../workflows/inkling2_weight_space_rsi_v2.ncl)) with native `Condition` (`goldilocks-gate`) + `Merge(First)` (`merge-to-restore`) ensuring incumbent `vllm_dsv41` is always restored on both `GOLDILOCKS_PASS` and `STOP_DEV_GOLDILOCKS`.

## 1. All Six `v1` Audit Fixes & Stage-0 Reviewer Blockers Enforced Prospectively

1. **No Degenerate Empty Pairs (`_is_valid_contrastive_pair`):** Reject `E_EMPTY_CODE`, empty/short (`< 24` chars), identical, or truncated (`finish_reason == "length"` OR `completion_tokens >= max_tokens`) Turn-0 attempts from `dev_pairs.jsonl`.
2. **Pass-Aligned True Multi-Rank Steering (No Rank-1 Collapse, No Pass-1/Pass-2 Mixing):** Require `min_pairs >= 4` distinct non-empty DEV repairs (`E_WS_INSUFFICIENT_PAIRS`) and assert `min_r_eff >= min(rank, pairs_used)` (`E_WS_RANK_COLLAPSE`). Group loop-core activations strictly by `(layer_id, pass_idx)` before computing aligned token-level + per-pass centroid targets `dy[t] = 0.5 * (y_fix[t] - y_rej[t]) + 0.5 * (mu_fix - mu_rej)`.
3. **Zero Server-Mode Confound Across Nodes 1 & 5:** Boot Node 1 WITHOUT probabilistic DSpark (identical deterministic engine as Node 5) AND always evaluate `dev:G0_raw` fresh on the exact same Node-5 LoRA server alongside `dev:ws_r4_s*`.
4. **Prospective Sprint-22+ Compute Cap Amendment & Binding `STOP_DEV`:** Remove `--force-eval-best` from the DAG. If NO candidate scale achieves `net > 0` vs `dev:G0_raw` with DEV truncation `<= 5%`, halt cleanly (`STOP_DEV`, `val_gpu_secs = 0.0`). Prospectively amended Sprint-22+ caps: `<= 5,400s` cumulative DEV GPU seconds (`dev-search` + `harvest` + `dev-screen`) and `<= 3,600s` cumulative EVAL + retention GPU seconds (strictly within `AGENTS.md §1` Sprint-22+ `7,200s` ceiling).
5. **Strictly Held-Out Unseen Retention Suite + Balanced Nullspace Completions:**
   - `anchor_gen1_tier1` (`n=8`): In-sample nullspace anchor placed in `X_zero` **with verified `G0` completions** (fixing `v1`'s `49×` token under-weighting).
   - `anchor_gen2_tier2` (`n=8`): **100% HELD OUT (`0%` in `X_zero`)** to test genuine out-of-sample non-forgetting.
6. **Goldilocks Tier-3 Noble v3 Hard Systems-Kernel Benchmark (`noble_v3_tier3_tasks.py`) + Finer Scale Grid:**
   - 6 deterministic, zero-ambiguity, seed-namespaced (`base_seed = 2026122702`) Noble v3 Tier-3 families (`4` DEV + `4` EVAL variants per family = `24` DEV + `24` EVAL, `48/48 (100%)` positive control, `0/48 (0%)` constant-stub kill control executed live inside `prep-split`, `0` normalized-spec-body `SHA-256` overlap with all prior evidence files):
     1. `noble_t3_ct_gf256_mac` (`@ct`, `0` branches, high-bit `expected_tag` masking tested)
     2. `noble_t3_ct_sort4_median` (`@ct`, `0` branches, full 64-bit unsigned MSB=1)
     3. `noble_t3_rle_decode_crc` (no `while`, atomic 2-pass `&mut [u8]`)
     4. `noble_t3_ct_feistel_cbc` (`@ct`, `0` branches, 4-round 64-bit CBC in-place)
     5. `noble_t3_fixed_isqrt_affine` (no `/` or `%`, 64-bit restoring `isqrt` + negative-bias signed floor shift)
     6. `noble_t3_atomic_ledger_escrow` (atomic 4-account + 2-escrow 2-phase batch, `max_nssa_stmts = 1024`)
   - Full `nv3.verify_noble_solution` contract enforcement (`@ct`, `@pre`, `@post`, `max_nssa_stmts`, `max_nssa_branches`, `expected_bufs`).
   - Finer scale grid `scale ∈ {0.15, 0.35, 0.75}` for gentle BF16 stability across 3 recurrent loop passes.

## 2. Binding Stage-0 / Pre-Harvest / Promotion Gates

1. **Pre-GPU Positive & Kill Control (Executed Live in Node 0):** `48/48 (100%)` positive control (`>= 80%`), `0/48 (0%)` constant-stub kill control (`<= 25%`, fail-closed `VOID_RULE_SOLVABLE`), `0` normalized-spec-body `SHA-256` overlap against all prior `data/evidence/**/*.jsonl`.
2. **Pre-Harvest DEV Goldilocks & Raw-Token Truncation Gate (Lattice `Condition` Node 3):**
   - `turn0_rate ∈ [0.15, 0.70]` (`AGENTS.md §6.3`),
   - `turn0_trunc_rate <= 0.05` (strict raw token check: `finish_reason == "length"` OR `completion_tokens >= max_tokens`),
   - `recovered_pairs >= 4` non-empty, non-truncated contrastive repairs.
   - Failure routes `STOP_DEV_GOLDILOCKS` directly via Lattice `Merge(First)` into `restore-fleet` (zero harvest/EVAL spend, incumbent `vllm_dsv41` always restored!).
3. **DEV Scale Selection (Zero EVAL Peeking):** Screen `dev:G0_raw` and `dev:ws_r4_s{0p15,0p35,0p75}` on the same Node-5 LoRA server; require DEV truncation `<= 5%`, select best `losses == 0, net > 0` (smallest scale tiebreak), else best `net > 0`. If none beats `dev:G0_raw`, halt (`STOP_DEV`, `val_gpu_secs = 0.0`).
4. **Held-Out Causal Promotion (`WS_G1_PROMOTE` — Single-Gen `G0 → G1` Milestone):** Requires `max_trunc_rate <= 0.05` (across EVAL AND both retention suites), `0` regressions on BOTH `anchor_gen1_tier1` (in-sample nullspace) AND `anchor_gen2_tier2` (strictly held-out unseen retention), `WS_G1 > G0_raw` (`net > 0`, `losses <= 1`, exact one-sided paired `p_one_sided <= 0.05`), `WS_G1 > WS_CTRL_ORTH` (`net > 0`, `p_one_sided <= 0.05`), AND error-free Lean-4 CA `rsi_paired_gate` admission on both contrasts. Directional positive lift with `p > 0.05` logs as `SIGNAL_UNDERPOWERED` (not promoted); otherwise `HOLD`. *(Claiming iterated E4 RSI or `WEIGHT_RSI_CONFIRMED` still requires stacked `G1 → G2` + blind single-use external `environment-lab` lockbox.)*

## 3. Upstream Friction Audit

`Upstream Friction: vllm/vllm-openai:qwen4 vision encoder fails GB10 flash_attn_varlen_func (--language-model-only bypass) & --lora-dtype requires bfloat16/float16 (not float32); kiln: local daemon 127.0.0.1:8095 connection refused & swarm-news iroh connect timeout; OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
