# Stage-0 Preregistration: Zero-Gradient Closed-Form Weight-Space RSI on `Inkling-2-Mini-Thinkingless` (`v2.1` — Unified `max_tokens = 6144` Calibration)

- **Date:** 2026-12-27
- **Parent Calibration (`v2`, commit `31209696`):** `inkling2-weight-space-rsi-v2` hit dead-center **`50.0%` (`12/24`) Turn-0 Goldilocks**, **`95.8%` (`23/24`) autonomous self-repair**, **`8` rich non-empty contrastive DEV pairs (`706–2,244` chars each)** across `3` hard systems-kernel families, and **`20/20` non-empty balanced nullspace rows** — then cleanly triggered our binding Lattice `Condition` stop rule (`STOP_DEV_GOLDILOCKS`, `val_gpu_secs = 0.0`, `vllm_dsv41` auto-restored) solely because `2/24 (8.33% > 5.0%)` long functions (`atomic_ledger_escrow` at line 187, `ct_gf256_mac`) clipped `max_tokens = 4096`.
- **Single Prospective Amendment (`v2 → v2.1`):**
  1. Raise the **single unified decode cap** (`AGENTS.md §6.2c`) across ALL stages (DEV search, DEV screen, EVAL, in-sample `anchor_gen1_tier1`, and strictly held-out `anchor_gen2_tier2`) from `4096` → **`6144`** (well within `max_model_len = 16384`).
  2. Fresh zero-overlap **`base_seed = 2026122703`** (`4` DEV + `4` EVAL per family = `24` DEV + `24` EVAL, `0%` normalized-spec-body `SHA-256` overlap against `v2` AND all prior evidence files).
  3. Raise harvester `--max-comp-tokens` from `96` → **`192`** so pass-aligned `attn.wo_ud` activation capture covers the actual diverging kernel logic of `700–2,244`-char Noble v3 functions.

## 1. All Audited Invariants Preserved (Unchanged from Stage-0 Approved `v2`)

- **Regime:** `optimizer_updates = 0`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent.
- **Orchestration:** Typed 9-node Lattice Nickel DAG ([inkling2_weight_space_rsi_v2_1.ncl](../../workflows/inkling2_weight_space_rsi_v2_1.ncl)) with native `Condition` (`goldilocks-gate`) + `Merge("first")` (`merge-to-restore`) -> `restore-fleet`.
- **Gates (Binding):**
  1. Pre-GPU Node 0: `48/48 (100%)` positive control, `0/48 (0%)` constant-stub kill control, `0` normalized-spec overlap.
  2. Pre-Harvest DEV Goldilocks (`Condition` Node 3): `turn0_rate ∈ [0.15, 0.70]`, `turn0_trunc_rate <= 0.05` (raw token check at `6144`), `recovered_pairs >= 4` non-empty non-truncated repairs (`_is_valid_contrastive_pair`).
  3. Pass-Aligned Multi-Rank Harvester (Node 4): Strictly grouped by `(layer_id, pass_idx)`, `min_r_eff >= min(4, pairs_used)`, `scales = 0.15, 0.35, 0.75`.
  4. DEV Screening (Node 6): Fresh `dev:G0_raw` on the exact same Node-5 LoRA server, DEV truncation `<= 5%`, strict `STOP_DEV` (`val_gpu_secs = 0.0`) if no scale achieves `net > 0`.
  5. Held-Out Causal Promotion (`WS_G1_PROMOTE` — Single-Gen `G0 → G1` Milestone): `max_trunc_rate <= 0.05` across EVAL + both retention suites, `0` regressions on BOTH `anchor_gen1_tier1` (in-sample nullspace) AND `anchor_gen2_tier2` (strictly held-out unseen retention), `WS_G1 > G0_raw` (`net > 0`, `losses <= 1`, `p_one_sided <= 0.05`), `WS_G1 > WS_CTRL_ORTH` (`net > 0`, `p_one_sided <= 0.05`), AND error-free Lean-4 CA `rsi_paired_gate` admission on both contrasts.
  6. Caps: `<= 5,400s` cumulative DEV GPU secs and `<= 3,600s` cumulative EVAL + retention GPU secs (within Sprint-22+ `7,200s` limits).

## 2. Upstream Friction Audit

`Upstream Friction: vllm/vllm-openai:qwen4 vision encoder fails GB10 flash_attn_varlen_func (--language-model-only bypass) & --lora-dtype requires bfloat16/float16 (not float32); kiln: local daemon 127.0.0.1:8095 connection refused & swarm-news iroh connect timeout; OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
