# Preregistration: Sprint 77 `colab-nextlevel-rsi-v1` — 3-Colab Parallel Next-Level RSI Suite (`G0→G1→G2→G3` Continual Stacking + Autonomous Self-Play Curriculum + Second-Order Meta-RSI Code Optimizer)

- **Date:** 2026-12-22
- **Regime:** `sleep_consolidation` (`DEV`-only external compute via `OnixResearch/colab-gpu-pool`, `DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Compute Fleet:** All `3` active Google Colab Pro profiles (`colab-primary`, `colab-account-2`, `colab-account-3`) fanned out concurrently in a single typed Lattice Nickel DAG (`workflows/colab-nextlevel-rsi-v1.ncl`, `--tiers a100_80g,a100_40g,l4_24g`), executing completely in parallel with Sprint 76 `Nemotron-NobleV3-RSI-v26` on the local DGX GB10 Spark fleet.
- **Model Auto-Sizing:** VRAM-aware selection (`>= 38 GiB` A100 -> `Qwen/Qwen2.5-Coder-7B-Instruct`, `< 38 GiB` L4 -> `Qwen/Qwen2.5-Coder-3B-Instruct`), OOM-proof 64-token chunked LM-head CE + KL-anchored upper-half surgical LoRA (`r = 16, alpha = 32`).

## 1. Three Parallel Next-Level Pillars

1. **Arm 1 (`colab-primary` — Pillar 1: `G0 → G1 → G2 → G3` 3-Generation Continual Stacking & Auto-Expanding Router):**
   - `colab_g3_continual_rsi.py` runs 3 stacked self-improvement generations (`T1 → T2 → T3`) across 2 escalating algorithmic/systems families (`interval_dp`, `bitpack_crypto`), dynamically expanding `DynamicContinualRouter` (`0 → 2 → 4 → 6` non-destructive LoRA slots) with causal LoRA warm-starting (`G1 → G2 → G3`), compared against matched-budget cold-start `frozen_G0` on `T3` while checking zero catastrophic forgetting on BOTH `T1` and `T2`.
2. **Arm 2 (`colab-account-2` — Pillar 2: Autonomous AZR-Style Self-Play Curriculum Engine):**
   - `colab_selfplay_curriculum.py` runs with **zero human training tasks**: `G0` proposes brand-new verifiable systems/algorithmic specs + reference solvers + `>= 6` test inputs across 4 domains; a deterministic AST + execution + anti-triviality (`>= 3` distinct outputs, 4 stub kill-controls) + SHA-256 dedup verifier filters proposals; `G0` solves & self-repairs its own curriculum -> consolidates `G1_selfplay` -> evaluates transfer on an independent held-out 20-task `DEV_TRANSFER_GUARD`.
3. **Arm 3 (`colab-account-3` — Pillar 3: Second-Order Code-Level Meta-RSI Optimizer):**
   - `colab_meta_rsi_optimizer.py` tasks `G0` with optimizing real functional-core hot loops from our RSI/inference stack (`dedup_lineage_fps`, `sliding_surprise_sums`, `sparse_cosine_pairs`, `count_pairs_below_gap`), gated by BOTH `100%` exact numerical parity (`atol = 1e-5`) AND live measured speedup `>= 2.0×`, consolidates winning traces into `G1_meta`, and evaluates generalization (pass rate & geometric mean speedup) on 4 unseen held-out RSI/inference micro-kernels (`count_novel_repair_tokens`, `kv_cache_hit_count`, `ledger_range_totals`, `topk_skill_indices`).

## 2. Governance & Fail-Closed Controls
- Every arm passes `colab_pool_stage.validate_dev_only_external_job` (strictly rejecting any `VAL` / `eval_confirm` / `lockbox` tokens) and shreds temporary single-use `gpu-pool` tickets on exit.
- Pre-GPU local `--self-test` verifies `100%` positive controls, `0%` stub/naive pass rate, and exact speedup gates before any Colab lease is acquired.
- `teacher_calls = 0` across all 3 arms; all results archived as aggregate-only Vault Notes + Mneme (`--scope project:rsi-lab`).

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); colab-gpu-pool, lattice@9a7219a7 clean.`
