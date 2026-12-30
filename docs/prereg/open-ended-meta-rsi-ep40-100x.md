# Stage-0 Preregistration: 100× RSI Phase A + B + C Upgrade (`meta_epoch_040 → meta_epoch_041`)

- **Date:** 2026-12-30
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, strictly `DEV`-only trajectories) + 100% Lattice-native multi-epoch campaign orchestration ([`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)).
- **Activation Gate:** Strictly **default-off (`RSI_100X_MODE=0`)** so live `meta_epoch_038 → meta_epoch_039` remains 100% bit-reproducible; enabled prospectively starting at `meta_epoch_040` via `RSI_100X_MODE=1`.

## Three-Phase 100× Upgrade Specification

1. **Phase A — 10× Capability Signal per GPU-Second (`frozen_G0` Breaker):**
   - **A1. Symmetric 2-Pass Zero-Teacher ORPO Contrastive Loss (`RSI_CONTRASTIVE_ORPO_LAMBDA=0.25`, `RSI_CONTRASTIVE_ORPO_BETA=0.15`):** Trains both `G_next` and `frozen_G0` symmetrically inside `routed_skill_trainer.py` via exact 2-pass decoupled backward (bit-identical gradients to `-log sigmoid(beta * (lp_chosen - lp_rejected))` at **1× peak VRAM**, `fail_on_truncate=True`, language-matched fences, disabled on `placebo_shuffled`) against verified-wrong `turn0_rejected` completions mined purely on `DEV` (`teacher_calls = 0`). *(Standalone offline diagnostic/multi-turn miner `contrastive_pair_miner.py` is unit-tested and staged for post-`ep41` diagnostic SFT experiments.)*
   - **A2. Verified G1/G2 Compositional Skill Library & Exact SVD 2-Parent Hierarchical LoRA Blending (`RSI_SKILL_LIBRARY_HINTS=1`, `RSI_HIERARCHICAL_LORA_MERGE=1`):** Synthesizes single-pass Tier-3+ proposals composing pairs of verified G1/G2 primitives (`compositional_skill_lib.py`) and warm-starts multi-domain clusters via **exact Frobenius-optimal rank-`r` thin-QR + `2r×2r` SVD projection** (`_load_blended_init_adapters`, zero cross-term subspace corruption, full blend provenance logged in `train_receipt.json`).
2. **Phase B — 10× Self-Hosted Meta-RSI (`M_3 → M_4+`) Breakout:**
   - **B1. Thread-Safe Verified `ca://`-Semantics `M_parent` Step Cache (`RSI_META_CA_CACHE=1`, `ca_step_cache.py`):** Atomic write-once, SHA-256 tamper-checked memoization of deterministic `M_parent` repair evaluations keyed on `(model_id, parent_digest, task_id, prompt, decode_cap, verifier_sha256, g0_text+err0_sha256)` (`lockbox` split fails closed; stats logged in `meta_eval_receipt.json`).
   - **B2. Multi-Axis Evolutionary Tournament (`RSI_META_MULTI_AXIS=1`, `RSI_META_CANDIDATES=4`, `RSI_META_ATTEMPTS=6`, `meta_tournament_bench.py`):** Dispatches 4 orthogonal mutation axes (`repair_prompt_counterexample`, `repair_schedule_annealing`, `sft_and_orpo_weighting`, `curriculum_and_warmstart`) grounded in live Mneme ALBI + VOI diagnostics. *(DEV-only hard-miss meta-bench curator `curate_dev_hard_miss_bench` is unit-tested and staged for cross-epoch `N=24` meta-eval after `ep40` verifies `K=4` multi-axis proposals.)*
3. **Phase C — 10× Wall-Clock Velocity & 100% Lattice Orchestration:**
   - **C1. 12-Attempt Local Proposer Yield Circuit-Breaker (`RSI_PROPOSER_CIRCUIT_BREAKER=1`):** Automatically shifts remaining frontier attempts to high-yield classic prompts if local verified yield (`len(verified) - ca_pool_consumed`) drops below `25%` after 12 attempts (eliminating `ep37`-style 780s collapses).
   - **C2. Strict-Clean Colab Pro Iroh CA Frontier Feeder (`workflows/iroh-colab-frontier-feeder.ncl`) + Multi-Epoch Campaign DAG (`workflows/open_ended_meta_rsi_campaign.ncl`):** Zero bash glue loops; `RSI_STOP_ON_PROMOTE` reads `epoch_final_verdict.json`; unconditional `Merge("settled")` 3-Spark `vllm_dsv41` custody restoration.

## Frozen Runtime Parameters, Compute Caps & Mandatory Pre-`ep40` Smoke Gate (`AGENTS.md §1, §6.2`)

- **Params:** `RSI_100X_MODE=1`, `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_CANDIDATES=4`, `RSI_META_ATTEMPTS=6`, `RSI_META_SCREEN_TASKS=4`, `RSI_META_VAL_TASKS=6`, `RSI_META_BUDGET_CALLS=6`, `RSI_META_REPAIR_MIN_GEN=4`, `RSI_WARMSTART_MIN_COS=0.20`, `RSI_CONTRASTIVE_ORPO_LAMBDA=0.25`, `RSI_CONTRASTIVE_ORPO_BETA=0.15`, `RSI_LOCKBOX_COHORTS=4`.
- **Mandatory Pre-`ep40` Daemon Restart & `<= 90s` Live Smoke Gate:**
  1. Force-restart Spark 2 `nemotron-trainer-daemon` (never reuse a pre-`ep40` hot container!) and verify `ready.json` reports `"trainer_capabilities": ["orpo_2pass", "svd_init_adapter_blend"]`.
  2. Run a `<= 90s` DEV-only 1-step smoke manifest on Spark 2 confirming: (a) 2-pass ORPO runs cleanly within 48G/unified VRAM with zero OOM/NaN, (b) `svd_init_adapter_blend` loads with finite delta norm, and (c) `placebo_shuffled` logs `orpo_active=false, orpo_lambda=0.0`.
- **Compute Caps (`AGENTS.md §1`):** `<= 7,200s` DEV and `<= 7,200s` VAL + conditional blind Tier-3 lockbox (`open-ended-meta-ep-5+`) per epoch (`0.0` existing-campaign `α` spent).

## Promotion, Causal Symmetry & Stop/Rollback Rules

- **Strict Causal Symmetry:** `orpo_lambda`, `orpo_beta`, `max_tokens=8192`, repair turns, and per-cluster specialist thresholds apply identically to `G_next` and `frozen_G0`.
- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`).
- **Stop / Rollback Rules:** Abort `RSI_100X_MODE=1` and roll back to `orpo_lambda=0.0` if Spark 2 exhibits any NaN/OOM/truncation fault, `mean_kl > 0.50`, or `>= 1` rolling Noble anchor loss (`anchor_gen1_tier1`, `anchor_gen2_tier2`).

## Pre-`ep43` Amendment (Driven by `ep41–ep42` DEV-Only Diagnostics)

- `ep41–ep42` confirmed live `75%` `ca://` `M_parent` cache hits (`2.9×` faster `meta_eval`: `1,416s → 494s`) and `4/4` `K=4` multi-axis screening wins over `M_3`, while DEV diagnostics on `frontier_dev.jsonl` isolated `SPEC:` prompt-echo (`example_mix`) and vague-prose specs as the cause of `0/15` DEV repairs (`STOP_DEV_NO_REPAIR_GAIN`).
- For **`meta_epoch_043 → meta_epoch_044`**: (1) enforce `E_PROP_SPEC_PROMPT_ECHO`, `E_PROP_SPEC_MISSING_PARAMS`, and `E_PROP_SPEC_MISSING_FORMULA` at proposal time (`open_ended_frontier.py`), (2) blend 1/3 compositional skill library / 1/3 single-pass Tier-3 / 1/3 classic domain prompts, and (3) raise `RSI_META_VAL_TASKS=12` (powered by our `75%`-hit `VerifiedCaStepCache`) so `K=4` screening winners have real statistical power to promote `M_3 → M_4`.

## Pre-`ep46` Guardrail Tightening (Driven by `ep44–ep45` Live 100× Telemetry)

- `ep44–ep45` validated live 2-pass ORPO (`+8W:0L`/`+11W:0L` in `ep44`, `5/5` zero-loss sweep `+2W:0L` vs `frozen_G0` in `ep45`), `100%` `ca://` cache hits (`734.4s` saved), and live circuit-breaker rescue (`13/36`), while flagging `dev_gpu_secs > 7,200s` under `RSI_META_VAL_TASKS=12` and `ep45` `mean_kl = 0.959 > 0.50`.
- For **`meta_epoch_046 → meta_epoch_047`**: tighten symmetrically to `RSI_META_VAL_TASKS=8`, `RSI_META_SCREEN_TASKS=3`, `RSI_META_CANDIDATES=3`, `RSI_META_ATTEMPTS=4`, `RSI_CONTRASTIVE_ORPO_LAMBDA=0.15`, and `RSI_MIN_KL_BETA=0.04` (keeping `DEV <= 7,200s` and `mean_kl <= 0.50` while preserving all 3 100× phases).

`Upstream Friction: OnixResearch/lattice: pre_commit.rs blanket helper fan-out -> FIXED upstream in f70cd1b35753 (66/66 tests, 0 clippy warnings, reinstalled); OnixResearch/noble-lang: tools/noble-rust-to-nssa pruned in 09a813ea (existing binary preserved), local dirty tree untouched; kiln: aspen3 503 fleet_cluster_not_leader (expired britton-desktop Tailscale node key)`
