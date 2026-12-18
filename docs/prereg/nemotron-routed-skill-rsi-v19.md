# Preregistration: `Nemotron-RoutedSkill-RSI-v19` (Sprint 52)

- **Date:** 2026-12-08
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` always-warm `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16` Option-2 hot-LoRA server, `0.0s` cold boots; `gb10-node-2` isolated `--network none` PyTorch trainer)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v19.ncl` executed via **`OnixResearch/lattice @ e25965be`**, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`**, and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation: Combining `v17c`'s Proven Stage-B Gain with `v18`'s Interleaved Replay & VAL Headroom
- `v17c` (`g2_lr = 2.6e-4, kl_beta = 0.08`) achieved `G0 = 14/40 (35.0%) → G1 = 19/40 (47.5%) → G2 = 26/40 (65.0%, +30.0 pp)` on fresh `EVAL_TIER2_40`, passing `4/5` Berger IUT contrasts including causal **`G2 > frozen_G0` (`13W:4L, p1 = 0.0245`)** and `G2 > G0` (`16W:4L, p1 = 0.0059`), held only on Tier-1 replay forgetting (`0W:4L`) and `G2 vs G1` (`12W:5L, p1 = 0.0717`, 1 task shy).
- `v18` proved `preserve_replay_order = True` Tier-1-first interleaved replay cut Tier-1 forgetting (`0W:4L → 0W:1L`) and deduplicated same-server `B = 1` eval cut `VAL eval_stage_b` to `3,948.6s` (`54.2 min` blind-lockbox headroom!), while isolating that lowering `g2_lr` (`2.6e-4 → 1.8e-4`) + raising `kl_beta` (`0.08 → 0.12`) over-damped Stage B (`G2 = 13/32`, only `3W:1L` vs `G0`).
- **`v19` combines the exact proven winners with ZERO code changes:** restore `v17c`'s **`g2_lr = 2.6e-4, frozen_lr = 2.6e-4, kl_beta = 0.08`** (`g2_steps = 4, frozen_steps = 4`) while keeping `v18`'s **`preserve_replay_order = True` `[T1, T2, T1, T2]` interleaved replay** + deduplicated `VAL` headroom + restored **`EVAL_TIER2_40`** (`10/fam = 40` tasks for stronger `G2 vs G1` power!).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027011000`):** Excludes all **`1,392`** unique prior `v1–v18` `EVAL_CONFIRM` semantic fingerprints (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v18`), with within-`v19` split disjointness audited by `data-lab @ 2cb1f15`.
- **Splits:** `DEV_SEARCH_G1` (`80 = 20/fam`, `repair_turns = 3`, `repair_temp = 1.25`), `CG1` (`24 = 6/fam`), `CG2` (`16 = 4/fam`), `DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`), `DEV_SEARCH_G2` (`40 = 10/fam`, `v7` Tier-2, `repair_turns = 2`, `repair_temp = 1.25`), **`EVAL_CONFIRM_72` (`40` Tier-2 [`10/fam`] + `16` Tier-1 [`4/fam`] + `16` OOD [`8/fam`])** + `OOF_CHAT_64` + `RET_CODING_48`.
- **Training Hyperparameters (Frozen):**
  - `train_g1`: `6` steps × `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`, `TRAINER_MAX_SEQ_LEN = 6144`.
  - `train_stage_b`: `g2_steps = 4` (`lr = 2.6e-4`), `frozen_steps = 4` (`lr = 2.6e-4`), `grad_accum = 2`, `kl_beta = 0.08`, `preserve_replay_order = True` interleaved Tier-1-first replay for both `G2` and `frozen_G0`.
- **Hard Compute Caps & Binding Stop Rules:**
  - `DEV <= 7,200.0s` (empirically measured in `v18` at identical `g2_steps = 4`: **`~6,594s <= 7,200s`**).
  - `VAL + 6-arm lockbox <= 7,200.0s` (empirically calibrated from `v18` `3,949s` + `+700–1,190s` for `EVAL_TIER2` `32 → 40` = **`~4,650–5,140s <= 5,400s`** `LOCKBOX_RESERVE_SECS = 1800s` cliff, leaving `~2,060–2,550s` for the 48-task blind `environment-lab` lockbox; post-lockbox `val_secs <= 7,200s` enforced fail-closed).
  - Unchanged Stage-A `g1-dev-gate`, Stage-B `>= 2` upgraded clusters, 5-contrast Berger IUT `PROMOTE` gate (`α = 0.05`) + `EVAL_TIER1_16` non-regression + `0` chat losses + `<= 1` coding loss before spending the single-use blind `environment-lab` lockbox.
