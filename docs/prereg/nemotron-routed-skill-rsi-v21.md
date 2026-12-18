# Preregistration: `Nemotron-RoutedSkill-RSI-v21` (Sprint 54)

- **Date:** 2026-12-08
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` always-warm `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16` Option-2 hot-LoRA server, `0.0s` cold boots; `gb10-node-2` isolated `--network none` PyTorch trainer)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v21.ncl` executed via **`OnixResearch/lattice @ e25965be`**, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`**, and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation: Eliminating the `10`-Task `DEV_SEARCH_G2` `G1` Saturation Cliff (`--g2-per-family 10 → 12`)
- `v20` achieved our **`4/4` consecutive Stage-A pass** (`DEV_GUARD_64`: `12W:3L, +14.06 pp, p1 = 0.0176`, admitted `[0, 1, 3]`, all `4/4` clusters converged `0.077–0.142`, `0` chat/coding losses, `0.0%` trunc, `0` think hits), then held cleanly at Stage-B search (`HOLD_STAY_DEV`, `0` EVAL peeks, `0` lockbox calls spent) **solely because `G1` was too strong zero-shot on `10` Tier-2 tasks/family**: `c0` solved `8/10` Turn-0 (`2/2` fixes) and `c1` solved `7/10` Turn-0 (`2/3` fixes), each missing `MIN_RECOVERED_MISSES_PER_CLUSTER = 3` by `1` task.
- **`v21` keeps `v20`'s EXACT codebase (`170c6416`, `18/18` tests `PASS`) and `v19`'s proven Stage-B recipe (`2.6e-4 / 0.08`, `g2_steps = 4`, interleaved replay) with ZERO code changes**, making a single surgical change:
  - Raise **`--g2-per-family 10 → 12`** (`DEV_SEARCH_G2 = 48` tasks instead of `40`), so even `70%–75%` zero-shot `G1` accuracy leaves `3–4` misses per family for Stage-B training (`+~130s` DEV cost on `v20`'s `4,387s` pre-train DEV pace → projected `~6,410–6,790s <= 7,200s` DEV total, and `~6,720–7,100s <= 7,200s` even if `4/4` clusters train).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027011200`):** Excludes all **`1,536`** unique prior `v1–v20` `EVAL_CONFIRM` semantic fingerprints (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v20`), with within-`v21` split disjointness audited by `data-lab @ 2cb1f15`.
- **Splits:** `DEV_SEARCH_G1` (`80 = 20/fam`, `repair_turns = 3`, `repair_temp = 1.25`), `CG1` (`24 = 6/fam`), `CG2` (`16 = 4/fam`), `DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`), **`DEV_SEARCH_G2` (`48 = 12/fam`, `v7` Tier-2, `repair_turns = 2`, `repair_temp = 1.25`)**, **`EVAL_CONFIRM_72` (`40` Tier-2 [`10/fam`] + `16` Tier-1 [`4/fam`] + `16` OOD [`8/fam`])** + `OOF_CHAT_64` + `RET_CODING_48`.
- **Training Hyperparameters (Frozen — Identical to `v19` & `v20`):**
  - `train_g1`: `6` steps × `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`, `TRAINER_MAX_SEQ_LEN = 6144`.
  - `train_stage_b`: `g2_steps = 4` (`lr = 2.6e-4`), `frozen_steps = 4` (`lr = 2.6e-4`), `grad_accum = 2`, `kl_beta = 0.08`, `preserve_replay_order = True` interleaved Tier-1-first replay for both `G2` and `frozen_G0`.
- **Hard Compute Caps & Binding Stop Rules:**
  - `DEV <= 7,200.0s` (calibrated from `v17c–v20`: `~6,410–6,790s` for `3/4` clusters, `~6,720–7,100s` for `4/4` clusters, fail-closed enforced before `EVAL_CONFIRM`).
  - `VAL + 6-arm lockbox <= 7,200.0s` (identical to `v20` `EVAL_CONFIRM_72`: `~4,264–5,254s <= 5,400s` `LOCKBOX_RESERVE_SECS = 1800s` cliff across all 4 admission regimes, including `ood_routed_g2 = 8` when Cluster 2 admits; post-lockbox `val_secs <= 7,200s` enforced fail-closed).
  - Unchanged Stage-A `g1-dev-gate`, Stage-B `>= 2` strictly upgraded clusters, **5-contrast Berger IUT `PROMOTE` gate (`α = 0.05`) on `EVAL_TIER2_40`** + calibrated `EVAL_TIER1_16` continual-retention guard (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`) + `EVAL_OOD_16 net >= 0` + `0` chat losses + `<= 1` coding loss before spending the single-use 48-task blind `environment-lab` lockbox (`expected == {}`, 2nd replay refused `E_LOCKBOX_REPLAY_REFUSED`).
