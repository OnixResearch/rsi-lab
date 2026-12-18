# Preregistration: `Nemotron-RoutedSkill-RSI-v22` (Sprint 55, Rev 2 — Stage-0 Reconciled)

- **Date:** 2026-12-08
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` always-warm `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16` Option-2 hot-LoRA server, `0.0s` cold boots; `gb10-node-2` isolated `--network none` PyTorch trainer)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v22.ncl` executed via **`OnixResearch/lattice @ e25965be`**, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`**, and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation: Stabilizing Stage-B Search & `CG2` Gating After `5/5` Stage-A Passes (Within `4/4`-Safe `DEV <= 7,200s`)
- `v21` extended our consecutive Stage-A passing streak to **`5/5`** (`DEV_GUARD_64`: `11W:2L, +14.06 pp, p1 = 0.0112`, admitted `[0, 1, 3]`, `0` chat/coding losses, `0.0%` trunc, `0` think hits), unblocked `SAT_OK` via `--g2-per-family 12` (`c0` & `c3` each recovered `6` fixes), and delivered a `+50.0 pp` `G1` zero-shot jump on `c1` (`2/12 → 8/12` Turn-0). However, `c1` only recovered `2/4` fixes in `2` repair turns (`1` shy of `3`), leaving only `2` Stage-B clusters (`[0, 3]`), and a single `-1` flip on the `4`-task `CG2` gate (`g2_c0` `loss = 0.024`: `0W:1L` vs `G1`) triggered binding `HOLD_STAY_DEV` (`dev_secs = 6,439.8s <= 7,200s`, `0` VAL/lockbox calls spent).
- **`v22` keeps `v19`'s proven Stage-B recipe (`2.6e-4 / 0.08`, `g2_steps = 4`, interleaved replay) and `v20`'s calibrated `EVAL_CONFIRM_72` gates untouched**, adding two surgical Stage-B DEV stabilizers reconciled under Stage-0 adversarial review:
  1. **`search-stage-b` `--repair-turns 2 → 3`** (matching Stage A's `3` repair turns; `+110–150s` DEV on `~25` unresolved misses): lets strong zero-shot clusters like `c1` (`8/12` Turn-0 → `4` misses) reliably recover `>= 3` fixes so all `3` golden clusters `[0, 1, 3]` train in Stage B.
  2. **`--cg2-per-family 4 → 5` (`CG2 = 20`) + Warm Hot-LoRA `g0_cg2` Reuse (`routed_skill_v4_stage.py`):** Under `--hot-lora-parent`, `base["dev_cluster_gate_g2_16"]` already ran on the exact same always-warm `gb10-node-1:8101` process in `gate_g1`, so reusing it in `gate_stage_b` cuts `CG2` evals from `5×` to `4×` (`4 × 20 = 80` total `CG2` prompts = **`+0s` net** vs `v21`'s `5 × 16 = 80` prompts!), stabilizing `CG2` gating with zero net `CG2` DEV overhead.

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027011300`):** Excludes all **`1,608`** unique prior `v1–v21` `EVAL_CONFIRM` semantic fingerprints (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v21`), with within-`v22` split disjointness audited by `data-lab @ 2cb1f15`.
- **Splits:** `DEV_SEARCH_G1` (`80 = 20/fam`, `repair_turns = 3`, `repair_temp = 1.25`), `CG1` (`24 = 6/fam`), **`CG2` (`20 = 5/fam`)**, `DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`), **`DEV_SEARCH_G2` (`48 = 12/fam`, `v7` Tier-2, `repair_turns = 3`, `repair_temp = 1.25`)**, **`EVAL_CONFIRM_72` (`40` Tier-2 [`10/fam`] + `16` Tier-1 [`4/fam`] + `16` OOD [`8/fam`])** + `OOF_CHAT_64` + `RET_CODING_48`.
- **Training Hyperparameters (Frozen — Identical to `v19`–`v21`):**
  - `train_g1`: `6` steps × `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`, `TRAINER_MAX_SEQ_LEN = 6144`.
  - `train_stage_b`: `g2_steps = 4` (`lr = 2.6e-4`), `frozen_steps = 4` (`lr = 2.6e-4`), `grad_accum = 2`, `kl_beta = 0.08`, `preserve_replay_order = True` interleaved Tier-1-first replay for both `G2` and `frozen_G0`.
- **Hard Compute Caps & Binding Stop Rules:**
  - `DEV <= 7,200.0s` (calibrated from `v17c–v21` `budget_ledger.json` with `4 × CG2(20) = 80` prompts [`+0s` vs `v21`], `8 → 10` Stage-B jobs [`+216s`], and `3rd` repair turn [`+110–150s`]):
    - `v21` pace, `3/4` clusters (`10` jobs): **`~6,766–6,806s <= 7,200s`** (`+394–434s` margin)
    - Mean `v17c–v21` pace, `3/4` clusters (`10` jobs): **`~6,905s <= 7,200s`** (`+295s` margin)
    - `4/4` clusters (`12` jobs, `+216s`): **`~6,982–7,120s <= 7,200s`** (`+80–218s` margin, fail-closed enforced before `EVAL_CONFIRM`).
  - `VAL + 6-arm lockbox <= 7,200.0s` (identical to `v20`–`v21` `EVAL_CONFIRM_72`: `~4,264–5,254s <= 5,400s` `LOCKBOX_RESERVE_SECS = 1800s` cliff across all 4 admission regimes, including `ood_routed_g2 = 8` when Cluster 2 admits; post-lockbox `val_secs <= 7,200s` enforced fail-closed).
  - Unchanged Stage-A `g1-dev-gate`, Stage-B `>= 2` strictly upgraded clusters, **5-contrast Berger IUT `PROMOTE` gate (`α = 0.05`) on `EVAL_TIER2_40`** + calibrated `EVAL_TIER1_16` continual-retention guard (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`) + `EVAL_OOD_16 net >= 0` + `0` chat losses + `<= 1` coding loss before spending the single-use 48-task blind `environment-lab` lockbox (`expected == {}`, 2nd replay refused `E_LOCKBOX_REPLAY_REFUSED`).
