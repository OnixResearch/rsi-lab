# Preregistration: `Nemotron-RoutedSkill-RSI-v32` (Sprint 65)

- **Date:** 2026-12-09
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` always-warm `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16` Option-2 hot-LoRA server, `0.0s` cold boots; `gb10-node-2` isolated `--network none` PyTorch trainer)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v32.ncl` executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody (immune to agy session restarts), invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 45e8dd6`** (`python-algo-t2` blind single-use Path-A `K = 4` Tier-2 lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 45e8dd6`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation: Clean Seed Replication After `v31`'s `5/5` Sweep & `EVAL_TIER1_16 = 81.25%` Pass
- `v31` (`351fddb1`, Vault Note 109) validated both the `base_model`-only `B = 1` dedup fix (`0` parity flips, `instrument_ok = true`, `val_secs = 5,041.2s <= 7,200s`) and symmetric `2:1` Tier-1 replay (`EVAL_TIER1_16 = 13/16 [81.25%]`, `5W:0L vs G0`, `1W:0L vs G1`), while tying our all-time record **`G2 = 29/40 (72.5%, +35.0 pp)`** and sweeping **ALL `5/5` Berger IUT contrasts (`ALL p <= 0.0195`)** with `0` chat/coding losses.
- `v31` held solely on 1-task OOD variance (`EVAL_OOD_16: 7/16 -> 6/16`, `ood_32_net = -1`), leaving the blind `python-algo-t2` lockbox untouched (`0` calls).
- **`v32` keeps all `v31` hyperparameters and code 100% frozen and identical** on fresh disjoint seed `2027012300` (`2,328` unique prior `v1–v31` EVAL fingerprints excluded) to advance cleanly through `PROMOTE` into the blind `environment-lab @ 45e8dd6` `python-algo-t2` lockbox.

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027012300`):** Excludes all **`2,328`** unique prior `v1–v31` `EVAL_CONFIRM` semantic fingerprints (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v31`), with within-`v32` split disjointness audited by `data-lab @ 2cb1f15`.
- **Splits:** `DEV_SEARCH_G1` (`88 = 22/fam`, `repair_turns = 3`, `repair_temp = 1.25`), `CG1` (`24 = 6/fam`), `CG2` (`16 = 4/fam`, warm `g0_cg2` reuse), `DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`), `DEV_SEARCH_G2` (`48 = 12/fam`, `v7` Tier-2, `repair_turns = 3`, `repair_temp = 1.25`), `EVAL_CONFIRM_72` (`40` Tier-2 [`10/fam`] + `16` Tier-1 [`4/fam`] + `16` OOD [`8/fam`]) + `OOF_CHAT_64` + `RET_CODING_48`.
- **Evolving Artifact & Causal Controls:** Persistent LoRA skill-adapter bank (`G0_raw` → `G1` → `G2`, SHA-256 hashed and reloaded with zero human edits), tested against `frozen_G0`, `placebo_shuffled`, and `placebo_wrong_route` under the 5-contrast Berger IUT (`α = 0.05` per contrast) + `EVAL_TIER1_16` continual-retention guard + `EVAL_OOD_16` (`ood_32_net >= 0`) + `0` chat gross losses and `<= 1` coding gross loss.
- **Blind Single-Use External Lockbox (`environment-lab @ 45e8dd6`, `python-algo-t2`):** `32` independently-seeded blind Tier-2 tasks (`512` hidden tests/arm, `expected == {}`, `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay). Emits `WEIGHT_RSI_CONFIRMED` iff all preregistered blind paired gates, replay refusal, truncation `<= 5%`, `think == 0`, and `val_total_secs <= 7,200.0s` pass.
- **Training Hyperparameters (Frozen):**
  - `train_g1`: `--max-steps 7`, `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`.
  - `train_stage_b`: `--g2-steps 4 --g2-lr 2.6e-4 --frozen-steps 4 --frozen-lr 2.6e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 2`.
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s`; any `STOP_DEV` or `HOLD` unloads hot-LoRAs cleanly and spends `0` blind lockbox calls.
