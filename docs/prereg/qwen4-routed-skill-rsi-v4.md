# Preregistration: `Qwen4-RoutedSkill-RSI-v4` (Sprint 67d)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model & Fleet:** Identical to frozen [`qwen4-routed-skill-rsi-v1.md`](qwen4-routed-skill-rsi-v1.md) (`Qwen/Qwen4-35B-A3B-FP8` on always-warm `gb10-node-1:8101` CUDA-graph hot-LoRA server; `gb10-node-2` offline `--network none` `qwen4-rsi-trainer:5.27.0`).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v4.ncl`](../../workflows/qwen4-routed-skill-rsi-v4.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (`python-algo-t2` blind single-use lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 77fc1a0`, `mneme @ 15eb7283`, `inference-lab @ e751978` all clean on `main`).

## 1. Motivation: Matching Canonicalized-SFT Step Budget to Qwen4's Sweet-Spot KL Regime After `v3` (`STOP_DEV`, `0.0s` VAL Spent)
- `Qwen4-RoutedSkill-RSI-v3` (`b14dccbb`) ran `16/16` Lattice nodes cleanly (`dev_worker_secs = 2,155.26s`, `val_worker_secs = 0.0s`, `eval_confirm_peeked = false`, `lockbox_calls = 0`, hot-LoRAs cleanly unloaded) and confirmed that symmetric zero-teacher `--canonicalize-sft-code` completely removed repair-prose contamination and sped up training by **36%** (`9.54 s/step` vs `14.97 s/step`, `total_train_secs = 200.36s`), while driving `search_g1` to `82/88 (93.2%)` (`46` turn-0 + `36/42 [85.7%]` recovered, `trunc = 0.68%`, `think = 0`, `distinct = 1.0`).
- However, because prose-free code-only SFT carries ~2× denser token gradients per step, running `7` steps at `lr = 2.6e-4` over-sharpened every cluster (`final_loss = 0.0648 / 0.0915 / 0.0870`, `mean_kl = 0.0123–0.0158`, `delta_frob = 1.10–1.25` vs `v2`'s sweet-spot `mean_kl = 0.005–0.010` that gained `+16W:2L, p = 0.000656`). On `v3`'s unusually high `G0_raw` guard baseline (`42/64 = 65.6%`), `G1` gained `42/64 → 47/64` (`+8W:3L, +7.812 pp`), missing `p < 0.10` by one task (`p = 0.113281`, `guard_ok = false`, `0` chat/coding losses).
- **`Qwen4-RoutedSkill-RSI-v4` keeps `--canonicalize-sft-code` ON and calibrates ONLY the step/LR schedule to Qwen4's canonicalized sweet-spot (`mean_kl ≈ 0.006–0.009`):**
  - `train_g1`: `--max-steps 5 --grad-accum 2 --lr 2.0e-4 --kl-beta 0.08 --max-train-loss 0.35`.
  - `train_stage_b`: `--g2-steps 4 --g2-lr 1.6e-4 --frozen-steps 4 --frozen-lr 2.2e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 2` (gentle warm-start `G1 → G2` refinement while `frozen_G0` stays un-handicapped at `2.2e-4`).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Seed (`base_seed = 2027030400`):** Excludes `100%` of prior `v1..v33_g3` + `qwen4_v1..v3` `EVAL_CONFIRM` manifests (`2,688` excluded fingerprints, audited `0`-leak by `data-lab @ 2cb1f15`).
- **All splits, Berger IUT 5-contrast gates, retention gates, `DEV <= 7,200s` & `VAL + lockbox <= 7,200s` (`LOCKBOX_RESERVE_SECS = 2,500s`) caps, and blind `environment-lab @ 77fc1a0` `python-algo-t2` lockbox contract remain identical to `qwen4-routed-skill-rsi-v1.md`.**
