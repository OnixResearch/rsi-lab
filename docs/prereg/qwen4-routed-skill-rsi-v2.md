# Preregistration: `Qwen4-RoutedSkill-RSI-v2` (Sprint 67b)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model & Fleet:** Identical to frozen [`qwen4-routed-skill-rsi-v1.md`](qwen4-routed-skill-rsi-v1.md) (`Qwen/Qwen4-35B-A3B-FP8` on always-warm `gb10-node-1:8101` CUDA-graph hot-LoRA server; `gb10-node-2` offline `--network none` `qwen4-rsi-trainer:5.27.0`).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v2.ncl`](../../workflows/qwen4-routed-skill-rsi-v2.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (`python-algo-t2` blind single-use lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 77fc1a0`, `mneme @ 15eb7283`, `inference-lab @ e751978` all clean on `main`).

## 1. Motivation: Clean 1-Parameter Calibration After `Qwen4-RoutedSkill-RSI-v1` (`HOLD_STAY_DEV`, `0.0s` VAL, `+7W:0L` on Single `G1` Adapter)
- `Qwen4-RoutedSkill-RSI-v1` (`88a6c1fb`) ran `16/16` Lattice nodes with `0` failures (`dev_worker_secs = 2,081.55s`, `val_worker_secs = 0.0s`, `eval_confirm_peeked = false`, `lockbox_calls = 0`, hot-LoRAs cleanly unloaded) and demonstrated immediate zero-teacher weight internalization on `Qwen/Qwen4-35B-A3B-FP8`:
  - `search_g1`: `60/88 (68.2%)` zero-shot + **`20/28 (71.4%)` self-recoveries** (`80/88 = 90.9%` total, `421.21s`, `trunc = 0.72%`, `think = 0`, `distinct = 1.0`, `teacher_calls = 0`).
  - `train_G1`: `step0_max_lp_diff = 0.0`, `68` BF16 LoRA modules (`3.69M` params), `11.63 s/step` (`grad_accum = 2`), `total_elapsed = 609.47s`, `mean_kl = 0.008–0.012`, `delta_frob = 1.09–1.18`.
  - **`DEV_GUARD_64` (`B = 1`):** From **`g1_c1` alone (`16` routed tasks)**, `G1` jumped **`35/64 (54.7%) → 42/64 (65.6%)` = `+7W : 0L (+10.94 pp, p = 0.007812)`**, passing `guard_ok`, `difficulty_ok` (`54.7%` T1 / `25.0%` T2), `retention_ok` (`0` chat / `0` coding losses), `instrument_ok` (`trunc = 0.0`, `think = 0`, `reload_max_diff = 0.0`), and `route_ok` (`100%`).
  - **Sole reason for `STOP_DEV` (`admitted_ok = false`, `1 < 2`):** All 3 trained adapters passed `CG1` accuracy (`g1_c1: +1W:0L`, `g1_c2: +1W:0L`, `g1_c3: +1W:1L net=0`), but `g1_c2` (`final_loss = 0.3726`) and `g1_c3` (`final_loss = 0.3557`) were rejected solely by Nemotron's `--max-train-loss 0.25` threshold (tuned for Nemotron's 131K vocab rather than Qwen4's 248K tiktoken vocab).
- **`Qwen4-RoutedSkill-RSI-v2` changes ONLY ONE parameter** — raising `--max-train-loss 0.25 → 0.50` in Node 2 (`train-and-gate-g1`) — on a fresh disjoint seed (`base_seed = 2027030200`) excluding `100%` of `v1..v33_g3` **and** `qwen4_routed_skill_rsi_v1` `EVAL_CONFIRM` manifests (`2,544` excluded prior fingerprints).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Identical to `qwen4-routed-skill-rsi-v1.md` §3–§4** with:
  - `base_seed = 2027030200` (`2,544` prior EVAL fingerprints excluded, audited `0`-leak by `data-lab @ 2cb1f15`).
  - `train_g1`: `--max-steps 7 --grad-accum 2 --lr 2.6e-4 --kl-beta 0.08 --max-train-loss 0.50`.
  - `train_stage_b`: `--g2-steps 4 --g2-lr 2.6e-4 --frozen-steps 4 --frozen-lr 2.6e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 2`.
  - **Empirical Budget Projection (Updated with Live `v1` Timing):** `search_g1 (421s) + train_g1 (624s) + gate_g1 (1,440s) + search_stage_b (~550s) + train_stage_b (~750s) + gate_stage_b (~180s) ≈ 3,965s DEV <= 7,200s`; `VAL + lockbox ≈ 5,241s (3 clusters) / 6,186s (4 clusters) <= 7,200s` with `LOCKBOX_RESERVE_SECS = 2,500.0s`.
  - **Binding Stop Rules:** Any `STOP_DEV` or `HOLD` unloads hot-LoRAs cleanly and spends `0` blind lockbox calls.
