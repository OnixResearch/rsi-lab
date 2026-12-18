# Preregistration: `Qwen4-RoutedSkill-RSI-v6` (Sprint 67f)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model & 3-Spark Fleet:** Identical to [`qwen4-routed-skill-rsi-v5.md`](qwen4-routed-skill-rsi-v5.md) (`Qwen/Qwen4-35B-A3B-FP8` served on identical bit-exact always-warm `gb10-node-1:8101` + `gb10-node-3:8101`; `gb10-node-2` offline `--network none` `qwen4-rsi-trainer:5.27.0`).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v6.ncl`](../../workflows/qwen4-routed-skill-rsi-v6.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (`python-algo-t2` blind single-use lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 77fc1a0`, `mneme @ 15eb7283`, `inference-lab @ e751978` all clean on `main`).

## 1. Motivation After `v5` (`HOLD`, `EVAL_TIER2_40 G2 vs G0 = +22.5 pp, p = 0.0059`, `0` Lockbox Calls)
- `Qwen4-RoutedSkill-RSI-v5` (`c64b3336`) validated BOTH the Qwen4 `apply_chat_template` + `<|im_end|>` train/eval parity fix and our 3-Spark parallel fleet (`89 min` wall-clock, `dev_worker_secs = 4,043.06s <= 7,200s`, `val_worker_secs = 3,469.67s <= 7,200s`, `0.0%` trunc, `0` think hits, `0` chat/coding/OOD regressions):
  - `Stage A (G0 → G1)`: admitted all 3 trained clusters (`g1_c1 +4W:1L`, `g1_c2 +3W:0L`, `g1_c3 +2W:0L`), lifted `DEV_GUARD_64` `38/64 → 48/64` (`+15.63 pp, p = 0.0262`), and transferred to **`16/16 (100.0%)`** on held-out `EVAL_TIER1_16` and **`25/40 (62.5%)`** (`+20.0 pp`) zero-shot on held-out `EVAL_TIER2_40`.
  - `EVAL_TIER2_40`: `G2` beat `G0_raw` (`26/40 vs 17/40`, **`+10W:1L, p = 0.005859`**) and `placebo_wrong_route` (`26/40 vs 16/40`, **`+10W:0L, p = 0.000977`**), cleanly passing `2/5` Berger IUT contrasts plus continual Tier-1 retention (`+4W:0L` vs `G0`), OOD (`net = 0`), chat (`0` losses), and coding (`0` losses).
- **Two exact, DEV-identified causes of `v5`'s `HOLD` on the remaining 3 Stage-B contrasts (`G2 vs G1`, `G2 vs frozen_G0`, `G2 vs placebo_shuffled`):**
  1. **Under-powered Stage-B step budget:** `--g2-steps 4 --g2-lr 1.6e-4 --replay-t1-ratio 2` exposed each `G2` adapter to only **4 Tier-2 examples** (`grad_accum=2`, half replay), barely moving off `G1` (`25/40 → 26/40`) and leaving `G1`-warm-started `placebo_shuffled` (`4` noisy steps) stuck right at `G1` (`26/40`).
  2. **Spurious `CG2` `B=12` jitter on un-admitted `G1` Cluster 0:** Because `0 not in r1.admitted_clusters`, `G1` fell back to `base_model` on Cluster 0, yet `routed_skill_v4_stage.py` compared `g2_c0` against a separate `B=12` `g1_cg2_ev` run instead of `g0_ok`, rejecting `g2_c0` (`net_vs_g0 = +1`, `net_vs_g1 = -1`) and leaving `G2` routing only `30/40` tasks while `frozen_G0` routed `40/40` (including `+3W:0L` on Cluster 0).
- **Surgical `v6` Fixes:**
  1. Keep `Stage A` (`train_g1`: `--max-steps 6 --grad-accum 2 --lr 2.0e-4 --kl-beta 0.08 --max-train-loss 0.35`) **100% unchanged** from `v5`.
  2. Double Stage-B Tier-2 signal cleanly: **`train_stage_b --g2-steps 8 --g2-lr 2.0e-4 --frozen-steps 8 --frozen-lr 2.2e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 1`** (equalized `8`-step budget for both `G2` and un-handicapped `frozen_G0`, giving `G2` 2× more steps and `1:1` Tier-1 replay so `G2` genuinely moves past `G1` while `placebo_shuffled` takes 8 deranged steps and separates downward!).
  3. Fix `routed_skill_v4_stage.py` so un-admitted `G1` clusters reuse `g0_ok` identically in `cluster_gate_g2` (no `B=12` self-contradiction on Cluster 0).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Seed (`base_seed = 2027030600`):** Excludes `100%` of prior `v1..v33_g3` + `qwen4_v1..v5` `EVAL_CONFIRM` manifests (`2,832` excluded fingerprints, audited `0`-leak by `data-lab @ 2cb1f15`).
- **All splits, Berger IUT 5-contrast gates, retention gates, `DEV <= 7,200s` & `VAL + lockbox <= 7,200s` (`LOCKBOX_RESERVE_SECS = 2,500s`) caps, and blind `environment-lab @ 77fc1a0` `python-algo-t2` lockbox contract remain identical to `qwen4-routed-skill-rsi-v1.md`.**
