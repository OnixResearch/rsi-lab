# Preregistration: `Qwen4-RoutedSkill-RSI-v8` (Sprint 68 — Tier-2 → Tier-3 Frontier Difficulty Ladder)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model & 3-Spark Fleet:** Identical to [`qwen4-routed-skill-rsi-v7.md`](qwen4-routed-skill-rsi-v7.md) (`Qwen/Qwen4-35B-A3B-FP8` served on identical bit-exact always-warm `gb10-node-1:8101` + `gb10-node-3:8101`; `gb10-node-2` offline `--network none` `qwen4-rsi-trainer:5.27.0`).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v8.ncl`](../../workflows/qwen4-routed-skill-rsi-v8.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (**`python-algo-t3`** blind single-use lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`environment-lab @ 77fc1a0` already ships `seal/export/grade-python-algo-t3-*` natively; `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283`, `inference-lab @ e751978` all clean on `main`).

## 1. Motivation: Matching Difficulty Band to Qwen4's Frontier Capability (`--ladder t2_to_t3`)
- In `Qwen4-RoutedSkill-RSI-v7` (`38e7a3e5`, Vault Note 113), `G2` jumped to **`28/40 (70.0%)`** on held-out Tier-2, decisively beating `G0_raw` (`+11W:3L, p = 0.0287`), `placebo_shuffled` (`+9W:1L, p = 0.0107`), and `placebo_wrong_route` (`+13W:1L, p = 0.0009`), with `G2 > G1` at `+8W:2L (p = 0.0547)` and `EVAL_TIER1_16 = 13/16 (81.2%)` (`0` chat/coding/OOD losses).
- However, `Qwen4-35B-A3B-FP8` is **3.3× stronger** out-of-the-box on Tier-2 (`50.0%` base) than `Nemotron-3.5-Lightning` was (`15.0%` base in `v32`), allowing single-hop `frozen_G0` to recover `45/48 (93.8%)` of Tier-2 DEV directly (`29` recoveries across all 4 clusters) and hit `33/40 (82.5%)` while starving `G1 → G2` down to `14` recoveries across 3 clusters.
- **Pre-GPU Live DEV Difficulty-Band Calibration (`AGENTS.md §6 Clause 3`):**
  - Probed `Qwen4 G0_raw` on `32` fresh DEV `RS33_TIER3_FAMILIES` (`pos_ctrl = 32/32`, `rule_kill = 0.000`, `trunc = 0.000`, `think = 0`):
    - **Overall `G0_raw = 9/32 (28.1%)`** — squarely in the ideal `[15%, 35%]` multi-generation headroom band!
    - Per-family: `rs33_t3_bitpack_keysched = 7/8 (87.5%)`, **`rs33_t3_parity_heat_dijkstra = 0/8 (0.0%)`**, **`rs33_t3_sliding_triphase_pos = 1/8 (12.5%)`**, **`rs33_t3_dp_quad_triphase = 1/8 (12.5%)`** (`8.3%` mean across the 3 hard families!).
- **Sprint 68 (`v8`) Ladder Shift (`--ladder t2_to_t3`):**
  1. **Stage A (`G0 → G1`):** Runs on **`RS7_TIER2_FAMILIES`** (`G0_raw ≈ 42%–50%`, dead center of `[15%, 70%]`) with **`train_g1 --max-steps 8 --grad-accum 2 --lr 2.0e-4 --kl-beta 0.08 --max-train-loss 0.35`** (matching the 8-step recipe that drove Qwen4 to `82.5%` on Tier-2 in `v7`!).
  2. **Stage B (`G1 → G2`):** Runs on **`RS33_TIER3_FAMILIES`** (`G0_raw = 28.1%`, `0%/12.5%/12.5%` on Clusters 1, 2, 3) with **`train_stage_b --g2-steps 8 --g2-lr 2.0e-4 --frozen-steps 8 --frozen-lr 2.2e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 1`** (symmetric un-handicapped `frozen_G0`), plus `CG1 = 8`/cluster, `CG2 = 6`/cluster, and `CG2` un-admitted Cluster-0 parity fix.
  3. **Blind Single-Use External Lockbox:** Runs natively on **`environment-lab @ 77fc1a0` `--lockbox-prefix python-algo-t3`** (`32` blind Tier-3 tasks, `512` hidden tests/arm, `expected == {}`, 2nd replay refused).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Seed (`base_seed = 2027030800`):** Excludes `100%` of prior `v1..v33_g3` + `qwen4_v1..v7` `EVAL_CONFIRM` manifests (audited `0`-leak by `data-lab @ 2cb1f15`).
- **All confirmatory split sizes (`EVAL_TIER3_40`, `EVAL_TIER2_16`, `EVAL_OOD_16`, `OOF_CHAT_64`, `RET_CODING_48`), Berger IUT 5-contrast gates, retention gates, `DEV <= 7,200s` & `VAL + lockbox <= 7,200s` (`LOCKBOX_RESERVE_SECS = 2,500s`) caps, and blind `environment-lab` lockbox contract remain identical to `qwen4-routed-skill-rsi-v1.md`.**
