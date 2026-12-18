# Preregistration: `Nemotron-RoutedSkill-RSI-v15` (Sprint 48)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v15.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox), and **`OnixResearch/mneme @ 15eb7283`** (`--from-file`).
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation from `v14`
- `v14b` proved balanced **`grad_accum = 2`** (`6` `[pos + replay]` paired steps, `lr = 2.6e-4, kl_beta = 0.08`) completely eliminated batch-size-1 regression on converged clusters: `g1_c0` (`loss = 0.068`, `6/8 → 8/8 [2W:0L]`) + `g1_c1` (`loss = 0.142`, `1/8 → 6/8 [5W:0L]`) delivered **`7W : 0L` (`p = 0.0078`)** with `0` chat/coding losses.
- Every single loss in `v14b` (`1W : 3L`) came from unconverged `g1_c2` (`final_loss = 0.385`), which slipped through `CG1` on a `0W:0L` tie. Across `v11–v14b`, `final_loss <= 0.25` separated winning adapters from regressing ones with **100% accuracy**.
- `v15` adds **`--max-train-loss 0.25`** to Stage-A cluster admission alongside balanced `grad_accum = 2` (`6` Stage-A / `3-4-3` Stage-B steps) and trims search sizes cleanly (`--g1-per-family 18`, `--g2-per-family 10`) so **both 3-cluster (`~6,700s`) and 4-cluster (`~6,954s`) full runs sit comfortably inside `DEV <= 7,200.0s`**.

## 2. Frozen Splits, Controls & Caps
- **Fresh Disjoint Corpus (`base_seed = 2027010600`):** Excludes all **`1,160`** prior `v1–v14b` `EVAL_CONFIRM` tasks (`v1..v14b` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`72 = 18/fam`, `repair_turns = 3`, `repair_temp = 1.15`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`40 = 10/fam`, `v7` Tier-2 set, `repair_turns = 2`, `repair_temp = 1.15`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s` (projected `~6,700s` typical / `~6,954s` 4/4 worst case), `VAL + 6-arm lockbox <= 7,200.0s` (projected `~6,312s`), positive control `>= 80%`, rule-kill `<= 25%`, raw-token trunc `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%`, `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss.
