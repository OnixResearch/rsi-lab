# Preregistration: `Nemotron-RoutedSkill-RSI-v14` (Sprint 47)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v14.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`** (`ControlArm` hygiene), **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox), and **`OnixResearch/mneme @ 15eb7283`** (`--from-file` durable archiving).
- **Upstream Friction:** `none` (all upstream labs & tools clean on `main`).

## 1. Motivation from `v11` & `v13`
- Direct A/B contrast between `v11` (`11W : 1L`, `g1_c1 loss = 0.052`) and `v13` (`1W : 4L`, `g1_c1 loss = 0.252`) using **identical Stage-A hyperparameters** isolated **`grad_accum = 1` (single-sample AdamW updates)** as the root cause of seed-to-seed variance: one noisy `temp = 1.05` repaired solution on the final step can yank a 30B LoRA adapter off-manifold.
- `routed_skill_trainer.py` already natively constructs balanced **`[pos, replay]` paired micro-batches** whenever `grad_accum >= 2`, averaging every recovered-miss gradient with an in-cluster self-solved replay gradient on every single optimizer step.
- `v14` switches both Stage A and Stage B to **`--grad-accum 2`** (`6` balanced `[pos, rep]` steps in Stage A at `lr = 2.6e-4, kl_beta = 0.08` = `12` passes/cluster; `3 / 4 / 3` balanced `[pos, rep]` steps in Stage B for `G2 / frozen_G0 / placebo` at `lr = 2.6e-4, kl_beta = 0.08` = `80` passes across 4 clusters), cutting gradient variance while fitting **all 4/4 clusters cleanly inside `DEV <= 7,200.0s`** (`~6,898s` 4/4 worst case, `~6,450s` for 3 clusters).

## 2. Frozen Splits, Controls & Caps
- **Fresh Disjoint Corpus (`base_seed = 2027010500`):** Excludes all **`1,080`** prior `v1–v13` `EVAL_CONFIRM` tasks (`v1..v13` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`80 = 20/fam`, `repair_turns = 3`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`48 = 12/fam`, `v7` Tier-2 set, `repair_turns = 2`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s` (projected `~6,898s` 4/4 worst case), `VAL + 6-arm lockbox <= 7,200.0s` (projected `~6,312s`), positive control `>= 80%`, rule-kill `<= 25%`, raw-token trunc `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%`, `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss.
- **Pre-Train Amendment (2026-12-07 15:42 EST, zero training/DEV_GUARD/VAL touched):** Initial `search-g1` (`repair_turns = 3`, `repair_temp = 1.05`, `696.0s`) hit `distinct_ratio = 0.8931 < 0.90` (`0.0%` trunc, `0` think hits, `37 + 28 = 65/80` solved) and halted cleanly before any weight updates; bumped `--repair-temp` to `1.15` for fresh re-run in `data/evidence/routed_skill_rsi_v14b` (preserving `routed_skill_rsi_v14` intact on disk).
