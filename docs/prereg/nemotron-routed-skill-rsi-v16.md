# Preregistration: `Nemotron-RoutedSkill-RSI-v16` (Sprint 49)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v16.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox), and **`OnixResearch/mneme @ 15eb7283`** (`--from-file`).
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation from `v14–v15`
- Balanced **`grad_accum = 2`** + `kl_beta = 0.08` + `--max-train-loss 0.25` solved training stability (`v14` & `v15` reproduced `c0 loss = 0.068/0.062`, `c1 loss = 0.142/0.141`, zero collapses, `0` chat/coding losses).
- `v15` proved the remaining Stage-A bottleneck was a **mathematical power ceiling on Tier-1 `DEV_GUARD_32`**: Tier-1 `bitpack` averaged `83.3%` baseline `G0` (`7/8`), leaving only `5` unsolved tasks across `2` admitted clusters — making `exact_mcnemar_p1 <= 0.05` (`>= 5W:0L`) mathematically unreachable without `100%` perfection.
- `v16` moves **`DEV_GUARD_32` to Tier-2 (`--guard-tier 2`, `32 = 8/fam` where `G0` sits at `25%–38%` = `~20–24` unsolved tasks of headroom)** and raises **`CG1` from `4 → 6` tasks/cluster (`--cg1-per-family 6`)**, directly testing Tier-1 → Tier-2 zero-shot transfer with `4×` higher statistical power before Stage B!

## 2. Frozen Splits, Controls & Caps
- **Fresh Disjoint Corpus (`base_seed = 2027010700`):** Excludes all **`1,240`** prior `v1–v15` `EVAL_CONFIRM` tasks (`v1..v15` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`72 = 18/fam`, `repair_turns = 3`, `repair_temp = 1.15`), `DEV_CLUSTER_GATE_G1` (`24 = 6/fam`), `DEV_CLUSTER_GATE_G2` (`16 = 4/fam`), `DEV_GUARD_32` (`32 = 8/fam`, **Tier-2**), `DEV_SEARCH_G2` (`40 = 10/fam`, `v7` Tier-2 set, `repair_turns = 2`, `repair_temp = 1.15`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s` (projected `~6,641s` 3 clusters / `~6,895s` 4 clusters), `VAL + 6-arm lockbox <= 7,200.0s` (projected `~6,312s`), positive control `>= 80%`, rule-kill `<= 25%`, raw-token trunc `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%`, `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss.
