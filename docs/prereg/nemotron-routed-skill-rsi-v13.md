# Preregistration: `Nemotron-RoutedSkill-RSI-v13` (Sprint 46)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v13.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`** (`ControlArm` hygiene) and **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox).
- **Upstream Friction:** `OnixResearch/lattice @ 2c661898, e25965be` (consumed natively); `OnixResearch/dots-onixos @ 69de337` (guard active); `OnixResearch/mneme` (dedicated Rising-Tide worker `e9dc026d…` active under narrow Kiln claim `1a4e38b3…` adding `mneme document import --from-file`).

## 1. Motivation from `v11` & `v12`
- `v11` (`11` steps `G1`, `lr = 2.2e-4`, `kl_beta = 0.08`, `20`/fam, `repair_turns = 3`) achieved our strongest Stage-A gain yet (**`11W : 1L`, `+31.25 pp`, `p1 = 0.003174`, `0` chat/coding losses, `0.0%` trunc**), cleared Stage B `SAT_OK` on all `4/4` clusters (`data-lab` `PASS clean = true`), and passed the Stage-B Pre-VAL Gate (`g2_c0` & `g2_c3` upgraded), missing `7,200s` DEV by just `234.8s` (`7,434.8s`).
- `v12` showed cutting Stage-A `train_g1` from `11 → 10` steps saved only `16s` while undertraining `g1_c1` at `0.50` epochs.
- `v13` restores **`v11`'s exact winning Stage-A recipe (`11` steps, `lr = 2.2e-4`, `kl_beta = 0.08`, `20`/fam, `repair_turns = 3`)** untouched and takes ALL **`~433s`** of DEV budget savings purely from Stage B (`--g2-per-family 12` [`-180s`] + `--g2-steps 7 --frozen-steps 8` [`placebo = 7`, `-253s`]), projecting **`~7,002s <= 7,200.0s`** even with **all `4/4` clusters in both stages** (`~6,580s` with 3 clusters).

## 2. Frozen Splits, Controls & Caps
- **Fresh Disjoint Corpus (`base_seed = 2027010400`):** Excludes all **`1,000`** prior `v1–v12` `EVAL_CONFIRM` tasks (`v1..v12` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`80 = 20/fam`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`48 = 12/fam` with `v7` Tier-2 set).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s` (projected `~7,002s` 4/4 worst case, `~6,580s` 3 clusters), `VAL + 6-arm blind lockbox <= 7,200.0s` (projected `~6,312s`), positive control `>= 80%`, rule-kill `<= 25%`, raw-token trunc `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%`, `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss.
