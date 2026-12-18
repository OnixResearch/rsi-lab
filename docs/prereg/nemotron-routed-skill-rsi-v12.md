# Preregistration: `Nemotron-RoutedSkill-RSI-v12` (Sprint 45)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v12.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`** (`ControlArm` hygiene) and **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox).
- **Upstream Friction:** `OnixResearch/lattice @ 2c661898, e25965be` (consumed natively); `OnixResearch/dots-onixos @ 69de337` (doc-filter guard polish active); `OnixResearch/mneme` (`document import` path ergonomics still blocked by another session's Kiln claim `ec1f047d…`).

## 1. Motivation from `v11`
- `v11` passed **every single scientific DEV gate** — achieving a record Stage-A `DEV_GUARD_32` jump **`15/32 (46.9%) → 25/32 (78.1%)` (`11W : 1L`, `+31.25 pp`, `p1 = 0.003174`, `0` chat/coding losses, `0.0%` trunc)**, Stage-B `SAT_OK` across all `4/4` clusters (`data-lab @ 2cb1f15` `PASS clean = true`, `0` warnings), and Stage-B Pre-VAL Gate pass (`g2_c0` & `g2_c3` upgraded, `placebo exec_pass_rate = 0.0`).
- Because *all `4/4` clusters* trained in both Stage A and Stage B (`12` Stage-B adapters = `104` steps), `v11` exceeded the hard `7,200.0s` DEV cap by just **`234.8s`** (`7,434.8s`) strictly before `EVAL_CONFIRM` (`val_secs = 0.0s`, `0` lockbox calls).
- `v12` keeps `v11`'s entire winning Stage-A anti-starvation + anti-overfit recipe (`20`/fam, `repair_turns = 3`, `repair_temp = 1.05`, `kl_beta = 0.08`) intact and trims **`~441s`** honestly from `DEV`:
  1. `search_stage_b`: `--g2-per-family 12` (`48` tasks vs `56`, `-180s`; `v11` produced `4–8` fixes/cluster so `12`/fam comfortably preserves `>= 3`/cluster).
  2. `train_stage_b`: `--g2-steps 7 --frozen-steps 8` (`placebo = 7`, `88` total steps vs `104`, `-211s`, `lr = 2.25e-4`).
  3. `train_g1`: `--max-steps 10 --lr 2.25e-4` (vs `11`, `-50s`).

## 2. Frozen Splits, Controls & Caps
- **Fresh Disjoint Corpus (`base_seed = 2027010300`):** Excludes all **`920`** prior `v1–v11` `EVAL_CONFIRM` tasks (`v1..v11` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`80 = 20/fam`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`48 = 12/fam` with `v7` Tier-2 set: `rs4_t2_bitpack_acc_nibble`, `rs4_t2_parity_hard_cost`, `rs7_t2_sliding_triphase`, `rs4_t2_dp_decay`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
- **Hard Compute Caps & Binding Stop Rules:**
  - `DEV <= 7,200.0s` (projected `~6,990s` even with `4/4` clusters in both stages; `~6,550s` with 3 clusters).
  - `VAL + 6-arm blind lockbox <= 7,200.0s` (projected `~6,312s`).
  - Positive control `>= 80%`, rule-kill `<= 25%`, raw-token trunc `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%`, `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss. Any `STOP_DEV` or budget breach seals cleanly before `EVAL_CONFIRM`.
