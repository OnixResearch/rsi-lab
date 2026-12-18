# Preregistration: `Nemotron-RoutedSkill-RSI-v11` (Sprint 44)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v11.ncl` executed via upgraded **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE` condition predicate, live `--progress jsonl` stderr streaming; zero `sed -i` config hacks), invoking **`OnixResearch/data-lab @ 2cb1f15`** (`ControlArm` hygiene) and **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox).
- **Upstream Friction:** `OnixResearch/lattice @ 2c661898, e25965be` (consumed natively); `OnixResearch/dots-onixos` (applying `.md`/`.adoc` + `lattice run` doc-filter polish to `rising-tide-guard` in this wave); `OnixResearch/mneme` (`document import` still blocked by another session's Kiln claim `ec1f047d…`).

## 1. Motivation from `v10`
- `v10` verified upgraded `lattice @ e25965be` end-to-end live (`16/16` nodes, `0` failures, live JSONL node streaming) and confirmed `g1_c1` (`kl_beta = 0.08`) won `3W:1L` on `CG1` and `3W:1L` on `DEV_GUARD_32` (`2/8 → 4/8`) with `0W:0L` bit-exact unrouted parity and `0` chat/coding losses.
- `v10` stopped early solely because cutting `search-g1` to `repair_turns = 2` on `16` tasks/family starved 3/4 clusters (`c0: 2`, `c2: 1`, `c3: 0` recovered misses, all `< 3` minimum). By contrast, `v7` at `repair_turns = 3` recovered `25` misses (`c0=3, c1=8, c2=3, c3=11`), trained all `4/4` clusters, and cleared Stage A (`7W:1L, p = 0.0352`).
- `v11` restores **`--repair-turns 3`** on `search-g1` AND widens `DEV_SEARCH_G1` to **`--g1-per-family 20`** (`80` tasks; adds only `~120s`), while keeping the proven anti-overfit anchor (`kl_beta = 0.08`, `lr = 2.2e-4`) and **4-cluster-safe `11 / 8 / 10 / 8` steps** (`G1 / G2 / frozen_G0 / placebo`) so even 4/4 admitted clusters fit strictly inside `DEV <= 7,200s` (`~6,817s` for 3 clusters; `~7,116s` for 4 clusters).

## 2. Frozen Design, Splits & Controls
- **Fresh Disjoint Corpus (`base_seed = 2027010200`):** Excludes all `840` prior `v1–v10` `EVAL_CONFIRM` tasks (`v1..v10` manifests), `0%` overlap audited by `data-lab @ 2cb1f15`:
  - `DEV_SEARCH_G1` (`80 = 20/fam`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`56 = 14/fam` with `v7` Tier-2 set: `rs4_t2_bitpack_acc_nibble`, `rs4_t2_parity_hard_cost`, `rs7_t2_sliding_triphase`, `rs4_t2_dp_decay`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`) + `OOF_CHAT` + `RET_CODING_48`.
- **Six Mandatory Arms (Same-Server `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed if and only if `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (`verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).

## 3. Hard Compute Caps & Binding Stop Rules
- **DEV cap:** `<= 7,200.0s` cumulative Spark worker-seconds (projected `~6,817s` for 3 clusters, `~7,116s` for 4 clusters).
- **VAL + Lockbox cap:** `<= 7,200.0s` cumulative Spark worker-seconds (projected `~6,312s`).
- **Binding Invariants:** Positive control `>= 80%`, rule-kill `<= 25%`, raw-token truncation `<= 5%` (`raw_think_hits == 0`), distinctness `>= 90%` (`repair_temp = 1.05`), `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss. Any `STOP_DEV` or budget breach seals cleanly before `EVAL_CONFIRM` (`val_secs = 0.0`, `lockbox_calls = 0`).
