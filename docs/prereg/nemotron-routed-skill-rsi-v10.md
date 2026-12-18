# Preregistration: `Nemotron-RoutedSkill-RSI-v10` (Sprint 43)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent; `gb10-node-2:8102` `--enable-lora` worker; 100% same-server `--enable-lora` `B = 1` paired evaluation parity)
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v10.ncl` executed via upgraded **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `in:HOLD,STOP_DEV` condition predicate, live `--progress jsonl` stderr streaming; zero `sed -i` config hacks), invoking **`OnixResearch/data-lab @ 2cb1f15`** (`ControlArm` hygiene) and **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox).
- **Upstream Friction:** `OnixResearch/lattice @ 2c661898, e25965be` (fixed `--data-dir`, `ne:`/`in:` predicates, `--progress jsonl` upstream and consumed directly here); `OnixResearch/dots-onixos @ 54beb91` (global `always_on` `rising-tide.md` + OMP/Antigravity/Claude/Codex guards); `OnixResearch/mneme` (`document import` path ergonomics currently blocked on another session's Kiln claim `ec1f047d…`).

## 1. Motivation from `v9`
- `v9` confirmed anti-overfit regularization (`kl_beta = 0.08`, `lr = 2.1e-4`) **completely eliminated `v8`'s `g1_c3` (`dp_forbid_run`) collapse**: `g1_c3` went **`2/8 → 5/8` (`+3W:0L`)** on `DEV_GUARD_32` and all `3/3` trained clusters (`[0, 1, 3]`) were admitted on `CG1` (`4W:1L`) with `0` chat/coding losses.
- `v9` missed Stage A's `guard_net >= 3` gate by 1 problem (`3W:1L, net = +2`) purely because seed `2026123100` drew a near-ceiling `G0 = 21/32 (65.6%)` Tier-1 guard (`7/8` bitpack, `6/8` parity, `6/8` sliding) and `11` steps slightly undertrained `g1_c0` (`realized_epochs = 0.733`).
- `v10` keeps the proven `kl_beta = 0.08` anti-overfit anchor, nudges `G1 / G2 / frozen_G0 / placebo` steps to **`12 / 10 / 12 / 10`** (`lr = 2.15e-4 / 2.2e-4`), and draws a fresh disjoint corpus (`base_seed = 2027010100`) excluding all `760` prior `v1–v9` `EVAL_CONFIRM` tasks.

## 2. Frozen Design & Controls
- **Evolving Artifact:** `K = 4` routed PEFT LoRA SkillBank (`r = 16, α = 32`, `36` shared/attention/MLP targets, `kl_beta = 0.08`) mutated `G0 → G1 → G2` with zero human edits between transitions, SHA-256 hashed and reloaded in a fresh vLLM process per generation.
- **Disjoint Splits (`0%` overlap audited by `data-lab @ 2cb1f15`):**
  - `DEV_SEARCH_G1` (`64 = 16/fam`), `DEV_CLUSTER_GATE_G1` (`16`), `DEV_CLUSTER_GATE_G2` (`16`), `DEV_GUARD_32` (`32 = 8/fam`), `DEV_SEARCH_G2` (`56 = 14/fam` with `v7` Tier-2 set: `rs4_t2_bitpack_acc_nibble`, `rs4_t2_parity_hard_cost`, `rs7_t2_sliding_triphase`, `rs4_t2_dp_decay`).
  - `EVAL_CONFIRM` (`EVAL_TIER2_40 = 10/fam` Tier-2 + `40` Tier-1 = `80`, excluding `v4–v9` manifests) + `OOF_CHAT` + `RET_CODING_48`.
- **Mandatory Controls (Evaluated Same-Server `--enable-lora` `B = 1`):**
  1. `G0_raw` (untouched base model)
  2. `G1` (1st-generation SkillBank)
  3. `G2` (2nd-generation SkillBank inherited from `G1`)
  4. `frozen_G0` (matched-total-budget single-generation fork trained from `G0` on Tier-2 search)
  5. `placebo_wrong_route` (mismatched cluster routing)
  6. `placebo_shuffled` (verdict-deranged placebo LoRA with CPU `exec_pass_rate == 0.0`)
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Only executed if `eval-stage-b` emits `PROMOTE`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks with all `30` ordered exact one-sided McNemar comparisons covered by `verdict_digest_sha256` (`E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).

## 3. Hard Compute Caps & Binding Stop Rules
- **DEV cap:** `<= 7,200.0s` cumulative Spark worker-seconds (projected `~6,675s`: Stage A `~3,415s` + Stage B `~3,260s`).
- **VAL + Lockbox cap:** `<= 7,200.0s` cumulative Spark worker-seconds (projected `~6,312s`).
- **Instrument & Stop Rules (Binding):**
  - Positive control `>= 80%`, rule-kill `<= 25%`, raw-token truncation `<= 5%` on think & answer (`raw_think_hits == 0`), search distinctness `>= 90%` (`repair_turns = 2, repair_temp = 1.05`), `reload_max_diff == 0.0`, `0` chat gross losses, `<= 1` coding gross loss.
  - Any Stage-A `STOP_DEV`, Stage-B `STOP_DEV`, or budget breach seals cleanly before touching `EVAL_CONFIRM` or the blind lockbox (`val_secs = 0.0`, `lockbox_calls = 0`).
