# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v39` — Exact `v38` Stack + Stage-B `--repair-turns 4 --g1-fallback-base-after-turn 3` (Using `1,042s` DEV Headroom) + Upgraded Blind External OOD Lockbox (`noble-nssa-t2-ood`, `6` Cohorts, `--strict-lockbox-gate`) (`152` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Surgical Change From `v38` (Vault Note 172)

`v38` confirmed `stage_b_control_eligibility` solved the DEV budget wall (`DEV = 6,157.43s <= 7,200.0s`, **`1,042.57s` headroom**; `VAL = 4,032.57s <= 7,200.0s`, `3,167.43s` lockbox headroom), delivered our **3rd consecutive zero-loss Stage-A pass** (`search-g1 38/40 = 95.0%`, `DEV_GUARD_48 +10W:0L, p1 = 0.000977`), swept `4/5` Berger IUT contrasts on `EVAL_TIER2_28` (`G2 11/28` vs `G0_raw 1/28`, `G1 1/28`, `placebo_shuffled 2/28`, `placebo_wrong_route 4/28`), and passed `EVAL_TIER1_16` continual retention for the **6th straight wave** (`8 → 10 → 10/16`, `0L vs G1`), tying `frozen_G0` (`12/28`) solely because zero `G1`-improved clusters (`c1` `slab_op +2W:1L` and `c3` `ct_fold +3W:0L → 100%`) reached `>= 3/6` in Stage-B search under `--repair-turns 3 --g1-fallback-base-after-turn 2`.

`v39` uses our newly freed `1,042s` DEV headroom to make ONE symmetric surgical upgrade to Node 5 (`search-stage-b`):
- **`--repair-turns 3 → 4`** (identical 4 repair turns for BOTH `G1` and cold-start `frozen_G0`, matching Stage A's proven `--repair-turns 4`, estimated `+350s` DEV -> `~6,500s <= 7,200.0s`), and
- **`--g1-fallback-base-after-turn 2 → 3`** so `G1`'s trained `g1_c1` and `g1_c3` adapters stay active across Turns 0, 1, and 2 (avoiding premature fallback to `G0_raw`, which emits forbidden `while` loops on `ct_tag_select`).

Every other hyperparameter, `EVAL_TIER2_28`, and the upgraded blind external lockbox (`environment-lab @ 2789c23`, `noble-nssa-t2-ood`, `--cohorts 6 --strict-lockbox-gate`) remain identical to `v38` on fresh seed `2028114301` (`152` prior manifests `v1..v38` excluded).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028114301`, `--wave-name Nemotron-NobleV3-RSI-v39`, `--remote-tag noblev3_v39`.
- **100% Prior-Wave Exclusion:** All `152` prior manifests across `v1..v38` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ cfdc9b1` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_28` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 2789c23`, `noble-nssa-t2-ood`, `6` cohorts = `24` in-family + `6` unseen OOD `noble_ring_crc_fold` / `600` hidden vectors/arm, `--strict-lockbox-gate`):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, **ALL 5 in-family Berger IUT contrasts `p1 < 0.05` (including `G2 > frozen_G0`)**, **zero blind OOD regression (`ood_G2_vs_G0_raw.net >= 0`)**, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: environment-lab@2789c23 & data-lab@cfdc9b1 merged & installed; kiln: Raft quorum unavailable (503 fleet_cluster_not_leader, aspen1 offline) — unresolved infra blocker.`
