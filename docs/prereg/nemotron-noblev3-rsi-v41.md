# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v41` — Exact `v40` `EVAL_TIER2_36` + Upgraded Blind External OOD Lockbox (`noble-nssa-t2-ood`, `6` Cohorts, `--strict-lockbox-gate`) on Fresh Seed `2028114501` (`160` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Rationale (Vault Note 174)

`v40` extended our zero-loss Stage-A streak to **5/5 (`100%`)** (`DEV_GUARD_48 +5W:0L, p1 = 0.03125`) and halted early at Lazy-G2 preflight (`0.0s` VAL spent) on 4-task `cg2` variance (`g2_c2 +2W:0L`, `g2_c0 +1W:1L`). `v41` rolls the identical `v40` `EVAL_TIER2_36` + symmetric Stage-B `--repair-turns 4 --g1-fallback-base-after-turn 3` + upgraded blind external `noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate` recipe directly to fresh seed `2028114501` (`160` prior manifests `v1..v40` excluded).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028114501`, `--wave-name Nemotron-NobleV3-RSI-v41`, `--remote-tag noblev3_v41`.
- **100% Prior-Wave Exclusion:** All `160` prior manifests across `v1..v40` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ cfdc9b1` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_36` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 2789c23`, `noble-nssa-t2-ood`, `6` cohorts = `24` in-family + `6` unseen OOD `noble_ring_crc_fold` / `600` hidden vectors/arm, `--strict-lockbox-gate`):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, **ALL 5 in-family Berger IUT contrasts `p1 < 0.05` (including `G2 > frozen_G0`)**, **zero blind OOD regression (`ood_G2_vs_G0_raw.net >= 0`)**, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.
- **Open-Ended Cross-Run Chaining:** Upon `WEIGHT_RSI_CONFIRMED`, immediately bootstrap `ChampionState(generation=2)` from `v41` and launch autonomous **Epoch 3 (`G_2 → G_3`)** via `workflows/open_ended_rsi_epoch.ncl`.

---
`Upstream Friction: environment-lab@2789c23 & data-lab@cfdc9b1 merged & installed; kiln: Raft quorum unavailable (503 fleet_cluster_not_leader, aspen1 offline) — unresolved infra blocker.`
