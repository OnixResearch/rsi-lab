# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v37` — Upgraded Blind External OOD Lockbox (`noble-nssa-t2-ood`, `6` Cohorts = `24` In-Family + `6` Unseen OOD, `--strict-lockbox-gate`) + `v36` Stage-A & `v32` Stage-B Recipe (`144` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Changes From `v36` (Vault Note 169)

`v36` verified our Stage-A recipe (`40/40 = 100%` `search-g1`, zero-loss `DEV_GUARD_48 +4W:0L, p1 = 0.0625`, `0` coding/chat losses) and halted early at Lazy-G2 preflight only due to a `4/4` `G0` ceiling on `cg2` `c0`. `v37` keeps the exact `v36` Stage-A and `v32` Stage-B `PROMOTE` hyperparameters verbatim and upgrades our blind external lockbox to **`OnixResearch/environment-lab @ 80b3600` (`noble-nssa-t2-ood`, `--cohorts 6 --strict-lockbox-gate`)**:
1. **Strict 5/5 Lockbox Gating (`--strict-lockbox-gate`, `rsi-lab @ b8055272`):** `WEIGHT_RSI_CONFIRMED` now requires `p_one_sided < 0.05` on **ALL 5 in-family Berger IUT contrasts** (including `G2 > frozen_G0`, `G2 > G0_raw`, `G2 > G1`, `G2 > placebo_shuffled`, `G2 > placebo_wrong_route`) inside the blind external lockbox itself.
2. **Unseen 5th OOD Noble v3 Kernel Family (`noble_ring_crc_fold`, `0` DEV/EVAL examples):** Each of the `6` cohorts adds `1` blind unseen OOD kernel (`6` OOD + `24` in-family = `30` blind kernels / `600` hidden Noble SSA formal+execution vectors/arm), gated for **zero blind external OOD regression (`ood_G2_vs_G0_raw.net >= 0`)**.
3. **Balanced `VAL + Lockbox` Budget (`EVAL_TIER2_28` + `6`-cohort lockbox):** Setting `--eval-t2-per-family 7` (`EVAL_TIER2_28`, `~3,650–4,000s` VAL) + `6`-cohort `noble-nssa-t2-ood` (`~2,770s`, with OOD `base_model` responses cached in `0s`) gives total `VAL + lockbox ≈ 6,420–6,770s <= 7,200.0s` (`~430–780s` headroom!).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028114101`, `--wave-name Nemotron-NobleV3-RSI-v37`, `--remote-tag noblev3_v37`.
- **100% Prior-Wave Exclusion:** All `144` prior manifests across `v1..v36` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ c0944e6` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_28` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 80b3600`, `noble-nssa-t2-ood`, `6` cohorts = `24` in-family + `6` unseen OOD `noble_ring_crc_fold` / `600` hidden vectors/arm, `--strict-lockbox-gate`):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, **ALL 5 in-family Berger IUT contrasts `p1 < 0.05` (including `G2 > frozen_G0`)**, **zero blind OOD regression (`ood_G2_vs_G0_raw.net >= 0`)**, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: environment-lab: added unseen 5th OOD Noble v3 family (noble_ring_crc_fold) & split in-family/OOD paired comparisons in OnixResearch/environment-lab @ 80b3600; kiln: Raft quorum 503 on claim writes (aspen1 offline); data-lab@c0944e6, lattice@9a7219a7, noble-lang@7cb81a55, inference-lab@1ee9f9b all landed and verified.`
