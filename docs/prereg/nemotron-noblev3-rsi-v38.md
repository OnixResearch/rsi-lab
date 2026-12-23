# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v38` — Exact `v37` Winning Stack + Symmetric Control Pruning (`~446s` DEV Savings) + Upgraded Blind External OOD Lockbox (`noble-nssa-t2-ood`, `6` Cohorts, `--strict-lockbox-gate`) (`148` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Changes From `v37` (Vault Note 170)

`v37` delivered our 2nd consecutive zero-loss Stage-A pass (`search-g1 38/40`, `admitted = [1, 2, 3]`, `DEV_GUARD_48 +7W:0L, p1 = 0.007812`) and dual `+3W:0L` Stage-B upgrades (`g2_c0`, `g2_c2`), missing the `7,200.0s` DEV cap by only `105.53s` solely because `train_stage_b_controls_only` wasted `242.22s` on `placebo_c1` (never mounted after Node 9 rejected `g2_c1`) and `203.65s` on `frozen_c3` (which had `0` Tier-2 solves). `v38` adds `stage_b_control_eligibility` (pruning unused non-upgraded `placebo_c*` and applying the exact same Tier-2 eligibility check to `frozen_c*` as `g2_c*`, saving `~446s` DEV with zero behavioral handicap), keeps every `v37` hyperparameter and upgraded blind external OOD lockbox (`environment-lab @ 80b3600`, `noble-nssa-t2-ood`, `--cohorts 6 --strict-lockbox-gate`, `EVAL_TIER2_28`) verbatim on fresh seed `2028114201` (`148` prior manifests `v1..v37` excluded).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028114201`, `--wave-name Nemotron-NobleV3-RSI-v38`, `--remote-tag noblev3_v38`.
- **100% Prior-Wave Exclusion:** All `148` prior manifests across `v1..v37` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ c0944e6` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_28` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 80b3600`, `noble-nssa-t2-ood`, `6` cohorts = `24` in-family + `6` unseen OOD `noble_ring_crc_fold` / `600` hidden vectors/arm, `--strict-lockbox-gate`):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, **ALL 5 in-family Berger IUT contrasts `p1 < 0.05` (including `G2 > frozen_G0`)**, **zero blind OOD regression (`ood_G2_vs_G0_raw.net >= 0`)**, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); environment-lab@80b3600, data-lab@c0944e6, lattice@9a7219a7, noble-lang@7cb81a55, inference-lab@1ee9f9b all landed and verified.`
