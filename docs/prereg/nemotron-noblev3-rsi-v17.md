# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v17` — `v16`'s 5/5-Berger-IUT Recipe + 8-Slot Non-Destructive Continual Router (`fit_expanded`) + `ret_coding_48`-Calibrated `tau` + `--cg1-per-family 6` (`G0 → G1 → G2` + Blind Lockbox on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 warm-started Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v16` (Vault Note 146)

In `v16`, `G2` (`10/32 = 31.2%`) **swept all `5/5` Berger IUT contrasts on fresh `B = 1` `EVAL_TIER2_32` with ZERO losses**:
- `G2 > G0_raw (0/32)`: `+10W:0L` (`p1 = 0.000977`)
- `G2 > G1 (0/32)`: `+10W:0L` (`p1 = 0.000977`)
- `G2 > frozen_G0 (5/32)`: `+5W:0L` (`p1 = 0.03125`) — proving causal `G1 -> G2` inheritance!
- `G2 > placebo_shuffled (1/32)`: `+9W:0L` (`p1 = 0.001953`)
- `G2 > placebo_wrong_route (0/32)`: `+10W:0L` (`p1 = 0.000977`)
- Plus `instrument_ok = true`, `ood_ok = true`, `retention_ok = true` (`0` chat/coding losses, `0.0%` trunc, `0` think hits, `DEV = 6,141.18s <= 7,200.0s`).

`v16` held solely because:
1. The joint `k = 4` router `r_g2` routed Tier-1 `q4_dot` tasks onto Tier-2 `g2_c0` (`q16_gemv_relu`), causing `-3` on `EVAL_TIER1_16`.
2. `--cg1-per-family 4` caused an unlucky 4-task draw on `c3` (`ct_fold`, `+14W:0L` across `v11..v15` at `--cg1-per-family 6`), leaving `g1_c3` unadmitted (`G1` scored `+0` vs `G0` on `EVAL_TIER1_16`).
3. Uncalibrated `tau = 0.16` routed `12/48` Python coding tasks (`max cos = 0.1866` vs Noble min `0.7021`), inflating `eval-stage-b` to `5,807.54s`.

`v17` preserves `v16`'s exact 5/5-Berger-IUT-sweeping Stage-A/Stage-B training recipe and applies three surgical, zero-label fixes:
1. **8-Slot Non-Destructive Continual Router (`--expand-continual-router` via `UnsupervisedSkillRouter.fit_expanded`):** Keeps Tier-1 slots `0..3` (`g1_c*` for admitted Stage-A clusters, `base_model` for rejected clusters) completely intact while appending Tier-2 slots `4..7` (`g2_c*` warm-started from `g1_c*`), with `tier_local_groups = ((0, 1, 2, 3), (4, 5, 6, 7))` for non-degenerate `placebo_wrong_route` in both `eval-stage-b` and `blind-lockbox`. Verified on `v16` DEV splits: `100.0%` purity on Tier-1 (`4/4` × 4) and Tier-2 (`4/4` × 4), `100.0%` 1:1 slot->parent bijection (`6/6` × 4).
2. **`ret_coding_48`-Calibrated `tau` (`~0.234`) + `g2_ret_b1` Deduplication:** Includes `ret_coding_48` prompts in `ood_cal_prompts`, dropping `ret_routed_g2` from `12/48` to `0/48` and cutting `eval-stage-b` `VAL` from `5,807s` to `~3,100s` (leaving `~4,100s` clear for the `~1,800s` 5-cohort blind lockbox under `VAL + lockbox <= 7,200.0s`).
3. **Restore `--cg1-per-family 6` (`+120s` DEV -> projected `~6,170s <= 7,200.0s`):** Restores reliable `g1_c3` (`ct_fold`) admission so `G1` & `G2` clear `EVAL_TIER1_16` (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112101`, `--wave-name Nemotron-NobleV3-RSI-v17`, `--remote-tag noblev3_v17`.
- **100% Prior-Wave Exclusion:** All `64` prior manifests across `v1..v16` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`) on all `B = 1` eval and lockbox calls, `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10` (`>= 4W:0L`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); vLLM hybrid Mamba float16 prefix-cache drift fixed via /reset_prefix_cache (ff1f6d83); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
