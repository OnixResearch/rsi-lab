# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v27` — Restored `--replay-t1-ratio 1` Causal Separation + `v26`'s Winning Stack (`DEV_GUARD_48`, `--repair-temp 1.05`, 4-Slot Tier-2 Routing, 8-Slot Continual Router, Fast `(mid,idx)` `VAL` + `G1` Lockbox Cache)

- **Date:** 2026-12-22
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Change From `v26` (Vault Note 156)

`v26` swept **`4/5` Berger IUT contrasts with ZERO losses** (`G2 > G0_raw +10W:0L p=0.000977`, `G2 > G1 +10W:0L p=0.000977`, `G2 > placebo_shuffled +7W:0L p=0.007812`, `G2 > placebo_wrong_route +10W:0L p=0.000977`), passed **`EVAL_TIER1_16` with zero forgetting (`8/16 -> 12/16 -> 12/16`, `+4W:0L vs G0`, `0W:0L vs G1`)**, delivered a record **`+16W:0L (p = 0.000015)`** on `DEV_GUARD_48`, and kept `DEV = 6,332s <= 7,200s` and `VAL = 5,149s <= 7,200s` (`0` OOD/chat/coding losses, `0.0%` `G2` trunc).

Its sole hold (`G2 = 10/32 vs frozen_G0 = 10/32`, `0W:0L`) proved a clear causal mechanism: setting `--replay-t1-ratio 0` doubled pure Tier-2 epochs for cold-start `frozen_G0` as well, lifting `frozen_G0` from its `18.8%` 3-wave baseline (`18/96` across `v16`/`v20`/`v21` under `--replay-t1-ratio 1`, where `G2 = 32/96` beat `frozen_G0` by **`+17W:3L, p1 = 0.001288`**) up to `31.2%`. **`v27` restores `--replay-t1-ratio 1` symmetrically across `G2` and `frozen_G0`** with ZERO code changes from `v26` (`a4848380`), combining `v16`/`v20`'s `2×` `G2 > frozen_G0` continual separation with every validated `v26` upgrade (`DEV_GUARD_48`, `--repair-temp 1.05`, restored 4-slot Tier-2 routing, 8-slot continual router, `(mids[i], i)` fast `VAL`, and single-endpoint `G1` lockbox cache).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028113101`, `--wave-name Nemotron-NobleV3-RSI-v27`, `--remote-tag noblev3_v27`.
- **100% Prior-Wave Exclusion:** All `104` prior manifests across `v1..v26` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
