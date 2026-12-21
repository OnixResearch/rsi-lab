# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v22` — Symmetric Pure Tier-2 Stage-B Consolidation (`--replay-t1-ratio 0`) + Restored 4-Slot Tier-2 Continual Routing + `G1` Lockbox Cache Parity (`G0 → G1 → G2`)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v21` (Vault Note 151)

Across three consecutive completely disjoint fresh `EVAL_TIER2_32` pools (`v16`, `v20`, `v21`; `n = 96` Noble v3 Tier-2 kernels), `G2` has ranked `#1` overall every single wave, pooling **`G2 = 32/96 (33.3%)` vs `frozen_G0 = 18/96 (18.8%)` (`+17W : 3L, p1 = 0.001288`)**. Meanwhile `v21` verified `-1,565s` faster `VAL` (`4,463.37s`) via `(mids[i], i)` `B = 1` deduplication and delivered a second consecutive zero-forgetting `EVAL_TIER1_16` pass (`8/16 -> 11/16 -> 11/16`, `+4W:1L vs G0`, `0W:0L vs G1`), with `0` OOD/chat/coding losses and `0.0%` trunc.

DEV + aggregate diagnosis of `v21` pinpointed three surgical fixes for `v22`:
1. **Symmetric Pure Tier-2 Stage-B Consolidation (`--replay-t1-ratio 0`):** Under our 8-slot non-destructive continual router (`fit_expanded`), Tier-2 slots (`4..7`) never serve Tier-1 tasks (which route exclusively to untouched `G1` slots `0..3`), yet `--replay-t1-ratio 1` forced `g2_c0` (`n_pos = 6`) to waste `50%` of its `4` Stage-B steps (`grad_accum = 2`) replaying Tier-1 `q4_dot` examples (`0.667` realized Tier-2 epochs -> `final_loss = 0.7375`, losing `2/4` vs `3/4` to `frozen_c0` on DEV `cg2`). Setting `--replay-t1-ratio 0` symmetrically across `G2` and `frozen_G0` doubles realized Tier-2 epochs from `0.667` to `1.33` for `0.0s` extra GPU time while keeping zero Tier-1 forgetting.
2. **Restored 4-Slot Tier-2 Continual Routing (`r_g2` & `r_pl_shuf`):** In `v21`, admitting only the `2` upgraded Tier-2 slots (`[5, 6]`) caused `placebo_wrong_route` to directly swap `g2_c2 <-> g2_c0` (producing `8/32` cross-family transfer). Restoring 4-slot Tier-2 admission (`g2_final_names` across slots `4..7`, matching `v20` where `placebo_wrong_route = 0/32`, `+12W:0L, p1 = 0.000244`) restores clean tier-local cyclic rotation (`4->5->6->7->4`) while `(mids[i], i)` caching continues to reuse `G1` outputs for non-upgraded slots in `G2` and `placebo_shuffled` (`VAL ~ 4,770–5,130s`).
3. **Single-Endpoint `G1` Lockbox Cache Parity:** Aligning `cmd_blind_lockbox`'s single-endpoint loop with its multi-endpoint loop by caching `G1` alongside `G0_raw` (with `probe_max = 2` fail-closed `E_SAME_SERVER_PARITY_DRIFT` checks and per-request `/reset_prefix_cache`) cuts `--cohorts 4` lockbox time by `~360s` to `~1,760–1,940s`, ensuring **`VAL + lockbox ~ 6,530–7,070s <= 7,200.0s`** with `EVAL_TIER2_32` (`--eval-t2-per-family 8`) even if `3` Stage-B clusters upgrade.

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112601`, `--wave-name Nemotron-NobleV3-RSI-v22`, `--remote-tag noblev3_v22`.
- **100% Prior-Wave Exclusion:** All `84` prior manifests across `v1..v21` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10` (`>= 4W:0L = 10.0%, p1 = 0.0625`), `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
