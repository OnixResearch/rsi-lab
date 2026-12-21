# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v21` — Turn-2 Base Self-Fallback (`--g1-fallback-base-after-turn 2`) + Clean Upgraded-Only Tier-2 Slots + `(mids[i], i)` `B = 1` Deduplication + 4-Cohort Blind External Lockbox (`G0 → G1 → G2`)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + upgraded Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v20` (Vault Note 150)

Across two completely disjoint fresh `EVAL_TIER2_32` pools (`v16` + `v20`, `n = 64`), `G2` has doubled `frozen_G0` (`22/64 = 34.4%` vs `11/64 = 17.2%`, `+13W:2L, p1 = 0.00369`), and `v20` passed `EVAL_TIER1_16` with ZERO forgetting (`6/16 -> 9/16 -> 9/16`, `+3W:0L vs G0`, `0W:0L vs G1`), `4/5` Berger IUT at `p <= 0.001`, `0` OOD/chat/coding losses, and `0.0%` trunc — missing `PROMOTE` by a single task on `G2 > frozen_G0` (`+8W:2L, p1 = 0.054688`).

DEV diagnosis of `v20` pinpointed two exact structural defects fixed in `v21`:
1. **Negative Tier-1 Template Transfer on `ct_tag_select` (`--g1-fallback-base-after-turn 2`):** On DEV `search-stage-b`, `G1` routed `ct_tag_select` through Tier-1 `g1_c3` (`ct_fold`) on all 4 turns (`0/6` solved vs `frozen_G0`'s `6/6`). With `--g1-fallback-base-after-turn 2`, `G1` still queries its routed `g1_c{c}` adapter first on Turn 0 & Turn 1 (capturing positive transfer on `tlv_stream`/`slab_batch`), and ONLY if `g1_c{c}` fails both Turn 0 & Turn 1 does `G1` fall back to its own base weights (`ΔW = 0`) on Turns 2–3 inside the exact same 4-turn budget (`0` extra calls, `teacher_calls = 0`, 100% matched compute budget vs `frozen_G0`).
2. **Clean Upgraded-Only Tier-2 Slots + `(mids[i], i)` `B = 1` Deduplication + `--cohorts 4` Lockbox Reserve:**
   - On Tier-2 slots `4..7` of the 8-slot continual router, `r_g2` and `r_pl_shuf` mount ONLY strictly upgraded `g2_c{pc}` / `placebo_c{pc}` adapters (`pc in g2_strictly_upgraded`), leaving non-upgraded Tier-2 slots on `base_model` (preventing negative transfer from non-upgraded Tier-1 adapters onto Tier-2 AND enabling `G0_raw` cache reuse).
   - `_eval_split_routed_dedup_b1` caches `(mids[i], i)` across arms (safe & bit-exact under `max_loras = 16`, per-request `POST /reset_prefix_cache`, and `probe_max = 2` live fail-closed `E_SAME_SERVER_PARITY_DRIFT` probes, matching `cmd_blind_lockbox`), cutting `eval-stage-b` `VAL` from `6,028s` to `~4,800s` — comfortably clearing the `4`-cohort blind lockbox reserve (`1,250s`, `16` blind Noble v3 kernels / `320` hidden vectors/arm) with `VAL + lockbox ~ 6,000s <= 7,200.0s`.
   - `--guard-per-family 10` (`DEV_GUARD_40`) provides extra DEV headroom (`~6,200–6,700s <= 7,200.0s`) even if `3–4` Stage-B clusters train!

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112501`, `--wave-name Nemotron-NobleV3-RSI-v21`, `--remote-tag noblev3_v21`.
- **100% Prior-Wave Exclusion:** All `80` prior manifests across `v1..v20` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10` (`>= 4W:0L = 10.0%, p1 = 0.0625`), `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
