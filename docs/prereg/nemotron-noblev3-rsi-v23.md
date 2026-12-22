# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v23` — Symmetric `pos_all_solved` 2-Fix Gate Fix + Pure Tier-2 Consolidation (`--replay-t1-ratio 0`) + Restored 4-Slot Tier-2 Continual Routing + `G1` Lockbox Cache Parity (`G0 → G1 → G2`)

- **Date:** 2026-12-22
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v22` (Vault Note 152)

`v22` passed Stage A cleanly (`+6W:0L, p1 = 0.015625`, `0` losses) and solved `6/6` on both `c0` (`4` Turn-0 + `2` fixes) and `c2` (`6` fixes) in Stage-B search, but stopped at Node 6 (`HOLD_STAY_DEV`, `0.0s` VAL) because `stage_b_cluster_has_sufficient_fixes` gated its `--stage-b-pos-all-solved` `n_fixes >= 2 and (n_fixes + n_turn0) >= 3` check on `g1_admitted = True` — falsely rejecting `c0` (`6/6 = 100%` solved!) before Stage-B ever trained `--replay-t1-ratio 0`.

`v23` fixes that single gate defect symmetrically across `G2` and `frozen_G0` (`tools/nemotron-rsi/routed_skill_v4_stage.py`, unit-tested in `tests/test_routed_skill_rsi_v4.py`) and runs our exact preregistered `--replay-t1-ratio 0` + restored 4-slot Tier-2 continual routing + `G1` single-endpoint lockbox caching recipe on a fresh seed (`2028112701`).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112701`, `--wave-name Nemotron-NobleV3-RSI-v23`, `--remote-tag noblev3_v23`.
- **100% Prior-Wave Exclusion:** All `88` prior manifests across `v1..v22` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
