# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v30` — Symmetric `cluster_gate_frozen` (`net > 0`) + Higher-Power `EVAL_TIER2_44` + Stage-A `--lr 1.5e-4` (`116` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Changes From `v29` (Vault Note 161)

1. **Symmetric `cluster_gate_frozen` Admission (`stage_b_frozen_cluster_admitted`):** DEV gate inspection of `v29` revealed that `cluster_gate_frozen` used a looser `net_vs_g0 >= 0` bar than `G2`'s strict `upgraded = (net0 >= 0) and (net1 >= 0) and (net0 > 0 or net1 > 0)` bar — admitting `frozen_c1` (`1W:1L, net=0`) and `frozen_c3` (`0W:0L, net=0`, trained on Tier-1 `g1_pos_c[3]` with `0` Tier-2 solves) while `G2` was strictly gated to `[0, 2]`. `v30` aligns `cluster_gate_frozen` to strict `net_vs_g0 > 0` (unit-tested in `tests/test_routed_skill_rsi_v4.py`).
2. **Higher-Power `EVAL_TIER2_44` (`--eval-t2-per-family 11`, `+37.5%` Paired Power Within Cap):** Across `v16 + v20 + v21` (`N = 32` each), `G2` beat `frozen_G0` 3 straight times (`+6W:1L, p=0.0625`; `+6W:1L, p=0.0625`; `+5W:1L, p=0.1094`; pooled `+17W:3L, p=0.001288`), missing `p < 0.05` solely on `N = 32` power. Since `v29` completed `EVAL_TIER2_32` in only `4,102.69s` (thanks to `(mids[i], i)` `B = 1` caching), raising `--eval-t2-per-family` from `8 → 11` (`EVAL_TIER2_44`, `44` held-out Tier-2 tasks) lifts the exact same `+15.6 pp` effect to `+8W:1L (p = 0.0195)` while keeping `VAL ~ 4,600s` and `VAL + 4-cohort blind lockbox ~ 6,350s <= 7,200.0s`.
3. **Stage-A `--lr 1.5e-4`:** Sits between `1.4e-4` (`v29`: cured `ct_fold` `0/6 → 6/6`, `+6W:0L`, `0` losses, but slightly under-trained `slab_op` at `frob = 0.411`) and `1.8e-4` (`v26/v27/v28`: admitted `slab_op +1..+3W:0L` so `g2_c1` also warm-starts from `G1`).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028113401`, `--wave-name Nemotron-NobleV3-RSI-v30`, `--remote-tag noblev3_v30`.
- **100% Prior-Wave Exclusion:** All `116` prior manifests across `v1..v29` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_44` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
