# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v16` — `v15`'s Proven 3/3 Stage-B `G2` Recipe + `-1,578s` Surgical DEV Budget Trim (`G0 → G1 → G2` + `EVAL_TIER2_32` + Blind Lockbox on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (g1_c*) → G2 (g2_c*)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v15` (Vault Note 145)

`v15` achieved our first-ever full `G0 -> G1 -> G2` multi-cluster DEV breakthrough on real Noble v3 systems kernels:
- Stage A passed cleanly (`DEV_GUARD_48`: `22/48 -> 27/48`, `+6W:1L, p1 = 0.0625`, `admitted = [2, 3]`, `0` ret/chat losses, `0.0%` trunc).
- Stage-B 3-turn search (`--g2-per-family 6 --repair-turns 3`) gave `G1 = 15/24 (62.5%)` vs `frozen_G0 = 12/24 (50.0%)` (`3/6` vs `0/6` on `slab_batch`), qualifying `3` clusters `[0, 1, 2]`.
- All `3/3` Stage-B clusters strictly upgraded over both `G0` and `G1` with `0` losses (`g2_c0 +2W:0L`, `g2_c1 +1W:0L`, `g2_c2 +1W:0L` with `loss = 0.0533, kl = 0.00768` vs cold `frozen_c2` `loss = 0.2825`).
- `v15` stopped solely because cumulative DEV worker-seconds hit `7,715.91s > 7,200.0s` (`VOID_BUDGET_EXCEEDED`, `515.91s` over cap, `0.0s` VAL, `0` lockbox calls).

`v16` preserves `v15`'s exact breakthrough learning recipe while shaving `~1,578s` of DEV compute cleanly and symmetrically (projected DEV `~6,288s <= 7,200.0s`, `~912s` safety margin):
1. **Eliminate Duplicate `DEV_CLUSTER_GATE_G2` GPU Calls (`-550s`):** `routed_skill_v4_stage.py` now uses `_eval_cg2_routed_only` (reusing `stage_baseline.json`'s `g0_ok` on unrouted `base_model` tasks) and reuses the SHA-256-verified `stage_b_g2_preflight_gate.json` (`g1_ok` + `g2_cg2_ev`) inside `_eval_stage_b_body`, so Node 13 evaluates only `fr_cg2_ev` (`~150s`) before entering `EVAL_TIER2_32`.
2. **Symmetric 4-Step Stage-B Training (`-622s`):** `--g2-steps 4 --frozen-steps 4 --g2-lr 2.2e-4 --frozen-lr 2.2e-4` (preserving matched total update scale `8.8e-4` vs `10.0e-4` symmetrically across `G2`, `frozen_G0`, and `placebo_shuffled`), keeping `--kl-beta 0.02 --kl-anchor-init-adapter --surprise-weight-alpha 1.5 --repair-diff-weight 2.0 --max-stage-b-epochs 3.0`.
3. **Trim Stage-A Overhead While Preserving Stage-B 3-Turn Search (`-406s`):** `--cg1-per-family 4` (`16` tasks), `--guard-per-family 10` (`DEV_GUARD_40`, `4W:0L = 10.0% >= 6.0%`, `p1 = 0.0625 <= 0.10`), and Stage-A `--repair-turns 2` (Turn 0 + 2 repair turns = 3 attempts), while keeping Stage-B `--g2-per-family 6 --repair-turns 3` (Turn 0 + 3 repair turns = 4 attempts, `100%` symmetric between `G1` and `frozen_G0`).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112001`, `--wave-name Nemotron-NobleV3-RSI-v16`, `--remote-tag noblev3_v16`.
- **100% Prior-Wave Exclusion:** All `60` prior manifests across `v1..v15` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10` (requiring `>= 4W:0L` = `10.0%`, `p1 = 0.0625`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts) with zero net regression on `EVAL_OOD`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
