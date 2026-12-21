# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v15` — Properly Powered `DEV_GUARD_48` + 3-Turn Self-Repair (`G1` & `G2`) + Stabilized Stage-A `kl_beta = 0.07` + Moderate Stage-B Repair-Diff (`2.0`) (`G0 → G1 → G2` on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (g1_c*) → G2 (g2_c*)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v14` (Vault Note 144)

In `v14` (`HOLD_STAY_DEV`, `2,536.29s` DEV, `0.0s` VAL, `0` lockbox calls), `kl_beta = 0.07` locked ceiling cluster `c2` (`tlv_frame`) at `100%` (`6/6` + `8/8`) and `g1_c3` (`ct_fold`) scored `+3W:0L` on `dev_cluster_gate_g1` (cumulative `+13W:0L, p = 0.00012` across `v11..v14`), admitting `[2, 3]` with `0` losses. `v14` held solely due to two DEV-diagnosed defects:
1. **`DEV_GUARD_32` (`--guard-per-family 8`) Headroom Ceiling Trap:** With `tlv_frame` already at `8/8` and `ct_fold` drawing `G0 = 5/8`, only `3` headroom tasks remained while `evaluate_g1_v2_dev_gate` requires `>= 4W:0L` (`p1 <= 0.10`), making passage mathematically impossible even for a `100%` `G1`.
2. **2-Turn Search Starvation & `q4_dot` Over-Weighting:** `slab_op` (`c1`) recovered `0/10` with only 1 repair turn (`repair_turns = 2`), and Stage-A `repair_diff_weight = 3.0` amplified an outlier `if`-expression prefix in `q4_dot` (`c0`).

`v15` applies three strictly DEV-derived, symmetric upgrades:
1. **Eliminate the Stage-A Headroom Trap (`--guard-per-family 12`, `DEV_GUARD_48`):** Provides `12` tasks/family (`>= 7` headroom tasks on `ct_fold` even on high `G0` draws) with unchanged statistical thresholds (`gain_pp >= 6.0` and `p1 <= 0.10`, still requiring `>= 4W:0L` = `8.33%`, `p1 = 0.0625`).
2. **3-Turn Compiler-Feedback Self-Repair (`--repair-turns 3` in Both `search-g1` and `search-stage-b`, `--g1-per-family 8`, `--g2-per-family 6`):** Gives both Tier-1 (`slab_op`) and Tier-2 (`q16_gemv_relu`, `slab_batch`, `tlv_stream`, `ct_tag_select`) two full compiler-error repair turns per task symmetrically across `G1` and `frozen_G0`, staying cleanly inside the `7,200.0s` DEV cap.
3. **Clean Stage-A Unweighted SFT + `kl_beta = 0.07` & Moderate Stage-B Repair-Diff (`--repair-diff-weight 2.0`):** Combines `v12`'s proven Stage-A unweighted SFT (`repair_diff_weight = 1.0`) with `v14`'s `c2`-locking `kl_beta = 0.07`, while keeping Stage B at `--repair-diff-weight 2.0`, `--surprise-weight-alpha 1.5`, `--kl-anchor-init-adapter` (`kl_beta = 0.02`, `5` steps, `lr = 2.0e-4`, `--max-stage-b-epochs 3.0`, symmetric across `G2` and `frozen_G0`), pre-GPU `data-lab lint-noble-sft @ 47599e42`, fail-closed `E_STALE_TRAINER_DAEMON`, and native Lattice Lazy `G2`-First Stage-B Gating.

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028111901`, `--wave-name Nemotron-NobleV3-RSI-v15`, `--remote-tag noblev3_v15`.
- **100% Prior-Wave Exclusion:** All `56` prior manifests across `v1..v14` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10` (requiring `>= 4W:0L` = `8.33%`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts) with zero net regression on `EVAL_OOD`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
