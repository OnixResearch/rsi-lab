# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v14` — End-to-End Repair-Diff Token Weighting (`G1` & `G2`) + Verified `trainer_daemon_code` Sync + Lazy `G2`-First Stage-B Gating (`G0 → G1 → G2` on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet)
- **Evolving Artifact:** Routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (g1_c*) → G2 (g2_c*)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v13` (Vault Note 143)

In `v13` (`HOLD_STAY_DEV`, `2,176.34s` DEV, `0.0s` VAL, `0` lockbox calls), the new 21-node Lattice DAG, `eval-batch`, and pre-GPU `data-lab lint-noble-sft` all ran cleanly (`0` failures, `0.0%` trunc, `0` think hits, `0` chat/ret losses), while DEV-only receipt inspection exposed two exact defects:
1. The resident `nemotron-trainer-daemon` ran from `trainer_daemon_code/routed_skill_trainer.py`, so our sync to the parent work directory left it on pre-`854d6989` code (`train_G1_receipt.json` lacked `repair_diff_weight`).
2. Stage A (`train-and-gate-g1`) still trained with vanilla unweighted SFT (`repair_diff_weight = 1.0`, `kl_beta = 0.05`), spending `90%–95%` of gradient on boilerplate and task-specific constants rather than the 2–3 line Noble syntax repairs (`c0` `0W:2L`, `c1` `0/6`, `c2` `mean_kl = 0.0201 -> 0W:1L`, leaving only `admitted = [3]`).

`v14` fixes both defects symmetrically while preserving every `v13` Stage-B upgrade:
1. **Verified Resident Trainer Sync + Stage-A `E_STALE_TRAINER_DAEMON` Guard:** Sync `routed_skill_trainer.py` + `repair_diff_distill.py` directly into `trainer_daemon_code/` (SHA-256 verified before container restart), and enforce fail-closed `E_STALE_TRAINER_DAEMON` receipt parity in **both** Stage A (`cmd_train_and_gate_g1`) and Stage B (`cmd_train_stage_b`).
2. **Stage-A Repair-Diff Token Weighting (`--repair-diff-weight 3.0`, `--kl-beta 0.07`, `--g1-per-family 10`):** Focuses Stage-A gradients `12×` more sharply onto exact `turn0_rejected -> accepted` repair spans (`diff = 3.0, ctx = 1.5, boilerplate = 0.25`) across `c0` (`q4_dot`), `c1` (`slab_op`), and `c3` (`ct_fold`), tightens KL anchoring (`0.05 -> 0.07`) to keep already-ceiling `c2` (`tlv_frame`, `0` repairs) locked at `100%`, and expands Stage-A search from `8` to `10` tasks/family (`40` Tier-1 tasks) so all 4 Tier-1 clusters consistently clear minimum recovery counts.
3. **Preserved `v13` Stage-B Upgrades:** `--g2-per-family 7` (`28` Tier-2 search tasks), `--kl-anchor-init-adapter` (`kl_beta = 0.02`), `--surprise-weight-alpha 1.5`, `--repair-diff-weight 3.0`, `--max-stage-b-epochs 3.0` (`5` steps, `lr = 2.0e-4`, symmetric across `G2` and `frozen_G0`), pre-GPU `data-lab lint-noble-sft @ 47599e42`, and native Lattice Lazy `G2`-First Stage-B Gating (`g2_only -> gate-stage-b-g2-only -> controls_only`).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028111801`, `--wave-name Nemotron-NobleV3-RSI-v14`, `--remote-tag noblev3_v14`.
- **100% Prior-Wave Exclusion:** All `52` prior manifests across `v1..v13` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_32` net gain `>= 3` (`p1 <= 0.10`, requiring `>= 4W:0L` on `n = 32`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts) with zero net regression on `EVAL_OOD`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
