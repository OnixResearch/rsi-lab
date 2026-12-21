# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v13` — Repair-Diff Token Weighting + Lazy `G2`-First Stage-B Gating + Eliminated Sample Starvation (`G0 → G1 → G2` on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; `Nemotron-Labs-Cascade-3-30B-A3B` DEV smoke showed `12.5%` truncation at `max_tokens=1024` and `2/4` Tier-1 families already saturated at `100%`, so Cascade-3 is reserved for future Tier-3 Noble kernels with `max_tokens=2048`)
- **Evolving Artifact:** Routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (g1_c*) → G2 (g2_c*)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v12` (Vault Note 142)

In `v12`, our warm-start KL anchor fix (`--kl-anchor-init-adapter`) + dead-loop-init cleanup + `16×` surprise weighting dropped `g2_c2` KL by `166×` (`1.2942 → 0.0078`) and delivered **`g2_c2 +2W:0L` over both `G0` and `G1`** (vs `frozen_c2 0W:0L`). `v12` held on DEV (`1/2` upgraded clusters) solely because:
1. `--g2-per-family 5` (`20` Tier-2 tasks total) starved Cluster 0 (`2` solves, 1 shy of `>= 3`) and Cluster 3 (`0` solves).
2. `g2_c1` (`n_unique = 3`) hit the `max_epochs = 2.0` cap after only `3` steps (`final_loss = 0.4999`, underfit).
3. `train_stage_b` trained all `6` adapters (`G2` + `frozen` + `placebo`, `2,319s`) before verifying whether `G2` upgraded `>= 2` clusters.

`v13` applies five strictly DEV-derived, symmetric upgrades:
1. **Eliminate Sample Starvation:** Increase `--g2-per-family` from `5` to `7` (`28` Tier-2 DEV search tasks, `+40%` per cluster) with symmetric `G1` vs `frozen_G0` search (`repair_turns = 2`, `repair_temp = 0.80`).
2. **Repair-Diff Token-Mask Weighting (`--repair-diff-weight 3.0`, symmetric across `G2` & `frozen_G0`, `teacher_calls = 0`):** Every recovered miss logs its exact failed `turn0_rejected` draft; `routed_skill_trainer.py` multiplies surprise weights (`alpha = 1.5, floor = 0.25, cap = 4.0`) by exact `difflib` token-diff weights (`diff = 3.0, ctx = 1.5, boilerplate = 0.25`, re-normalized to mean `1.0`) so LoRA gradient targets the exact bug-fix tokens in `5` steps (`--g2-steps 5 --frozen-steps 5 --g2-lr 2.0e-4 --frozen-lr 2.0e-4`).
3. **Fix Small-Sample Underfit:** Raise `--max-stage-b-epochs` from `2.0` to `3.0` symmetrically across `G2`, `frozen_G0`, and `placebo_shuffled`.
4. **Pre-GPU Static Hygiene & Parallel Verification:** Automatically gate every non-placebo Noble SFT JSONL via `OnixResearch/data-lab @ 49d7081` (`data-lab lint-noble-sft`, `<10ms`, fail-closed) before GPU training, and run all batch verification via `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`).
5. **Lazy `G2`-First Stage-B Gating in Native Lattice DAG (`workflows/nemotron-noblev3-rsi-v13.ncl`):** Train ONLY `g2_c*` first (`--stage-b-arms g2_only`), gate ONLY `g2_c*` on `DEV_CLUSTER_GATE_G2` (`gate-stage-b-g2-only`), and ONLY spend GPU training matched `frozen_c*` + `placebo_c*` controls (`--stage-b-arms controls_only`) if `G2` strictly upgrades `>= 2` clusters on DEV.

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028111701`, `--wave-name Nemotron-NobleV3-RSI-v13`, `--remote-tag noblev3_v13`.
- **100% Prior-Wave Exclusion:** All `48` prior manifests across `v1..v12` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 49d7081` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_32` net gain `>= 3` (`p1 <= 0.10`, requiring `>= 4W:0L` on `n = 32`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts) with zero net regression on `EVAL_OOD`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@49d7081, inference-lab@1ee9f9b, rsi-lab@5857f5de all landed and verified.`
