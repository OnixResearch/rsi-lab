# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v18` — Stage-A 3-Turn Search + 5-Step Convergence + 8-Slot Non-Destructive Continual Router (`fit_expanded`) + `v16` 5/5-IUT Stage-B Recipe (`G0 → G1 → G2` + Blind Lockbox)

- **Date:** 2026-12-21
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 warm-started Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Specific Changes From `v17` (Vault Note 147)

In `v17` (`HOLD_STAY_DEV`, `2,064.27s` DEV, `0.0s` VAL, `0` lockbox calls), our `ret_coding_48`-calibrated `tau` (`0/48` false routes) cut `gate_g1` from `1,331.74s` down to `927.01s` (`-405s` saved!). `v17` held at Stage A because Stage-A `--repair-turns 2` skipped `c1` (`slab_op`) and `4`-step `g1_c3` (`ct_fold`) stopped at `loss = 0.0730` (`2W:3L` on `DEV_GUARD_40`).

`v18` reinvests `~260s` of that `-405s` `gate_g1` savings into Stage A while keeping every `v16`/`v17` breakthrough intact:
1. **Stage-A 3-Turn Search + 5-Step Convergence (`--repair-turns 3`, `--max-steps 5 --lr 1.8e-4 --kl-beta 0.07`):** Unlocks `c1` (`slab_op`) recovery (which delivered `+5W:0L` in `v16`!) and deepens `g1_c3` (`ct_fold`) convergence (`loss ~ 0.03–0.04` instead of `0.0730`), while keeping projected DEV around `~6,160s <= 7,200.0s` (`> 1,000s` safety margin!).
2. **Preserved `v17` 8-Slot Continual Router & `v16` 5/5-IUT Stage-B Recipe:** `--expand-continual-router` (`fit_expanded` + `ret_coding_48`-calibrated `tau` + `tier_local_groups = ((0,1,2,3),(4,5,6,7))`), `--cg1-per-family 6`, `--guard-per-family 10` (`DEV_GUARD_40`), Stage-B `--g2-per-family 6 --repair-turns 3`, symmetric `4`-step Stage-B training (`lr = 2.2e-4`, `--kl-beta 0.02 --kl-anchor-init-adapter --surprise-weight-alpha 1.5 --repair-diff-weight 2.0 --max-stage-b-epochs 3.0`), Lazy `G2`-First gating with SHA-256 preflight reuse, and per-request `B = 1` `/reset_prefix_cache`.

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028112201`, `--wave-name Nemotron-NobleV3-RSI-v18`, `--remote-tag noblev3_v18`.
- **100% Prior-Wave Exclusion:** All `68` prior manifests across `v1..v17` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ 47599e42` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`) on all `B = 1` eval and lockbox calls, `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`~/.local/bin/rsi-noble-ca paired-gate`, `rsi_paired_gate`), `>= 2` admitted clusters, `DEV_GUARD_40` (`n = 40`) gain `>= 6.0 pp` and `p1 <= 0.10` (`>= 4W:0L`), coding retention (`RET_CODING_48`: `ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` (`net_vs_g0 >= 0`, `net_vs_g1 >= 0`, at least one `> 0`) before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_32` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, data-lab@47599e42, inference-lab@1ee9f9b all landed and verified.`
