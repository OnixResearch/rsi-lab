# Preregistration: Sprint 76 `Nemotron-NobleV3-RSI-v33` — Exact `v32` `PROMOTE` Recipe + `EVAL_TIER2_36` (`~850s` Blind-Lockbox Budget Headroom) (`128` Prior Manifests Excluded)

- **Date:** 2026-12-23
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` BF16 (warm on DGX GB10 Spark fleet; SHA-256-verified `trainer_daemon_code/` daemon already warm, `0.0s` load)
- **Evolving Artifact:** Continual routed LoRA skill bank (`r = 16`, `alpha = 32`, `36` surgical MoE/attention modules, `G0_raw → G1 (4 Tier-1 slots) → G2 (4 Tier-1 + 4 Tier-2 slots via UnsupervisedSkillRouter.fit_expanded)`) reloaded cold by SHA-256 across transitions with zero human edits.
- **Target Provenance:** Pure binary deterministic execution verification (`all_correct ∈ {0, 1}`) from `OnixResearch/noble-lang @ 7cb81a55` (`noble-rust-to-nssa eval-batch`) over strictly DEV self-repair traces (`teacher_calls = 0`, learner-continued rollouts, zero external teacher).

## 1. Hypotheses & Changes From `v32` (Vault Note 165)

`v32` achieved **`PROMOTE`** with a **`5/5` Berger IUT blowout (`p <= 0.000916` across all 5 contrasts: `G2 = 16/44` vs `frozen_G0 = 4/44 [+13W:1L]`, `G0_raw = 1/44`, `G1 = 1/44`, `placebo_shuffled = 3/44`, `placebo_wrong_route = 0/44`)** plus our 5th straight zero-forgetting `EVAL_TIER1_16` pass (`4/16 → 8/16 → 8/16`), missing the `7,200.0s` fail-closed VAL+lockbox cap by only **`32.7s`** (`5,448.8s + 1,783.9s = 7,232.7s`, halted before grading).

`v33` keeps **every single winning `v32` training/routing/gating hyperparameter verbatim** and makes ONLY two surgical reliability/budget adjustments:
1. **`--eval-t2-per-family 9` (`EVAL_TIER2_36`, `36` held-out Tier-2 kernels vs `44` in `v32`):** Cuts `~850s` from `eval_stage_b` (`5,448.8s → ~4,550s`), giving `VAL + 4-cohort blind lockbox (~1,780s) ≈ 6,330s <= 7,200.0s` (`~870s` safety margin!) while preserving overwhelming statistical power (`+10W:1L → p1 = 0.0058 << 0.05`).
2. **Transport-only `RemoteDisconnected` retry (`sleep_scale_stage.py:676`):** Adds `(http.client.HTTPException, ConnectionError)` alongside `(TimeoutError, urllib.error.URLError)` in `_vllm_generate`'s existing 2-attempt transport retry so a transient SSH-tunnel socket reset mid-eval does not require manual resume (identical payload/seed, zero behavioral change on clean responses).

## 2. Splits, Zero-Overlap Hygiene & Compute Caps

- **Fresh Seed:** `--base-seed 2028113701`, `--wave-name Nemotron-NobleV3-RSI-v33`, `--remote-tag noblev3_v33`.
- **100% Prior-Wave Exclusion:** All `128` prior manifests across `v1..v32` excluded BOTH in `prepare-corpus --exclude-manifest` AND verified cryptographically via `OnixResearch/data-lab @ c0944e6` (`audit-multigen-lineage --prior-exposed ...`, `0` violations required).
- **Compute Caps (`AGENTS.md §1`):** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` cumulative worker-seconds, enforced fail-closed in `budget_ledger.json`.
- **Decode & Instrument Caps:** Unified `SS_UNIFIED_MAX_TOKENS = 4096` (`TRAINER_MAX_SEQ_LEN = 6144`), per-request `POST /reset_prefix_cache` (`ff1f6d83`), `trunc_rate <= 5.0%`, `raw_think_hits = 0`, `distinct_ratio >= 0.90`, `step0_max_lp_diff == 0.0`, `enable_thinking = False`.

## 3. Controls, Promotion Gates & Binding Stop Rules

- **Stage A (`G0 → G1`):** Live formally proved triple-kernel Noble `.so` gating (`rsi-noble-ca paired-gate`), `>= 2` admitted clusters, `DEV_GUARD_48` (`n = 48`) gain `>= 6.0 pp` and `p1 <= 0.10`, `RET_CODING_48` (`ret_net >= 0 and ret_l <= 1`), `0` chat gross losses. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Preflight (`gate-stage-b-g2-only`):** `G2` must strictly upgrade `>= 2` clusters on `DEV_CLUSTER_GATE_G2` before training controls. Otherwise `STOP_DEV` (`HOLD_STAY_DEV`, `0.0s` VAL).
- **Stage B Full Eval (`EVAL_TIER2_36` + `EVAL_TIER1_16`, `B = 1` bit-exact):** `G2` must strictly beat ALL 5 controls (`G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`) via Berger IUT (`p1 < 0.05` across all contrasts), pass `EVAL_TIER1_16` continual retention (`net_vs_G0 >= 2`, `net_vs_G1 >= -1`, `losses_vs_G1 <= 2`), and show zero net regression on `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 275e495`, `noble-nssa-t2`, `4` cohorts = `16` blind kernels / `320` hidden vectors/arm):** Executed ONLY if `eval-stage-b` emits `PROMOTE`; requires `expected == {}`, `hidden_tests == []`, and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`) for `WEIGHT_RSI_CONFIRMED`.

---
`Upstream Friction: data-lab: MAX_MULTIGEN_SOURCES 128->1024 fixed upstream in OnixResearch/data-lab @ c0944e6; kiln: Raft quorum 503 on claim writes (aspen1 offline); lattice@9a7219a7, noble-lang@7cb81a55, environment-lab@275e495, inference-lab@1ee9f9b all landed and verified.`
