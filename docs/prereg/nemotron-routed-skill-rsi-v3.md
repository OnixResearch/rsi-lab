# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v3` (Rebalanced `G1 = 64` Compositional `K = 4 → 8` SkillBank)

- **Status:** Frozen Pre-GPU Preregistration (Direct Parameter Rebalance of Dual-Approved `Nemotron-RoutedSkill-RSI-v2`, `#577`/`#578`)
- **Date:** 2026-12-06
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Prior Lineage:**
  - `Nemotron-RoutedSkill-RSI-v1` (`HOLD_INVESTIGATE`, Vault Note 79): Proved **`+32.8 pp` to `+35.2 pp` (`p < 1e-8`)** 1st-gen routed-LoRA gain on `128` fresh held-out tasks with `DEV_SEARCH_G1 = 72` (`18`/fam).
  - `Nemotron-RoutedSkill-RSI-v2` (`STOP_DEV`, Vault Note 80): Verified `100%` `K = 4 → 8` compositional router purity (`0.0%` cross-tier, `0/32` chat misroutes), `0.0%` Tier-2 truncation (`25%` baseline), bit-exact `B = 1` determinism (`0/8` A/A), and `+9.4 pp` zero-forgetting lift from just 1 trained cluster — while trimming `DEV_SEARCH_G1` to `40` (`10`/fam) starved Clusters `0, 2, 3` below `3` recovered misses (`2, 2, 1`).

## Exact `v3` Delta Over Dual-Approved `v2`
All architecture, trainer fixes, unsupervised `K = 4 → 8` router expansion, cross-cluster deranged `placebo_c4..7`, tier-local `placebo_wrong_route`, 5-contrast Berger IUT gate (`α = 0.05`) on bit-exact `B = 1` `EVAL_TIER2_32`, `B = 1` retention (`0` chat gross losses), and 6-arm blind `environment-lab` `python-algo` lockbox criteria remain **100% identical to dual-approved `v2`** (`2b2cad41`, `134eb7f3`), with ONLY three surgical fixes:
1. **Fresh Non-Overlapping Seed (`base_seed = 2026120900`):** Excludes `100%` of semantic fingerprints from BOTH `v1` (`160`) and `v2` (`64`) `eval_confirm_manifest.jsonl`, verified `0` leaks by Rust `data-lab`.
2. **Non-Starving Tier-1 Search Pool (`DEV_SEARCH_G1 = 64` [`16`/fam] & `DEV_SEARCH_G2 = 32` [`8`/fam]):** Restores `4–12` recovered misses across all `4/4` Tier-1 clusters (`g1_steps = 12`, `lr = 2.2e-4`) while `25%`-baseline Tier-2 still yields `~6` misses per cluster at `8`/fam (`g2_steps = 6`, `placebo_steps = 6`, `frozen_steps = 7` cold-start).
3. **Strict Cumulative Budget Caps (`DEV <= 7,200s`, `VAL <= 7,200s`):**
   - Projected `DEV`: `baseline (837s)` + `search_g1 (480s)` + `train_g1 (992s)` + `gate_g1 (970s)` + `search_stage_b (720s)` + `train_stage_b (2,050s)` + `gate_stage_b (1,020s)` = **`7,069s <= 7,200s`** (hard fail-closed `VOID_BUDGET_EXCEEDED` before VAL!).
   - Projected `VAL` (**100% bit-exact `B = 1`**): `EVAL_TIER2_32 (4,261s)` + `EVAL_TIER1_16 (608s)` + `EVAL_OOD_16 (304s)` + `G2` retention (`392s`) + 6-arm blind lockbox (`1,296s`) = **`6,861s <= 7,200s`**.
