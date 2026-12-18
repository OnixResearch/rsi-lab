# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v9` (Anti-Overfit `kl_beta = 0.08` + Restored `DEV_GUARD_32` + Budget-Safe `11/9/11/9` Native Lattice Path A `K = 4` SkillBank)

- **Status:** Frozen Pre-GPU Preregistration (Directly Refining `v8` `Vault Note 86` + `v7` `Vault Note 85`)
- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Orchestrator & Upstream Labs:** Executed 100% end-to-end inside native `lattice` ([nemotron-routed-skill-rsi-v9.ncl](file:///workspace/git/rwkv-clm/workflows/nemotron-routed-skill-rsi-v9.ncl)) invoking `OnixResearch/data-lab @ 2cb1f15` (native `ControlArm` `--gen frozen_G0=...`) and `OnixResearch/environment-lab @ 63e9b8c` (native `all_paired_comparisons` 30-pair exact McNemar blind lockbox).

## 1. Exact Two Fixes Over `v8` (Zero Code Redesign, Zero Gate Loosening)

`v8` (`Vault Note 86`) proved Stage A fits cleanly in `3,393s` (`94.8%` distinct at `repair_temp = 1.05`, `0.0%` trunc, `0` chat/coding losses, `CG1 = 5W:0L`), while exposing two exact causes for `v8`'s Stage-A `STOP_DEV`: (1) short-code `g1_c3` (`dp_forbid_run`) overfit training constants at `lr = 2.4e-4 / kl_beta = 0.05` (`loss = 0.0455`, `ΔF = 1.444` → `0W:2L`), and (2) `DEV_GUARD_24` (`6`/fam) had too little headroom against a `6/6` `bitpack` draw.

`v9` applies two surgical fixes while keeping BOTH typical (`~6,602s`) and 4/4 worst-case (`~7,161s`) `DEV` budgets strictly `<= 7,200s` (and `VAL + 6-arm lockbox ≈ 6,312s <= 7,200s`):
1. **Tighter Anti-Overfit Regularization (`kl_beta = 0.08`, Gentler LR):**
   - `G1`: `11` steps (`lr = 2.1e-4`, `kl_beta = 0.08`).
   - `G2`: `9` steps (`lr = 2.2e-4`, `kl_beta = 0.08`, warm-started from `g1_c{c}`).
   - `frozen_G0`: `11` cold steps (`lr = 2.1e-4`, `kl_beta = 0.08` — still `+22%` more Stage-B steps than `G2`, zero handicap!).
   - `placebo_shuffled`: `9` steps (`lr = 2.2e-4`, `kl_beta = 0.08`, warm-started from `g1_c{c}`, exact symmetry with `G2`, cross-cluster deranged CPU `exec_pass_rate <= 0.05`).
2. **Restored `DEV_GUARD_32` (`8`/fam, Same-Server Bit-Exact `B = 1`):** Restores full Stage-A McNemar power while keeping `EVAL_TIER2_40` (`10`/fam) + same-server `B = 1` retention parity so the 6-arm blind `environment-lab` lockbox fits cleanly inside `VAL <= 7,200s`.

## 2. Corpus, Gates & Budget

- **Fresh Zero-Overlap Seed:** `base_seed = 2026123100` excluding `100%` of `v1–v8` `EVAL_CONFIRM` manifests (`680` prior eval fingerprints excluded), verified `0` leaks by `data-lab @ 2cb1f15`.
- **All Binding Gates Unchanged:** Identical `g1-dev-gate`, `stage-b-sat-gate`, `>= 2` strictly upgraded clusters pre-VAL, `VOID_PLACEBO_DEGENERATE`, `VOID_BUDGET_EXCEEDED`, 5-contrast Berger IUT (`p1 < 0.05`) on bit-exact `B = 1` `EVAL_TIER2_40` + `EVAL_TIER1_16` + `EVAL_OOD_16` + `B = 1` retention, and conditional 6-arm `environment-lab @ 63e9b8c` blind lockbox.
- **Budget Projection (Anchored Strictly to `v7`/`v8` Live GB10 Measurements):**
  - `DEV`: `search_g1 (554s)` + `train_g1 (880–1,027s)` + `gate_g1 (1,850s)` + `search_stage_b (780s)` + `train_stage_b (1,538–1,900s)` + `gate_stage_b (1,000s)` = **`6,602s` typical (`7,161s` 4/4 worst-case) `<= 7,200s`**.
  - `VAL` (100% Bit-Exact Same-Server `B = 1` incl. 6-Arm Blind Lockbox): `5,012s + 1,300s` = **`6,312s <= 7,200s`**.
