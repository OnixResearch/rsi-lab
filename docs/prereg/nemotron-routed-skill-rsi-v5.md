# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v5` (Path A Difficulty-Ladder `K = 4` — `14`-Step `G1` + Bit-Exact `B = 1` `DEV_GUARD_32`)

- **Status:** Frozen Pre-GPU Preregistration (Directly Refining `v4` `Vault Note 82`)
- **Date:** 2026-12-06
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

## 1. Exact Three Surgical Refinements Over `v4` (Zero Redesign, Zero Gate Loosening)

`v4` (`Vault Note 82`) confirmed Path A's core structural hypothesis at bit-exact `B = 1` (**Tier-2 zero-shot transfer `G0 = 5/16 (31.25%) → G1 = 9/16 (56.25%, +25.0 pp, 5W:1L)`**, leaving `43.75%` headroom for `G2`), while catching two exact Stage-A defects before touching `VAL`:
1. **Symmetric `repair_temp = 0.85` from Step 1:** Eliminates `v4`'s `526.9s` `distinct = 0.8909` retry (`0.9273` measured at `0.85`), applied identically to `search-g1`, `G1` `search-stage-b`, and `frozen_G0` `search-stage-b`.
2. **`14`-Step `G1` Training (`lr = 2.4e-4`, `kl_beta = 0.05`):** Fixes `v4`'s `10`-step `0.625`-epoch undertraining (`5` SFT updates saw only `5/9` positives in `g1_c1` and `5/8` in `g1_c3`), delivering `~0.9–1.4` epochs matching `v1`/`v3`'s `+31–35 pp` mastery.
3. **Bit-Exact `B = 1` `DEV_GUARD_32` (`max_workers = 1`):** Eliminates the Mamba-2 `B = 12` jitter that erased `+2` net wins in `v4` (`5W:1L` at `B = 1` vs `4W:2L` at `B = 12`) in both `baseline` and `train-and-gate-g1`.

## 2. Corpus, Controls, Gates & Budget

- **Fresh Zero-Overlap Seed:** `base_seed = 2026121500` excluding `100%` of `v1`, `v2`, `v3`, AND `v4` `EVAL_CONFIRM` manifests (`368` prior eval fingerprints excluded), verified `0` leaks by Rust `data-lab audit-multigen-lineage`.
- **Stage-B Training Schedule (Single PyTorch Load, `grad_accum = 1`, `max_seq_len = 4096`, `max_epochs = 2.0`):**
  - `g2_c0..3`: `10` steps, `lr = 2.6e-4`, warm-started from `g1_c{c}` on `G1` Tier-2 recoveries + replay (`g2_rep + g1_pos + g1_rep[:4]`).
  - `frozen_c0..3`: `14` cold steps (`+40%` more Stage-B steps than `g2`), `lr = 2.4e-4`, from `G0_raw` on `frozen_G0` recoveries + full `G0` replay.
  - `placebo_c0..3`: `10` steps, `lr = 2.6e-4`, warm-started from `g1_c{c}` on cross-cluster deranged Tier-2 pairs (`CPU exec_pass_rate <= 0.05`).
- **All Binding Gates Unchanged from `v4`:** `g1-dev-gate` (`len(admitted_g1) >= 2`, `DEV_GUARD_32` `>= +6.0 pp` & `p1 <= 0.10`, `0` chat losses, `<= 1` coding loss, `trunc <= 5%`, `think == 0`, `distinct >= 90%`), `search-stage-b` (`g2_turn0_rate <= 0.70`, `>= 2` clusters with `>= 3` recoveries), pre-VAL `>= 2` strictly upgraded clusters (`g2_c{c} != g1_c{c}`), `EVAL_CONFIRM` 5-contrast Berger IUT (`p1 < 0.05`) on bit-exact `B = 1` `EVAL_TIER2_48` + `EVAL_TIER1_16` + `EVAL_OOD_16` + `B = 1` retention, and conditional 48-task 6-arm blind external `environment-lab` `python-algo` lockbox at `B = 1`.
- **Budget Projection (Calibrated Strictly to Measured `v4` Timings):**
  - `DEV`: `baseline (772s)` + `search_g1 (427s)` + `train_g1 (980s)` + `gate_g1 (1,052s)` + `search_stage_b (720s)` + `train_stage_b (1,950s)` + `gate_stage_b (850s)` = **`6,751s <= 7,200s`** (`449s` safety margin!).
  - `VAL` (100% Bit-Exact `B = 1` incl. 6-arm Blind Lockbox): **`5,912s <= 7,200s`** (`1,288s` safety margin!).
