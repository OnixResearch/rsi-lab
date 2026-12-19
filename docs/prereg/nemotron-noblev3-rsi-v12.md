# Preregistration: `Nemotron-NobleV3-RSI-v12` (Sprint 76 v12 — Calibrated `16×` Parent-Anchored Surprise Stage-B + Dead-Loop-Init Canonicalization + Certified Noble CA Store Paired Gate)

- **Date:** 2026-12-19
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (authoritative bit-exact Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v12.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `kiln: term-121 fleet_cluster_not_leader 503 on claim writes (read-only kiln_claims works, 0 competing claims); OnixResearch/data-lab @ d1526c9, OnixResearch/environment-lab @ d322362, OnixResearch/inference-lab @ 4b23377, OnixResearch/noble-lang @ 9716802a, OnixResearch/colab-gpu-pool @ 40f3661 landed.`

## 1. Exact Delta Over `v11` (Vault Note `141`)

In `v11`, Stage A passed cleanly with **zero losses** (`DEV_GUARD_32`: `10/32 -> 15/32`, `+5W : 0L`, `p1 = 0.03125`, `0` chat/retention losses) and `g2_c0` (`noble_t2_q16_gemv_relu`) upgraded **`+3W : 0L` (`0/4 -> 3/4 = 75%`)**, while `g2_c2` (`noble_t2_tlv_stream`) stayed `0/4` (`HOLD_STAY_DEV`, `0.0s` VAL, `0` lockbox calls).

DEV-only root-cause diagnosis & controlled calibration on `v11` + `v7`/`v8` DEV pools isolated and fixed **three exact, domain-agnostic defects**:
1. **Dead Shadowed Loop-Init Cleanup (`strip_dead_shadowed_for_inits` in `tools/nemotron-rsi/noble_v3_tasks.py`):**
   - `5/5` of `v11` `g2_c2_pos.jsonl` contained a dead `let mut j: u64 = 0u64;` immediately above `for j in 0..rlen {`, priming `100% E_R2N_UNBOUNDED_LOOP_FORBIDDEN`.
   - `canonicalize_verified_output` now strips any dead `let [mut] <v> ...;` immediately shadowed by `for <v> in ... {` when `<v>` is not referenced after the `for` block (unit-tested in `tests/test_noble_v3_rsi.py`).
2. **Parent-Anchored Warm-Start KL + Moderate `16×` Surprise Weighting (Symmetric Across `G2`, `frozen_G0`, `placebo`):**
   - In `v11`, `g2_c2` warm-started from `g1_c2` suffered `mean_kl = 1.2942` (`150×` higher than `g2_c0`'s `0.0086`) because KL stayed anchored to `G0_raw`, while uniform SFT (`alpha = 0.0`) diluted the critical 2 loop-header tokens across ~400 boilerplate tokens.
   - `train-stage-b` now runs with `--kl-anchor-init-adapter` (`Step-0 KL = 0.0` relative to promoted `G1`, content-addressed by parent adapter SHA-256) and calibrated `16×` dynamic-range surprise weighting (`--surprise-weight-alpha 1.5 --surprise-weight-floor 0.25 --surprise-weight-cap 4.0`, `6` steps, `lr = 1.8e-4`, `kl_beta = 0.02`, `grad_accum = 2`) — eliminating the `160×` `.wrapping_and` over-boost seen in `v8`.
   - **Pre-Freeze DEV Calibration Evidence (strictly DEV, zero VAL/EVAL/lockbox):**
     - `g2_c2` (`noble_t2_tlv_stream`): `0` `while` loops (`0/12`), `0` `.wrapping_and` hallucinations, `kl = 0.0125` (**103×** lower than `v11`), jumping from `0/8` baseline to **`6/8 (75%)`** across `v7` + `v8` `DEV_CG2` (`3/4` on `v7`, `3/4` on `v8`).
     - `g2_c0` (`noble_t2_q16_gemv_relu`): held **`3/4 (75%)`** (`+3W : 0L`, `loss = 0.170`, `kl = 0.0084`, `450.6s`) on `v11` `DEV_CG2` — zero degradation from uniform SFT (`3/4`).
3. **Self-Hosted Certified Noble CA Store Paired Gate & Cross-Wave `data-lab` Hygiene:**
   - `should_admit_g1_cluster` now executes our triple-kernel Lean 4.35 formally proved native Noble kernel (`rsi-noble-ca paired-gate`, `@ct`, verified against Noble Mantle CA Store receipts before `dlopen`) with fail-closed parity checks and logs `noble_paired_gate` receipt digests into `gen1_dev_gate.json`.
   - Node 0 enforces `100%` exclusion of ALL `44` `v1`–`v11` exposed DEV/EVAL manifests BOTH in `prepare-corpus --exclude-manifest` AND cryptographically inside `OnixResearch/data-lab @ d1526c9` (`audit-multigen-lineage --prior-exposed ...`) on fresh `--base-seed 2028111601`.
   - Blind lockbox uses upgraded `OnixResearch/environment-lab @ d322362` (`noble-nssa-t2`, `5` cohorts = `20` blind kernels / `400` hidden tests/arm).

## 2. `v11`-Anchored Compute Budget (`0.0s` Resident Trainer Load)

| Budget Bucket | Stage | Projected (`2` / `3` Stage-B Clusters) | Hard Cap |
| --- | --- | ---: | ---: |
| **DEV** | `search-g1` + `train-g1` + `gate-g1` (`cg1=6`) | `~2,412s` | — |
| **DEV** | `search-stage-b` + `train-stage-b` (`6` steps, `v11`-measured `~63.2s/step`) + `gate-stage-b` | `~3,955s / 4,650s` | — |
| **DEV Total** | — | **`~6,367s` (`2` clusters) / `~7,062s` (`3` clusters; fail-closed cap)** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` (`EVAL_TIER2_32`) + `5`-cohort blind lockbox | **`~4,286s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
