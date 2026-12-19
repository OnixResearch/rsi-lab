# Preregistration: `Nemotron-NobleV3-RSI-v11` (Sprint 76 v11 — Ceiling-Gated Stage-A Admission + Calibrated 6-Step Uniform Stage-B & Powered `EVAL_TIER2_32`)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (authoritative bit-exact Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v11.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883, OnixResearch/environment-lab @ f1faa4d, OnixResearch/lattice --data-dir isolation, and OnixResearch/colab-gpu-pool @ b523efe verified live)`.

## 1. Exact Delta Over `v10` (Vault Note `137`)

`v9` and `v10` both stopped at Stage A (`HOLD_STAY_DEV`, `0` VAL/lockbox calls) for the exact same domain-agnostic reason: an unsaturated cluster (`G0 = 50% < 75%`) with zero `DEV_CG1` improvement (`0W:0L`) slipped past legacy `net >= 0` and injected `-2L..-3L` uncompensated regression onto `DEV_GUARD_32` (`v9`: `5W:0L -> 5W:3L`; `v10`: `4W:0L -> 4W:2L`, `B=1` `5W:0L -> 5W:2L`).

**Single Principled, Domain-Agnostic Fix (`should_admit_g1_cluster`, `--g1-ceiling-pass-rate 0.75`):**
- Always requires `net >= 0` and `final_loss <= max_train_loss`.
- On any unsaturated cluster (`g0_pass_rate < 0.75`), requires **strict improvement (`net > 0`)** to admit the adapter.
- On a near-ceiling cluster (`g0_pass_rate >= 0.75`, e.g. `5/6 = 83%`–`6/6 = 100%`), admits at `net >= 0` to preserve ceiling mastery for `G1 -> G2` warm-start inheritance.
- Unit-tested in `tests/test_noble_v3_rsi.py::test_should_admit_g1_cluster_rejects_zero_gain_below_ceiling`.
- Preserves ALL `v4`/`v6`/`v7`/`v8`/`task-4889`-proven settings:
  - Stage A: `--cg1-per-family 6 --max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0 --g1-ceiling-pass-rate 0.75`
  - Stage B (symmetric across `G2`, `frozen_G0`, `placebo`): `--g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --surprise-weight-alpha 0.0 --replay-t1-ratio 1 --stage-b-pos-all-solved`
  - `EVAL_CONFIRM`: `--eval-t2-per-family 8` (`EVAL_TIER2_32`) + `5`-cohort blind single-use `noble-nssa-t2` lockbox (`20` blind kernels / `400` hidden tests/arm).
- **Split Hygiene:** Fresh `--base-seed 2028111501`, `100%` exclusion of ALL `40` `v1`–`v10` exposed DEV/EVAL manifests (`data-lab audit-multigen-lineage PASS`, `0` leaks/dups).

## 2. `v8`/`v10`-Anchored Compute Budget (`0.0s` Resident Trainer Load)

| Budget Bucket | Stage | Projected (`2` / `3` Stage-B Clusters) | Hard Cap |
| --- | --- | ---: | ---: |
| **DEV** | `search-g1` + `train-g1` + `gate-g1` (`cg1=6`) | `~2,456s` | — |
| **DEV** | `search-stage-b` + `train-stage-b` (`6` steps, `~56s/step`) + `gate-stage-b` | `~3,778s / 4,338s` | — |
| **DEV Total** | — | **`~6,234s / 6,794s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` (`EVAL_TIER2_32`) + `5`-cohort blind lockbox | **`~4,286s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
