# Preregistration: `Nemotron-NobleV3-RSI-v10` (Sprint 76 v10 — Hardened 6-Task `DEV_CG1` Admission + Calibrated 6-Step Uniform Stage-B & Powered `EVAL_TIER2_32`)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (authoritative bit-exact Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v10.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883, OnixResearch/environment-lab @ f1faa4d, OnixResearch/lattice --data-dir isolation, and OnixResearch/colab-gpu-pool @ b523efe verified live)`.

## 1. Exact Delta Over `v9` (Vault Note `136`)

`v9` stopped cleanly at Stage A (`HOLD_STAY_DEV`, `2,394.75s` DEV, `0.0s` VAL, `0` lockbox calls) with `5W : 3L` (`net = +2`, 1 task short of `net >= 3`). DEV diagnostics (`task-4981` + `task-4986`) showed:
- `g1_c3` (`ct_fold`) gained **`+5W : 0L (p1 = 0.031)`** and `g1_c2` (`tlv_frame`) held **`8/8 (0L)`**.
- All `3` losses came from `g1_c0` (`q4_dot`, `3/8 -> 0/8`, `E_R2N_MIXED_SIGNEDNESS`) slipping past the small `4`-task `DEV_CG1` admission gate (`0W:0L`) — whereas in `v7` and `v8`, `DEV_CG1` rejected regressing `g1_c0` and `G1` passed `DEV_GUARD_32` with `+8W:0L` and `+7W:2L`.

**Single Targeted Fix for `v10`:**
- Raise `--cg1-per-family` from `4` to **`6`** (`24` DEV_CG1 tasks, costing only `~15s` DEV at `B = 12` concurrency) to harden per-cluster Stage-A admission filtering before `DEV_GUARD_32`.
- Retain ALL `v4`/`v6`/`v7`/`v8`/`task-4889`-proven settings:
  - Stage A: `--max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0`
  - Stage B (symmetric across `G2`, `frozen_G0`, `placebo`): `--g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --surprise-weight-alpha 0.0 --replay-t1-ratio 1 --stage-b-pos-all-solved`
  - `EVAL_CONFIRM`: `--eval-t2-per-family 8` (`EVAL_TIER2_32`) + `5`-cohort blind single-use `noble-nssa-t2` lockbox (`20` blind kernels / `400` hidden tests/arm).
- **Split Hygiene:** Fresh `--base-seed 2028101501`, `100%` exclusion of ALL `36` `v1`–`v9` exposed DEV/EVAL manifests (`data-lab audit-multigen-lineage PASS`, `0` leaks/dups).

## 2. `v8`/`v9`-Anchored Compute Budget (`0.0s` Resident Trainer Load)

| Budget Bucket | Stage | Projected (`2` / `3` Stage-B Clusters) | Hard Cap |
| --- | --- | ---: | ---: |
| **DEV** | `search-g1` + `train-g1` + `gate-g1` (`cg1=6`) | `~2,410s` | — |
| **DEV** | `search-stage-b` + `train-stage-b` (`6` steps, `~56s/step`) + `gate-stage-b` | `~3,778s / 4,338s` | — |
| **DEV Total** | — | **`~6,188s / 6,748s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` (`EVAL_TIER2_32`) + `5`-cohort blind lockbox | **`~4,286s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
