# Preregistration: `Nemotron-NobleV3-RSI-v9` (Sprint 76 v9 — Calibrated 6-Step Uniform Stage-B Sleep Consolidation & Powered `EVAL_TIER2_32` on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (authoritative bit-exact Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v9.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883 [28/28 tests pass], OnixResearch/environment-lab @ f1faa4d [47/47 unit + all integration tests pass], and OnixResearch/colab-gpu-pool @ b523efe verified live; Kiln Raft leader transient 503/504 on secondary repo claim while primary 3-Spark GPU claims remain open)`.

## 1. Scientific Diagnosis & Controlled DEV Calibration Proof Over `v8` (Vault Note `135`)

`v8` (Vault Note `135`) passed Stage A (`DEV_GUARD_32: +15.63 pp, 7W:2L, p1 = 0.0898`, `0` chat/retention losses), passed Stage-B search (`G1 12/20 vs frozen_G0 11/20`), achieved our **3rd consecutive strict `g2_c0` upgrade** (`+1W:0L` vs `G1` & `G0`), and completely eliminated all `while`/`loop` errors on `g2_c2` (`0` `E_R2N_UNBOUNDED_LOOP_FORBIDDEN`), stopping cleanly at `DEV` (`6,477.99s <= 7,200.0s`, `0` VAL/lockbox calls) solely because `g2_c2` hallucinated `.wrapping_and(...)` on line 42 across `4/4` `DEV_CG2` `tlv_stream` tasks.

**Controlled DEV Diagnostics on `v8` Stage-B DEV Data (`ZERO` VAL/EVAL touched):**
1. **Root Cause Isolation (`task-4849` / `task-4878` / `task-4884`):** Even after moderating surprise bounds (`alpha = 1.0, floor = 0.25, cap = 4.0, kl_beta = 0.03`), `g2_c2` still emitted `.wrapping_and` / `.wrapping_xor` while `G0_raw`, `g1_c2`, and `frozen_c2` all failed `tlv_stream` with a semantic algorithmic bug (`E_EVAL_WRONG_RETURN`, inventing a bogus `inner_acc`). Because `g1_c2` had *already* shifted `+` to `.wrapping_add(...)`, upweighting tokens by `-lp(G0_raw)` double-boosted `.wrapping_` tokens on top of `g1_c2` until `.wrapping_and` / `.wrapping_xor` beat `&` / `^`.
2. **Controlled DEV Calibration Breakthrough (`task-4889`):** Setting **`--surprise-weight-alpha 0.0`** (standard uniform SFT) with **`6` steps, `lr = 1.8e-4`, `kl_beta = 0.02`, `grad_accum = 2`** (symmetric across `G2`, `frozen_G0`, `placebo`) on `v8`'s exact cluster-2 DEV data achieved:
   - `g2_c2`: `loss = 0.0071`, `mean_kl = 0.0216`, **`3/4 (75.0%)`** on held-out `DEV_CG2` (`0` `.wrapping_and`, `0` `while`/`loop` errors) — **`+3W : 0L` vs `G0_raw` (`0/4`), `+3W : 0L` vs `G1` (`0/4`), and `+3W : 0L` vs `frozen_G0` (`0/4`)** (`+75.0 pp` pure causal `G0 -> G1 -> G2` inheritance gap, `upgraded = true`!).
   - Combined with `g2_c0` (`+2W:0L` in both `v6` and `v7` under uniform `alpha = 0.0, kl_beta = 0.02`), BOTH `c0` and `c2` cleanly pass `DEV_CLUSTER_GATE_G2` (`>= 2` strictly upgraded clusters).
3. **Statistical Power Calibration for `EVAL_CONFIRM` (`--eval-t2-per-family 8` -> `EVAL_TIER2_32`):**
   - Exact one-sided McNemar `p1 < 0.05` on all 5 Berger IUT contrasts requires `>= 5W : 0L` (`p1 = 0.03125`; `4W : 0L` gives `p1 = 0.0625`).
   - Raising `--eval-t2-per-family` from `6` (`24` tasks) to **`8` (`32` tasks)** raises `G2_vs_frozen_G0` statistical power on `c2` (`75%` vs `0%`) from `~53%` to **`~89%`** for only `~336s` extra VAL time (`~4,286s <= 7,200.0s`).

## 2. Exact Frozen Configuration & `v8`/`task-4889`-Anchored Budget (`0.0s` Resident Trainer Load)

- **Stage A (Unchanged from `v7`/`v8`):** `--g1-per-family 8 --max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0`
- **Stage B (Symmetric across `G2`, `frozen_G0`, `placebo`):** `--g2-per-family 5 --g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --surprise-weight-alpha 0.0 --replay-t1-ratio 1 --stage-b-pos-all-solved`
- **Split Hygiene:** Fresh `--base-seed 2028091501`, `100%` exclusion of ALL `32` `v1`–`v8` exposed DEV/EVAL manifests (`data-lab audit-multigen-lineage PASS`, `0` leaks/dups).

| Budget Bucket | Stage | Planned Work | Projected (`2` / `3` Stage-B Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` + `train-g1` + `gate-g1` | `v8` measured (`0.0s` trainer load) | `~2,418s` | — |
| **DEV** | `search-stage-b` | `40` Tier-2 tasks (`20` `G1` + `20` `frozen_G0`) | `~1,065s` | — |
| **DEV** | `train-stage-b` | `6` steps (`placebo` capped at `5` by `max_epochs=2.0`), `0.0s` load, `~56s/step` (`task-4889`) | `~2,240s / 2,800s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~473s` | — |
| **DEV Total** | — | — | **`~6,196s / 6,756s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_32` + `5`-cohort blind `noble-nssa-t2` lockbox (`20` blind kernels / `400` hidden tests/arm) | **`~4,286s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
