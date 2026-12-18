# Preregistration: `Nemotron-NobleV3-RSI-v7` (Sprint 76 v7 — 3-Spark Parallel Fleet + Resident `--network none` Trainer + 4-Step `kl=0.02` Stage-B Convergence)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (dual warm Option-2 `hot_lora=1` vLLM servers across `spark-6d1b` + `spark-e442`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v7.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883 [28/28 tests pass] and OnixResearch/environment-lab @ f1faa4d [47/47 unit + all integration tests pass] clean and verified)`.

## 1. Scientific Hypothesis & Surgical Deltas Over `v6` (Vault Note `133`)

`v6` (Vault Note `133`) delivered our first strict `G0 -> G1 -> G2` weight-space upgrade on real Noble v3 Tier-2 kernels (`g2_c0` `noble_t2_q16_gemv_relu`: `+2W:0L` vs `G1`, `+1W:0L` vs `G0`), after Stage A admitted `3/3` clusters (`+21.88 pp, 8W:1L, p1 = 0.0195`) and Stage-B search beat `frozen_G0` `13/20 (65%)` vs `10/20 (50%)` across `3` clusters (`[0, 1, 2]`). DEV diagnostics on `v6` showed that with only `3` Stage-B steps (`0.6` epoch) and `kl_beta = 0.05`, `g2_c2` (`tlv_stream`, `5/5` clean `for _step in 0..32u64` solves) still fell back to `G0`'s `while` prior on `DEV_CG2` (`E_R2N_UNBOUNDED_LOOP_FORBIDDEN`), and `g2_c1` (`slab_batch`) missed by 1 `mut` / `.wrapping_xor` typo.

`v7` combines our 3-Spark fleet acceleration with a targeted Stage-B convergence upgrade:
1. **3-Spark Fleet Speedup (Zero Numerical Change):**
   - Dual-Spark warm hot-LoRA serving (`spark-6d1b` + `spark-e442` via env-passed `--peer-endpoint` / `--peer-host`), verified bit-exact via `_verify_fleet_parity`, cutting inference wall-clock `~2×`.
   - Offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0` (`tools/nemotron-rsi/routed_skill_trainer.py --daemon-dir`, `RSI_TRAINER_DAEMON_DIR`, bounded `MAX_REF_CACHE_ENTRIES = 512`), eliminating `~800s` (`400s × 2`) of cold BF16 model reloads from BOTH `DEV worker_secs` and wall-clock!
2. **Stage-B Convergence Upgrade (`+33%` Paired Updates, `2.5×` Lower KL Tether):**
   - Stage A unchanged from `v6`: `--g1-per-family 8 --max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05`.
   - Stage B: `--g2-per-family 5 --g2-steps 4 --g2-lr 2.2e-4 --frozen-steps 4 --frozen-lr 2.2e-4 --grad-accum 2 --kl-beta 0.02 --replay-t1-ratio 1` (`4` paired multi-task steps = `8` examples/job, symmetric across `G2` and `frozen_G0`).
   - Excludes ALL `24` exposed DEV/EVAL manifests from `v1`–`v6` on fresh `--base-seed 2028071501`.

## 2. Exact `v6`-Anchored Compute Budget (3-Spark Fleet, Resident Trainer `load_secs = 0.0`)

| Budget Bucket | Stage | Planned Work | Projected Worker-Secs (`Wall-Secs` on 3 Sparks) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `32` Tier-1 tasks (`8`/family) × `<= 2` turns | `~410s` (`~210s` wall) | — |
| **DEV** | `train-g1` | `3` clusters × `4` steps × `grad_accum=2` (`0s` load!) | `~800s` (`~800s` wall) | — |
| **DEV** | `gate-g1` | `DEV_CG1` + `DEV_GUARD_32` + chat/ret parity | `~1,226s` (`~620s` wall) | — |
| **DEV** | `search-stage-b` | `40` Tier-2 tasks (`20` `G1` + `20` `frozen_G0`) | `~965s` (`~490s` wall) | — |
| **DEV** | `train-stage-b` | `9` jobs × `4` steps × `grad_accum=2` (`0s` load!) | `~2,596s` (`~2,596s` wall) | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~555s` (`~280s` wall) | — |
| **DEV Total** | — | — | **`~6,552s` worker (`~83 min` wall)** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_24` + `5`-cohort blind lockbox (`400` hidden tests/arm) | **`~3,950s` worker (`~33 min` wall)** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
