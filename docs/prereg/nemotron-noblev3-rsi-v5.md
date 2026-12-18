# Preregistration: `Nemotron-NobleV3-RSI-v5` (Sprint 76 v5 — Upstream `noble-lang` Buffer-Diff Offset Fix + `environment-lab` Binary Layout Spec)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v5.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/noble-lang: E_EVAL_WRONG_BUFFER truncated buffer diffs to bytes 0..16 -> 504b1883 (28/28 tests pass); OnixResearch/environment-lab: noble_q16_gemv_relu omitted signed int8 x packed-int4 binary layout -> f1faa4d (47/47 unit + all integration tests pass)`.

## 1. Scientific Hypothesis & Surgical Deltas Over `v4` (Vault Note `131`)

`v4` (Vault Note `131`) achieved a decisive Stage-A (`G0 -> G1`) breakthrough on real Noble v3 systems kernels (`search_g1 = 32/40 (80.0%)`, `DEV_GUARD_32: 10/32 -> 18/32 (+25.00 pp, 8W:0L, p1 = 0.003906)`, `0` chat/retention losses, `reload_max_diff = 0.0`), then stopped cleanly at `stage-b-sat-gate` (`0` VAL/lockbox calls) because two upstream defects starved Clusters 0 and 1. `v5` incorporates both upstream Rising-Tide fixes plus a calibrated `lr = 1.5e-4` Stage-A schedule:

1. **Upstream `OnixResearch/noble-lang @ 504b1883` (`E_EVAL_WRONG_BUFFER` exact offset + `u64_le` diff):**
   - Replaces blind `&bytes[..16]` truncation with `format_buffer_mismatch` reporting the first differing byte offset, aligned 16-byte window, and `u64_le` word values, unblinding `noble_t1_slab_op` and `noble_t2_slab_batch`.
2. **Upstream `OnixResearch/environment-lab @ f1faa4d` + `tools/nemotron-rsi/noble_v3_tasks.py` (`noble_t2_q16_gemv_relu` binary layout spec):**
   - Adds the unambiguous signed `int8` x packed-`int4` binary packing specification matching Tier-1 `noble_t1_q4_dot` to both `rsi-lab` and the blind `noble-nssa-t2` lockbox.
   - **Live DEV smoke (`task-4357`, fresh seed `20289901`):** `noble_t2_q16_gemv_relu` jumped `0/6 -> 3/3 (100%)` (`1` Turn 0 + `2` recovered), `noble_t2_slab_batch` hit `2/3 (67%)`, `noble_t1_slab_op` hit `1/3 (33%)`, `trunc = 0.0`, `distinct = 0.9048`.
3. **Calibrated `grad_accum = 1` Training & 100% Exclusion of `v1`–`v4`:**
   - Stage A: `--max-steps 5 --grad-accum 1 --lr 1.5e-4 --kl-beta 0.05` (matching `v2`'s `0`-loss `lr = 1.5e-4` so `g1_c0` does not overshoot `4/4` `G0` on `DEV_CG1`, while keeping `5` optimizer updates).
   - Stage B: `--g2-steps 5 --g2-lr 1.8e-4 --frozen-steps 5 --frozen-lr 1.8e-4 --grad-accum 1 --kl-beta 0.05 --replay-t1-ratio 1` (`3` Tier-2 `pos` + `2` Tier-1 `rep`, symmetric across `G2` and `frozen_G0`).
   - Excludes ALL `16` exposed DEV/EVAL manifests from `v1`, `v2`, `v3`, and `v4` on fresh `--base-seed 2028051501`.

## 2. Exact `v4`-Anchored Compute Budget (`33.88s`/step @ `grad_accum=1`, `392.1s` Trainer Load)

| Budget Bucket | Stage | Planned Work | Projected (`3` Clusters / `4` Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `40` Tier-1 tasks (`10`/family) × `<= 2` repair turns | `~530s` | — |
| **DEV** | `train-g1` | `3–4` clusters × `5` steps (`392s` load + `15–20 × 33.9s`) | `~900s / 1,070s` | — |
| **DEV** | `gate-g1` | `DEV_CLUSTER_GATE_G1` + `DEV_GUARD_32` + chat/ret parity | `~1,302s` | — |
| **DEV** | `search-stage-b` | `48` Tier-2 tasks (`24` `G1` + `24` `frozen_G0`) × `<= 2` repair turns | `~950s` | — |
| **DEV** | `train-stage-b` | `9–12` jobs × `5` steps (`392s` load + `45–60 × 33.9s`) | `~1,918s / 2,426s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~480s` | — |
| **DEV Total** | — | — | **`~6,080s / 6,758s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_24` (`336` `B=1` calls) + `5`-cohort blind lockbox (`400` hidden tests/arm) | **`~3,950s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
