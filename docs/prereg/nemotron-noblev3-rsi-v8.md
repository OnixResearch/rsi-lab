# Preregistration: `Nemotron-NobleV3-RSI-v8` (Sprint 76 v8 — G0-Surprise-Weighted Stage-B Sleep Consolidation on Real Noble v3 Systems Kernels)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (authoritative bit-exact Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` resident `nemotron-trainer-daemon` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v8.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883 [28/28 tests pass], OnixResearch/environment-lab @ f1faa4d [47/47 unit + all integration tests pass], and OnixResearch/colab-gpu-pool @ b523efe verified live)`.

## 1. Scientific Hypothesis & Controlled DEV A/B Evidence Over `v7` (Vault Note `134`)

`v7` (Vault Note `134`) proved our resident `--network none` trainer daemon (`0.0s` cold reload, `dev_secs = 5,718.25s <= 7,200.0s`), passed Stage A with zero losses (`DEV_GUARD_32: +25.00 pp, 8W:0L, p1 = 0.003906`), and replicated strict `G0 -> G1 -> G2` weight-space upgrade on `g2_c0` (`noble_t2_q16_gemv_relu`: `+2W:0L` vs `G1` & `G0`).

On `g2_c2` (`noble_t2_tlv_stream`), DEV diagnostics (`task-4706` + `task-4713`) isolated why uniform per-token SFT failed to generalize (`0/4` on held-out `DEV_CG2` despite `final_loss = 0.00532` and `22/22` pass on its own training example): ~98% of completion tokens already have `P_G0 > 0.95`, drowning out the ~5 critical `G0`-error tokens (`for _step`, `for j` vs `while`/`loop`) by `~50:1`.

**G0-Surprise Token Weighting (`tools/nemotron-rsi/routed_skill_trainer.py::compute_surprise_token_weights`, `--surprise-weight-alpha 2.0`, 100% general & symmetric across `G2`, `frozen_G0`, and `placebo`):**
- Weights each completion token by `w_t = clamp(0.05 + alpha * (-lp_ref_t), 0.05, 8.0)` mean-normalized to `1.0` (reusing already-cached `G0_raw` `lp_ref`, zero extra compute), while keeping the KL anchor uniform so easy tokens remain protected.
- **Controlled DEV A/B Proof on `v7`'s Exact 5 `tlv_stream` Examples (`6` steps, `lr = 1.8e-4`):**
  - Control (`task-4706`, uniform `alpha = 0.0`): `g2_c2 = 0/4 (0%)`, `frozen_c2 = 0/4 (0%)` on held-out `DEV_CG2`.
  - Treatment (`task-4735`, `alpha = 2.0`, `kl_beta = 0.02`): **`g2_c2 = 4/4 (100%!)`** (`22/22` on all 4 held-out `DEV_CG2` tasks!) vs **`frozen_c2 = 0/4 (0%)`** (`+100.0 pp, +4W:0L` pure causal multi-generation inheritance gap!).

## 2. Exact Frozen Configuration & `v7`-Anchored Budget (`0.0s` Resident Trainer Load)

- **Stage A (Unchanged from `v7`):** `--g1-per-family 8 --max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0`
- **Stage B (Symmetric across `G2`, `frozen_G0`, `placebo`):** `--g2-per-family 5 --g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --surprise-weight-alpha 2.0 --replay-t1-ratio 1 --stage-b-pos-all-solved`
- **Split Hygiene:** Fresh `--base-seed 2028081501`, `100%` exclusion of ALL `28` `v1`–`v7` exposed DEV/EVAL manifests (`data-lab audit-multigen-lineage PASS`).

| Budget Bucket | Stage | Planned Work | Projected (`2` / `3` Stage-B Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` + `train-g1` + `gate-g1` | `v7` measured (`0.0s` trainer load) | `~2,337s` | — |
| **DEV** | `search-stage-b` | `40` Tier-2 tasks (`20` `G1` + `20` `frozen_G0`) | `~921s` | — |
| **DEV** | `train-stage-b` | `6` steps (`placebo` capped at `5` by `max_epochs=2.0`), `0.0s` load, `62s/step` | `~2,790s / 3,160s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~446s` | — |
| **DEV Total** | — | — | **`~6,494s / 6,864s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_24` + `5`-cohort blind `noble-nssa-t2` lockbox (`400` hidden tests/arm) | **`~3,950s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
