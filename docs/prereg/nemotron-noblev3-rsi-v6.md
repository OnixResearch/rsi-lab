# Preregistration: `Nemotron-NobleV3-RSI-v6` (Sprint 76 v6 — Paired `grad_accum=2` Multi-Task Updates + Upstream `noble-lang @ 504b1883` & `environment-lab @ f1faa4d`)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v6.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none (OnixResearch/noble-lang @ 504b1883 [28/28 tests pass] and OnixResearch/environment-lab @ f1faa4d [47/47 unit + all integration tests pass] clean and verified)`.

## 1. Scientific Hypothesis & Surgical Delta Over `v5` (Vault Note `132`)

Controlled comparison across `v2` (`grad_accum = 2`), `v4` (`grad_accum = 1`), and `v5` (`grad_accum = 1`, Vault Note `132`) isolated the single remaining Stage-A noise source:
- Under `grad_accum = 1`, `g1_c0` (`noble_t1_q4_dot`, whose tasks carry distinct random `bias`/`scale_q8`/`clamp_lim` constants) suffered single-example gradient overfitting (`final_loss = 0.0198–0.0212`, `-1L` on `v4` `DEV_CG1`, `-2L` on `v5` `DEV_GUARD_32`), even while `g1_c3` (`ct_fold`) achieved `+6W:0L` to `+8W:0L`.
- Under `grad_accum = 2` (`v2`), paired-example gradient accumulation reduced `g1_c0` loss `3.5×` (`0.0058`), achieved `0` losses across all `3/3` clusters (`[0, 2, 3]`), and transferred zero-shot to Tier-2.
- In Stage B (`has_rep = True`), `grad_accum = 2` accumulates `1` Tier-2 `pos` + `1` Tier-1 `rep` in the **same** optimizer step (true multi-task gradient descent with zero alternating-step oscillation).

`v6` restores paired `grad_accum = 2` across both Stage A and Stage B while keeping every validated `v4`/`v5` improvement:
1. Stage A: `--g1-per-family 8 --max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05` (`8` paired examples = `1.0` full epoch per cluster).
2. Stage B: `--g2-per-family 5 --g2-steps 3 --g2-lr 2.0e-4 --frozen-steps 3 --frozen-lr 2.0e-4 --grad-accum 2 --kl-beta 0.05 --replay-t1-ratio 1` (`3` Tier-2 `pos` + `3` Tier-1 `rep`, symmetric across `G2` and `frozen_G0`).
3. Retains Turn-2 feedback/`helper_bank` fix (`6da5f21a`), full `NOBLE_V3_SYSTEM_PROMPT`, `chat_template_applied = true`, `DEV_GUARD_32`, upstream `noble-lang @ 504b1883` & `environment-lab @ f1faa4d`, and `100%` exclusion of ALL `20` `v1`–`v5` DEV/EVAL manifests (`--base-seed 2028061501`).

## 2. Exact `v5`-Anchored Compute Budget (`33.89s`/micro-batch, `400s` Trainer Load)

| Budget Bucket | Stage | Planned Work | Projected (`3` Stage-B Clusters / `4` Stage-B Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `32` Tier-1 tasks (`8`/family) × `<= 2` repair turns | `~454s` | — |
| **DEV** | `train-g1` | `3` clusters × `4` steps × `grad_accum=2` (`400s` + `24 × 33.9s`) | `~1,214s` | — |
| **DEV** | `gate-g1` | `DEV_CLUSTER_GATE_G1` + `DEV_GUARD_32` + chat/ret parity | `~1,245s` | — |
| **DEV** | `search-stage-b` | `40` Tier-2 tasks (`20` `G1` + `20` `frozen_G0`) × `<= 2` turns | `~850s` | — |
| **DEV** | `train-stage-b` | `9–12` jobs × `3` steps × `grad_accum=2` (`400s` + `54–72 × 33.9s`) | `~2,231s / 2,841s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~480s` | — |
| **DEV Total** | — | — | **`~6,474s / 7,084s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_24` (`336` `B=1` calls) + `5`-cohort blind lockbox (`400` hidden tests/arm) | **`~3,950s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), fail-closed `_enforce_dev_budget_cap`, `0.0` existing-campaign `α` spent.
