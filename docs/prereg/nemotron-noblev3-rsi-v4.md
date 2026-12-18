# Preregistration: `Nemotron-NobleV3-RSI-v4` (Sprint 76 v4 — Turn-2 Feedback+Helper Fix & `grad_accum=1` Chat-Template-Aligned Noble v3 RSI)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Review `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`, incorporating reviewer's `--max-steps 6` / `--g2-steps 5 --frozen-steps 5` `3-pos + 2-rep` Stage-B parity schedule)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v4.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/noble-lang: eval-json, early return, if-expressions, lexical shadowing, Rust unary ! bitwise-NOT fix, and .wrapping_neg() -> aa3eb9c5..90d6e948 (27/27 tests pass); OnixResearch/environment-lab: blind single-use noble-nssa-t2 lockbox + 2-vault atomic StoreWorld noble_slab_batch -> ed919ef..435938f (47/47 unit + all integration tests pass)`.

## 1. Scientific Hypothesis & Surgical Deltas Over `v3` (Vault Note `130`)

`v3` (Vault Note `130`) revealed a concrete harness defect in `tools/nemotron-rsi/sleep_scale_stage.py:318`: on Turn 2 (`turn % 2 == 0`), Tier-1 Noble tasks silently threw away BOTH `noble-rust-to-nssa` verifier feedback AND in-family `helper_bank` solutions to re-run bare `prompt0`, starving `noble_t1_ct_fold` (`2/8`) and `noble_t1_slab_op` (`0/8`). `v4` applies two surgical fixes:

1. **Preserve Verifier Feedback + `helper_bank` on Every Noble Repair Turn (`tools/nemotron-rsi/sleep_scale_stage.py:318`):**
   - For `noble_spec`, drop `prior_code` ONLY when verbatim copy-anchoring occurs (`stuck == True`), while STILL passing `task.format_prompt(helper_snippets=helpers)`.
   - All other turns pass full `noble-rust-to-nssa` error + failing vector args + verified `helper_bank` solutions from Turn 1.
2. **`grad_accum = 1` Chat-Template-Aligned Training (`v32`-Proven Schedule) + Full `DEV_GUARD_32`:**
   - Stage A: `--g1-per-family 10 --max-steps 6 --grad-accum 1 --lr 1.8e-4 --kl-beta 0.05` (`6` full Tier-1 optimizer updates at `32.4s/step` — `50%` more updates than `v2`'s `4` updates that achieved `final_loss = 0.0057` and `3/3` cluster admission!).
   - Stage B: `--g2-per-family 6 --g2-steps 5 --g2-lr 2.0e-4 --frozen-steps 5 --frozen-lr 2.0e-4 --grad-accum 1 --kl-beta 0.05 --replay-t1-ratio 1` (`3` Tier-2 `pos` + `2` Tier-1 `rep` updates alternating per step at `32.4s/step`, ending on a Tier-2 `pos` update!).
   - Preserves full `NOBLE_V3_SYSTEM_PROMPT` (`example_kernel` + `.wrapping_neg()`), full-power `DEV_GUARD_32`, `100%` exclusion of ALL `12` `v1` + `v2` + `v3` DEV/EVAL manifests (`base_seed = 2028041501`), and early fail-closed `_enforce_dev_budget_cap` guards.

## 2. Exact `v3`-Anchored Compute Budget (`32.4s`/micro-batch @ `grad_accum=1`, `391s` Trainer Load)

| Budget Bucket | Stage | Planned Work | Projected (`3` Clusters / `4` Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `40` Tier-1 tasks (`10`/family) × `<= 2` repair turns | `~560s` | — |
| **DEV** | `train-g1` | `3–4` clusters × `6` steps (`391s` load + `18–24 × 32.4s`) | `~974s / 1,169s` | — |
| **DEV** | `gate-g1` | `DEV_CLUSTER_GATE_G1` + `DEV_GUARD_32` + chat/ret parity | `~1,250s` | — |
| **DEV** | `search-stage-b` | `48` Tier-2 tasks (`24` `G1` + `24` `frozen_G0`) × `<= 2` repair turns | `~950s` | — |
| **DEV** | `train-stage-b` | `9–12` jobs × `5` steps (`391s` load + `45–60 × 32.4s`) | `~1,849s / 2,335s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~480s` | — |
| **DEV Total** | — | — | **`~6,063s / 6,744s`** | **`<= 7,200.0s`** |
| **VAL + Lockbox** | `eval-stage-b` + `blind-lockbox` | `EVAL_TIER2_24` (`336` `B=1` calls) + `5`-cohort blind lockbox (`400` hidden tests/arm) | **`~3,950s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), `0.0` existing-campaign `α` spent.
