# Preregistration: `Nemotron-RepoFix-RSI-v7` (Sprint 75 — Restoring Proven 4-Step `G1` Training)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 Adversarial Reviewer `56c665af-5870-4293-9269-aaf4cbc47c1d`: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent`, offline `--network none` `routed_skill_trainer.py`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v7.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ cdd5880` clean on `main`).

## 1. Exact Delta vs `v6` (Vault Note `126`)

- **Zero Python/Rust code changes.** Only restores `train-and-gate-g1 --max-steps 4` (up from `3` steps, which under-trained `G1` at `0.60–0.75` realized epochs across `v3`/`v5`/`v6`, whereas `>= 4` steps passed Stage A `2/2` in `v1` [`+18.75 pp, p=0.035`] and `v2` [`+25.00 pp, p=0.0107`]).
- Keeps `v6`'s verified Stage-A mining (`29/40` solved, `distinct = 0.9596`, `trunc = 0.0%`), `v6`'s unrouted `base_model` dedup (`0` unrouted flips), and `--g2-per-family 7` (`-586s` in `search_stage_b`).
- Fresh `--base-seed 2027122244` excluding `v1`–`v6` EVAL manifests.
- **Exact `v2`/`v6`-Measured Budget:** `601 (search_g1) + 1,168–1,415 (train_g1, 3–4 clusters × 4 steps) + 830 (gate_g1) + 1,366 (search_stage_b) + 2,250 (train_stage_b) + 477 (gate_stage_b)` = **`6,692–6,939s <= 7,200.0s`** (`+261–508s` margin); `VAL + 4-cohort blind environment-lab @ cdd5880 python-repo-t2 lockbox` = **`~5,720–6,584s <= 7,200.0s`** (`100%` bit-exact `B = 1`).
