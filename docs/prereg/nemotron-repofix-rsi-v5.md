# Preregistration: `Nemotron-RepoFix-RSI-v5` (Sprint 75 — Anti-Copy-Anchoring Stage-A Fix)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent`, offline `--network none` `routed_skill_trainer.py`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v5.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ cdd5880` clean on `main`).

## 1. Exact Delta vs `v4` (`dc275744`)

- `v4` aborted cleanly at Node 1 (`search_g1`, `468.62s` DEV, `0.0s` VAL) with `VOID_HARNESS_DEFECT` (`distinct = 0.851351 < 0.90`, `trunc = 0.0%`, `think = 0`, `21/40` Turn-0 + `4` recovered) because running two consecutive overlaid repair turns on Tier-1 allowed verbatim copy-anchoring (`11/74` repeated outputs).
- **`v5` Fix (`tools/nemotron-rsi/sleep_scale_stage.py`):** In `run_inner_search_loop`, track verbatim copy-anchoring (`next_stuck = next_src.strip() == prev_code.strip()`) and switch to fresh un-anchored `prompt0` on `task.tier == 1 and turn % 2 == 0`, or whenever `stuck` is true, or on `turn == 3`. Combined with Stage-A `search-g1 --repair-temp 0.90` (matching `v1`'s `distinct = 0.907` / `13` recoveries), this eliminates Tier-1 copy-anchoring while keeping Tier-2's consecutive overlaid repair intact when Turn 1 edits code.
- Fresh `--base-seed 2027122066`, excluding `v1`–`v4` EVAL manifests; exact `v2`/`v3`-measured budgets (`DEV ~6,790s <= 7,200s`; `VAL + 4-cohort blind lockbox ~5,720–6,584s <= 7,200s`) and identical binding gates.
