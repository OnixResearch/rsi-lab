# Preregistration: `Nemotron-RepoFix-RSI-v6` (Sprint 75 — Mixed-Batch Guard Fix + `v2` Winning LR & Stage-A Mining)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent`, offline `--network none` `routed_skill_trainer.py`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v6.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ cdd5880` clean on `main`).

## 1. Exact Delta vs `v5` (Vault Note `125`)

1. **Mixed LoRA+`base_model` Guard Dedup (`tools/nemotron-rsi/routed_skill_v4_stage.py:1125`):** Always reuse `base["dev_guard_32"]["ok"]` for unrouted tasks under `same_srv` (running ONLY routed tasks at `guard_w`, with `probe_unrouted` active at `B = 1`), eliminating the spurious `6/8 -> 3/8` `base_model` batch-invariance flips observed on unrouted Block 3 in `v5`.
2. **Stage-A Mining & Winning `v2` LR:** Use `--repair-turns 3 --repair-temp 0.65` in `search_g1` (`10`/fam, ensuring `>= 4` solves in all `4/4` clusters alongside `v5`'s anti-copy-anchoring `distinct >= 0.92`), restore `v2`'s winning `--lr 2.6e-4` (`--max-steps 3`), and restore `v2`'s `--guard-max-workers 6` (which yielded `+25.00 pp`, `p = 0.0107`).
3. **Budget Trim (`~6,716s <= 7,200s` DEV):** `--g2-per-family 7` (`28` T2 tasks, `-586s` in `search_stage_b`) + `train_g1 --max-steps 3` (`-258s`) -> `540 + 1,175 + 908 + 1,366 + 2,250 + 477 = ~6,716s <= 7,200.0s` (`+484s` measured margin). `VAL + 4-cohort blind environment-lab @ cdd5880 python-repo-t2 lockbox` stays `~5,720–6,584s <= 7,200.0s` (`100%` bit-exact `B = 1`).
4. **Zero Overlap:** Fresh `--base-seed 2027122155` explicitly excluding `v1`–`v5` EVAL manifests.
