# Preregistration: `Nemotron-NobleV3-RSI-v56` (Sprint 77 — Restoring `v36..v42` `6/6` Zero-Loss `repair-temp 1.08` + 5-Step Stage A + `v50` Cross-Skill Warm-Start Stage B)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116001`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v56.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `220` prior manifests (`v1..v55` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Empirical Finding (`v36..v55` Cross-Wave Audit):**
  - `v36..v42` (`search-g1 --repair-temp 1.05..1.08`, `--max-steps 5 --lr 1.35e-4 --kl-beta 0.09`): **`6/6` (`100%`) `CONTINUE` with ZERO `DEV_GUARD_48` losses** (`+4W:0L`, `+7W:0L`, `+10W:0L`, `+5W:0L`, `+5W:0L`, `+7W:0L`; `distinct = 0.940..0.986`; `EVAL_TIER1_16 +2..+5`).
  - `v50/v53/v54/v55` (`search-g1 --repair-temp 1.16`): `0/4` zero-loss runs (`1L, 2L, 3L, 4L` on `DEV_GUARD_48`), because `temp = 1.16` injects noisier verified SFT completions into Stage-A consolidation.
- **Single Principled Delta vs `v53..v55`:** Restore `v42`'s exact `search-g1 --repair-temp 1.08` and `--kl-beta 0.09` (reclaiming the `6/6` zero-loss Stage-A band) while keeping `v50`'s `5/5` Berger IUT Stage-B winner (`--cross-skill-g1-warmstart` + back-to-back `EVAL_TIER1_16`) on fresh seed `2028116001`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
