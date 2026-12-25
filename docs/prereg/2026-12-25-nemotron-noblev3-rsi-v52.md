# Preregistration: `Nemotron-NobleV3-RSI-v52` (Sprint 77 — Exact `v50` `5/5` Berger IUT Winner Roll to Fresh Disjoint Seed)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115601`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v52.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `204` prior manifests (`v1..v51` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v50`/`v51`:** Zero hyperparameter delta (fresh disjoint seed `2028115601` only). `v51` halted cleanly on DEV (`HOLD_STAY_DEV`, `DEV_GUARD_48 +3W:3L`, `DEV = 2,544.4s`, `VAL = 0.0s`, `0` lockbox calls spent, `eval_confirm_peeked = false`), preserving zero VAL exposure.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
