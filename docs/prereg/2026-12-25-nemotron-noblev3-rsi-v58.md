# Preregistration: `Nemotron-NobleV3-RSI-v58` (Sprint 77 — Zero-Delta Roll of `v57` `8/8` Stage A + Anti-Overfit Stage B)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116201`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v58.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `228` prior manifests (`v1..v57` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v57`:** Zero hyperparameter delta (fresh disjoint seed `2028116201` only). `v57` extended the `repair-temp 1.05..1.08` Stage-A pass streak to **`8/8 (100%)`** with ZERO `DEV_GUARD_48` losses (`+4W:0L, p1 = 0.0625`), landed `g2_c2` right in the target generalization zone (`loss = 0.1508, frob = 0.8997, +2W:0L` on `cg2`), cut `search-stage-b` by `640s` (`1,453.8s`), and halted cleanly at `HOLD_STAY_DEV` (`VAL = 0.0s`, `0` lockbox calls).

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
