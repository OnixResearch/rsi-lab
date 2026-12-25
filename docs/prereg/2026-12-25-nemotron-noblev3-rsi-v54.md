# Preregistration: `Nemotron-NobleV3-RSI-v54` (Sprint 77 — Zero-Delta Roll of `v53` Combined 5-Step Stage A + Cross-Skill Warm-Start Stage B)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115801`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v54.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `212` prior manifests (`v1..v53` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v53`:** Zero hyperparameter delta (fresh disjoint seed `2028115801` only). `v53` validated the combined 5-step Stage A + cross-skill warm-start Stage B recipe (`DEV_GUARD_48 +9W:2L, p1 = 0.0327`, `admitted = [1, 2, 3]`, `distinct = 0.9737`, `0.0%` trunc, `g2_c2 +3W:0L`, `g2_c0 3/4 vs G0 3/4` ceiling draw on 4-task `cg2`, `DEV = 5,442.5s`, `VAL = 0.0s`, `0` lockbox calls).

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
