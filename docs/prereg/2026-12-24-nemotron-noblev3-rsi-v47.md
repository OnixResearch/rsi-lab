# Preregistration: `Nemotron-NobleV3-RSI-v47` (Sprint 76 — Exact `v46`/`v32` 4-Step Stage-A + Cross-Skill `G1 -> G2` Warm-Start Roll)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115101`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v47.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `184` prior manifests (`v1..v46` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v46`:** Zero hyperparameter delta (fresh disjoint seed `2028115101` only). `v46` validated the restored 4-step Stage-A recipe (`distinct = 0.9863`, `admitted = [1, 2, 3]` with `0` `cg1` losses across all 4 clusters, `DEV_GUARD_48 +5W:1L, p1 = 0.109`, `DEV = 2,666.9s`, `VAL = 0.0s`).

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
