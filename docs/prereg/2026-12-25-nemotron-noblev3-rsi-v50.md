# Preregistration: `Nemotron-NobleV3-RSI-v50` (Sprint 76 — Exact `v49`/`v47` Cross-Skill `G1 -> G2` Warm-Start + Back-to-Back `EVAL_TIER1_16` Roll)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115401`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v50.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `196` prior manifests (`v1..v49` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v49`:** Zero hyperparameter delta (fresh disjoint seed `2028115401` only). `v49` delivered `c1 0/6 -> 4/6 (+4W:0L)` and `DEV_GUARD_48 +4W:0L (p1 = 0.0625)` in `2,706.7s` DEV / `0.0s` VAL.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
