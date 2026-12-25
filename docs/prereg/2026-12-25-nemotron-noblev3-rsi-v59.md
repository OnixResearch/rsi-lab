# Preregistration: `Nemotron-NobleV3-RSI-v59` (Sprint 77 — Independent Zero-Delta Replication of `v58` `WEIGHT_RSI_CONFIRMED`)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116301`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v59.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `232` prior manifests (`v1..v58` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v58`:** Zero hyperparameter delta (independent fresh disjoint seed `2028116301` only). Tests independent cross-seed replication of `v58`'s `10/10` zero-loss `WEIGHT_RSI_CONFIRMED` breakthrough and closes Audit Caveat 1 if cold-trained `frozen_G0` admits live adapters on `cg2`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
