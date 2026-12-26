# Preregistration: `Nemotron-NobleV3-RSI-v60` (Sprint 77 — Back-to-Back `v58`/`v59` Replication + Safe LoRA Parity-Cache Invalidation)

- **Date (UTC):** 2026-12-26
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116401`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v60.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `236` prior manifests (`v1..v59` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v58`/`v59`:** Zero hyperparameter delta (fresh seed `2028116401`). Adds safe LoRA-only cache invalidation + fresh recomputation in `cmd_blind_lockbox` when a vLLM punica LoRA-slot tie-break flips a cached LoRA probe (keeping `base_model` parity strictly fail-closed `E_SAME_SERVER_PARITY_DRIFT`). `v59` achieved back-to-back `PROMOTE` (`DEV_GUARD_48 +15W:0L, p = 0.000031`; `EVAL_TIER2_36` `5/5` zero-loss sweep including **`G2 9/36` vs admitted `frozen_G0 4/36` `+5W:0L, p = 0.03125`** closing Audit Caveat 1) before halting prior to lockbox submission on a single `g1_c1` LoRA probe.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
