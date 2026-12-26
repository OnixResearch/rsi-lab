# Preregistration: `Nemotron-NobleV3-RSI-v61` (Sprint 77 — Independent Zero-Delta Replication of `v58`/`v59` on Fresh Seed `2028116501`)

- **Date (UTC):** 2026-12-26
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116501`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v61.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `240` prior manifests (`v1..v60` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v58`/`v59`/`v60`:** Zero hyperparameter delta (fresh seed `2028116501`). Preserves our `11/11 (100%)` Stage-A pass recipe (`repair-temp 1.08`, 5-step Stage A, 3-turn Stage-B search, symmetric 4-step `lr = 1.8e-4, kl = 0.03` Stage B with `--cross-skill-g1-warmstart`, and safe LoRA-only parity-cache invalidation in `EVAL` and blind lockbox) targeting our 2nd independent blind external lockbox `WEIGHT_RSI_CONFIRMED` with admitted `frozen_G0`.

---
`Upstream Friction: kiln: local daemon 127.0.0.1:8095 connection refused & swarm-news iroh connect timeout; OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
