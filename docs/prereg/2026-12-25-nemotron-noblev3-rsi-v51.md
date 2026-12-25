# Preregistration: `Nemotron-NobleV3-RSI-v51` (Sprint 77 — Exact `v50` `5/5` Berger IUT Winner Roll to Fresh Disjoint Seed)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115501`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v51.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `200` prior manifests (`v1..v50` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v50`:** Zero hyperparameter delta (fresh disjoint seed `2028115501` only). `v50` passed ALL `5/5` Berger IUT contrasts on `EVAL_TIER2_36` (`G2 = 12/36` vs `G0_raw 0/36`, `G1 0/36`, `frozen_G0 6/36 (+7W:1L, p = 0.0352)`, `placebo_shuffled 1/36`, `placebo_wrong_route 1/36`), with zero forgetting (`EVAL_TIER1_16 8/16 -> 9/16 -> 9/16`, `EVAL_OOD_16 6/16 -> 6/16`, `RET_CODING_48 48/48`, `OOF_CHAT_64 41/64`) in `DEV = 6,584.8s <= 7,200s` and `VAL = 4,843.5s <= 7,200s`, missing `PROMOTE` + Node 15 blind external lockbox by a single Tier-1 item (`+1W:0L` vs required `>= 2`).

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
