# Preregistration: `Nemotron-NobleV3-RSI-v45` (Sprint 76 — Cross-Skill `G1 -> G2` Warm-Start Roll on Fresh Seed `2028114901`)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028114901`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v45.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `176` prior manifests (`v1..v44` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v44`:** Zero hyperparameter change (fresh disjoint seed `2028114901` only). `v44` passed `search-g1` cleanly (`distinct = 0.9529 >= 0.90`, `0.0%` trunc, `0` think hits) and achieved our 7th straight zero-loss Stage A (`+3W:0L`, `admitted = [2, 3]`, `c3 +3W:0L`), halting early at `DEV_GUARD_48` (`p1 = 0.125`, `0.0s` VAL spent). `v45` runs the exact `--cross-skill-g1-warmstart`, Noble `b982d2fb` Mantle CA Store, `EVAL_TIER2_36`, and `noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate` specification.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
