# Preregistration: `Nemotron-NobleV3-RSI-v44` (Sprint 76 — Cross-Skill `G1 -> G2` Warm-Start + `search-g1 --repair-temp 1.12`)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028114801`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v44.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `172` prior manifests (`v1..v43` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v43`:** `v43` tripped fail-closed `VOID_HARNESS_DEFECT` at Node 1 `search-g1` (`distinct = 0.8966 < 0.90`, `78/87`, `0.0%` trunc, `0` think hits, `0.0s` VAL). `v44` bumps `search-g1 --repair-temp 1.08 -> 1.12` on fresh seed `2028114801` while keeping the exact `--cross-skill-g1-warmstart`, Noble `b982d2fb` Mantle CA Store, `EVAL_TIER2_36`, and `noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate` specification from `v43`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
