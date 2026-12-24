# Preregistration: `Nemotron-NobleV3-RSI-v49` (Sprint 76 — Cross-Skill `G1 -> G2` Warm-Start + Back-to-Back `EVAL_TIER1_16` + `search-g1 --repair-temp 1.16`)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115301`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v49.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `192` prior manifests (`v1..v48` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v48`:** `v48` tripped fail-closed `VOID_HARNESS_DEFECT` at Node 1 `search-g1` (`distinct = 0.8974 < 0.90`, `70/78`, `0.0%` trunc, `0` think hits, `0.0s` VAL). `v49` bumps `search-g1 --repair-temp 1.12 -> 1.16` on fresh seed `2028115301` keeping the exact `v48` recipe.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
