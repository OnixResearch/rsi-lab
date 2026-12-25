# Preregistration: `Nemotron-NobleV3-RSI-v57` (Sprint 77 — `v56` Record Stage A + Symmetric Anti-Overfit Stage-B `lr = 1.8e-4, kl-beta = 0.03`)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028116101`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v57.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `224` prior manifests (`v1..v56` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Principled Symmetric Delta vs `v56`:**
  - `v56` proved `repair-temp 1.08` + 5-step Stage A (`7/7 = 100%` Stage-A pass rate, all-time record `DEV_GUARD_48 +15W:3L, +25.0 pp, p = 0.0038`), `2.3x` Stage-B self-discovery (`G1 14/24` across 3 clusters vs `frozen_G0 6/24` in 1 cluster), `EVAL_TIER1_16 +3W:0L PASS`, `0L` on OOD/coding/chat, and `4/5` Berger IUT contrasts on `EVAL_TIER2_36` (`+8W:1L` vs `G0`, `+8W:0L` vs `G1`, `+10W:0L` vs `placebo_wrong_route`, `+10W:0L` vs `placebo_shuffled`, `+7W:4L` vs `frozen_G0`, `DEV = 7,074.0s`, `VAL = 4,645.1s`, `0` lockbox calls).
  - DEV receipt audit showed warm-started `g2_c2` (from 5-step `g1_c2`) over-crushed at `lr = 2.2e-4` to `loss = 0.0630, frob = 1.0068` (vs `v50`'s winning `loss = 0.2255, frob = 0.9704`).
  - `v57` symmetrically sets Stage-B `--g2-lr 1.8e-4 --frozen-lr 1.8e-4 --kl-beta 0.03` (matched across `G2` and `frozen_G0`) and `search-stage-b --repair-turns 3 --g1-fallback-base-after-turn 2` (`~450s` extra DEV headroom) on fresh disjoint seed `2028116101`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
