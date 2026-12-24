# Preregistration: `Nemotron-NobleV3-RSI-v46` (Sprint 76 — Exact `v32` Stage-A 4-Step + Cross-Skill `G1 -> G2` Warm-Start)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115001`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v46.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `180` prior manifests (`v1..v45` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v45`:** Restores `v32`'s exact Stage-A 4-step recipe (`--max-steps 4 --lr 1.4e-4 --kl-beta 0.08`, which delivered `+14W:0L` and our `5/5` Berger IUT blowout `16/44 vs 4/44`) to cure `v45`'s 5-step `c0` overfitting (`final_loss = 0.0232`, `DEV_GUARD_48 +8W:3L, p1 = 0.113`, `0.0s` VAL spent), while keeping `--repair-temp 1.12` (`0.95–0.97` distinct), `--cross-skill-g1-warmstart`, Noble `b982d2fb` Mantle CA Store, `EVAL_TIER2_36`, and `noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
