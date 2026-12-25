# Preregistration: `Nemotron-NobleV3-RSI-v53` (Sprint 77 — Combining `v36..v42` 5-Step Stage A + `v50` `5/5` Berger IUT Stage B)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115701`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v53.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `208` prior manifests (`v1..v52` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Principled Delta vs `v50..v52`:** Restore `v36..v42`'s empirically proven 5-step Stage-A recipe (`--max-steps 5 --lr 1.35e-4 --kl-beta 0.09`, which achieved `6/8` zero-loss Stage-A passes `+4W:0L`..`+10W:0L` and consistent `EVAL_TIER1_16 >= +2..+5`, vs `2/6` passes under 4-step Stage A in `v46..v52` where `v50` swept `5/5` Berger IUT on `EVAL_TIER2_36` but missed `EVAL_TIER1_16 >= +2` by 1 item), combined with `v50`'s proven Stage-B winner (`--cross-skill-g1-warmstart` + back-to-back `EVAL_TIER1_16` + `search-g1 --repair-temp 1.16` + Noble `b982d2fb` Mantle CA Store).
- **Prior Wave (`v52`) Receipt:** `HOLD_STAY_DEV` (`DEV = 2,615.0s`, `VAL = 0.0s`, `0` lockbox calls, `eval_confirm_peeked = false`, `admitted = [2]`, `distinct = 0.9512`, `0.0%` trunc).

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
