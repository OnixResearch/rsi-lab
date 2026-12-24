# Preregistration: `Nemotron-NobleV3-RSI-v48` (Sprint 76 — Cross-Skill `G1 -> G2` Warm-Start + Back-to-Back `EVAL_TIER1_16` Parity Hygiene)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115201`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v48.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `188` prior manifests (`v1..v47` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Delta vs `v47`:** `v47` validated cross-skill `G1 -> G2` warm-start on DEV (`Stage-A +7W:1L, p1=0.0352`, `g2_c0` warm-started from `g1_c3` cutting loss `1.3348 -> 0.3515` and clearing preflight `+2W:1L`, `g2_c2` loss `0.1553 vs frozen 0.4041` clearing preflight `+3W:0L`, `DEV = 6,480.1s <= 7,200s`), then tripped fail-closed `VOID_HARNESS_DEFECT` (`E_SAME_SERVER_PARITY_DRIFT`) at Node 13 `eval_t1:G2 mid=g1_c3 idx=0` due to intervening Stage-B LoRA slot switches between `G1` and `G2` `eval_t1` passes. `v48` evaluates `EVAL_TIER1_16` (`G0_raw`, `G1`, `G2`) back-to-back before `EVAL_TIER2_36` (keeping the strict fail-closed `E_SAME_SERVER_PARITY_DRIFT` probe intact) on fresh seed `2028115201`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
