# Preregistration: `Nemotron-NobleV3-RSI-v55` (Sprint 77 — 5-Step Stage A `--kl-beta 0.10` + `v50` Cross-Skill Warm-Start Stage B)

- **Date (UTC):** 2026-12-25
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, fresh seed `2028115901`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v55.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `216` prior manifests (`v1..v54` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage`.
- **Single Principled Delta vs `v53`/`v54`:** Tighten Stage-A `--kl-beta 0.09 -> 0.10` (keeping `--max-steps 5 --lr 1.35e-4`) after both `v53` (`+9W:2L, p1 = 0.0327`) and `v54` (`+8W:3L, p1 = 0.1133`, 1 loss shy of `p1 <= 0.10`, `37/40` `search-g1`, `admitted = [0, 1, 2]`, `VAL = 0.0s`, `0` lockbox calls) delivered `+8..+9` guard wins, paired with `v50`'s `5/5` Berger IUT Stage-B winner (`--cross-skill-g1-warmstart`) on fresh seed `2028115901`.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml dangling noble-sqlite path deps fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
