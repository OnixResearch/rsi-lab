# Preregistration: `Nemotron-NobleV3-RSI-v43` (Sprint 76 — Cross-Skill `G1 -> G2` Warm-Start + Noble `b982d2fb` Mantle CA Store)

- **Date (UTC):** 2026-12-24
- **Status:** `STAGE0_APPROVE` (Pre-VAL Frozen on `origin/main` before GPU execution)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `optimizer_updates > 0` logged explicitly, `0.0` existing-campaign `α` spent, disjoint Noble v3 Tier-1 -> Tier-2 corpus on fresh seed `2028114701`)
- **Workflow DAG:** `workflows/nemotron-noblev3-rsi-v43.ncl` (`21`-node typed Lattice Nickel DAG)
- **Prior Exclusions:** `168` prior manifests (`v1..v42` × 4 splits) enforced fail-closed by `data-lab audit-multigen-lineage --require-teacher-calls --strict-within-gen-dups`.

## 1. Hypothesis & Mechanism Change (Single Isolated Delta vs `v42`)
- **Diagnosed Defect in `v38..v42` (Vault 175):** Across 6 consecutive zero-loss Stage-A passes, `c0` (`q4_dot`) was rejected in Stage A so `g2_c0` received `init_adapter_dir = None` — discarding all Stage-A Noble v3 learning and literally cloning cold `frozen_c0` (`v42` `g2_c0` loss `1.3348` vs `frozen_c0` `0.6393`, tying `11/36 vs 11/36`).
- **Single Isolated Change (`--cross-skill-g1-warmstart`):** In `train-stage-b`, `select_stage_b_g1_init` warm-starts same-cluster admitted adapters (`g1_c{cid}`) as before, and for any Stage-B cluster not admitted in Stage A, warm-starts from the **highest-DEV-gain admitted `G1` adapter** (strictly from Stage-A DEV `gen1_dev_gate.json`, e.g. `g1_c3` at `+3W:0L -> 100%`).
- **Strict Causal Controls Preserved:**
  - `frozen_G0` (`frozen_c*`) stays strictly cold (`init_adapter_dir = None`) under matched total budget.
  - `placebo_shuffled` (`placebo_c*`) receives the **exact same `g1_init`** with deranged/shuffled targets.
  - `placebo_wrong_route` routes `G2` to wrong slots.
  - `G1` and `G0_raw` are evaluated bit-exact (`B=1`, `temp=0.0`) on the exact same `EVAL_TIER2_36`, `EVAL_TIER1_16`, `EVAL_OOD_16`, `RET_CODING_48`, and `OOF_CHAT_64`.

## 2. Promotion Gate, Compute Caps & Noble CA Store Integration
- **Primary Gate (`EVAL_TIER2_36`):** Simultaneous `5/5` Berger IUT one-sided exact paired sign test `p < 0.05` against `G0_raw`, `G1`, `frozen_G0`, `placebo_shuffled`, and `placebo_wrong_route`, plus zero forgetting on `EVAL_TIER1_16` (`0L vs G1`), `RET_CODING_48` (`0L`), `OOF_CHAT_64` (`<= 1L`), `EVAL_OOD_16` (`net >= 0`), `trunc <= 5%`, `think_hits = 0`.
- **Blind Single-Use External Lockbox (`Node 15`, triggered ONLY on `PROMOTE`):** `environment-lab` `noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate` (`24` in-family + `6` unseen OOD tasks, `expected == {}`, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).
- **Compute Caps:** `DEV <= 7,200s` (~`6,400s` expected), `VAL + lockbox <= 7,200s` (~`4,000s + 1,780s = 5,780s` expected).
- **Noble `b982d2fb` Mantle CA Store:** Stage-A cluster gating runs triple-kernel certified `rsi_paired_gate` native ELF64 `.so` loaded from Mantle CA Store (`rsi-noble-ca paired-gate`); `skillbank_g1/router.json`, `skillbank_g2/router.json`, `stage_b_eval_confirm.json`, and a verified Mantle bridge snapshot (`mantle_bridge_manifest.json`) are persisted content-addressed in Noble Mantle CA Store.

---
`Upstream Friction: noble-lang: tools/noble-ca-fabric/Cargo.toml retained deleted noble-sqlite path deps -> fixed locally at 627fc295 (unpushed pending explicit user authorization); kiln: local daemon unreachable (127.0.0.1:8095 connection refused); data-lab@cfdc9b1, environment-lab@2789c23, lattice clean`
