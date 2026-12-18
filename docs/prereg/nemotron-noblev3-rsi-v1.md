# Preregistration: `Nemotron-NobleV3-RSI-v1` (Sprint 76 — Noble v3 Verified Systems Kernel RSI)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN`
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v1.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/noble-lang: missing structured eval-json CLI, early-return lowering, if-expressions, lexical shadowing, and Rust unary ! bitwise-NOT on integers -> aa3eb9c5, c0974be9, 0a4f5b67, 65aab001, 4a8db495 (26/26 unit tests pass); OnixResearch/environment-lab: missing blind noble-nssa-t2 lockbox + prompt contract footer sync -> ed919ef, 5165938 (47/47 unit tests pass)`.

## 1. Scientific Hypothesis & Evolving Artifact

We test causal multi-generation weight-level recursive self-improvement (`G0 → G1 → G2`) on **real Noble v3 verified systems kernels** (`Rust-subset -> .nssa` compiled, `@ct`-checked, `noble-ssa-ast`-parsed, and executed via `StoreWorldSsaProgram` in `< 5ms` by upstream `OnixResearch/noble-lang @ 4a8db495` `noble-rust-to-nssa eval-json`).

- **Evolving Artifact:** Zero-label unsupervised TF-IDF routed `K = 4` LoRA skill-adapter bank (`r = 16`, `72` MoE surgical linear tensors, `~6.8 MB`/adapter, hashed via SHA-256 and hot-reloaded in fresh inference context between `G0 → G1 → G2` with zero human intervention).
- **Four Compositional Noble v3 Systems Clusters (`K = 4`):**
  1. **`ct_crypto`:** `noble_t1_ct_fold` → `noble_t2_ct_tag_select` (mandatory `/// @ct public(...) secret(...)` side-channel check + **`max_nssa_branches = 0`** strictly branchless constant-time authentication).
  2. **`wire_parse`:** `noble_t1_tlv_frame` → `noble_t2_tlv_stream` (hostile-input canonical binary framing, strict ordered error codes, bounded loop parsing).
  3. **`tensor_quant`:** `noble_t1_q4_dot` → `noble_t2_q16_gemv_relu` (mirrors Noble `v3-tensor` `gemv_int8_q4_dot.nssa`: branchless `int8` × packed-`int4` unpacking + exact Q16.16 floor-arithmetic-right-shift under Noble's fail-closed `E_R2N_SIGNED_SHR_UNSUPPORTED` rule + clamp).
  4. **`state_ledger`:** `noble_t1_slab_op` → `noble_t2_slab_batch` (StoreWorld `&mut [u8]` 4-slot little-endian `u64` ledger with atomic rollback verified across BOTH return values and post-call buffer bytes).
- **Key Pipeline Fix from `RepoFix-v7` (Vault Note `127`):**
  - Tightened `cluster_gate_g2` admission in `routed_skill_v4_stage.py` (`upgraded = (net0 >= 0) and (net1 >= 0) and (net0 > 0 or net1 > 0)`) so zero-gain `0W:0L` tie adapters can no longer overwrite admitted `G1` adapters and cause continual Tier-1 regression.
  - Added anti-copy-anchoring + adaptive `+0.12` stuck-turn temperature bump in `sleep_scale_stage.py` (`--repair-temp 0.80` across 3 repair turns).

## 2. Pre-GPU Instrument, Lineage & Live `G0` Smoke Verification (`AGENTS.md §6.2–§6.3`)

- **Positive Control:** `100%` (`32/32` across all 8 Noble v3 families verified live via `~/.local/bin/noble-rust-to-nssa eval-json` in `< 0.1s`).
- **Rule-Kill / Stub Control:** `0%` (`0/32`; `<= 25%` gate satisfied).
- **Red-Team Error Codes Verified Live:** `E_R2N_CT_SECRET_BRANCH`, `E_R2N_SIGNED_SHR_UNSUPPORTED`, `E_EVAL_WRONG_BUFFER` (unit-tested in `tests/test_noble_v3_rsi.py`).
- **Zero-Overlap & Lineage Audit (`data-lab audit-multigen-lineage`):** `Verdict: PASS`, `0` held-out leaks, `0` cross-gen overlaps, `0` within-gen `alpha_ssa_sha256` duplicates (`2500/2500 bps` perfect 4-way balance).
- **Zero-Label Router Alignment:** `purity = 1.0`, `R1/R2 agreement = 1.0`, `align_cos = 0.8871 >= 0.85`, `OOD/chat false-route = 0.0%`, and `32/32 (100%)` 1-to-1 cluster alignment (`8` per cluster across `8` cohorts) on unseen blind `environment-lab @ 5165938` `noble-nssa-t2` lockbox tasks.
- **Live `G0` DEV Difficulty-Band Smoke (`spark-6d1b`, `OnixResearch/noble-lang @ 4a8db495`, 16 tasks = 2/family × 8 families):**
  - **Instrument Hygiene:** `trunc_rate = 0.0000` (`0/37` and `0/52` across smokes; `<= 5%`), `raw_think_hits = 0`, 3-turn `distinct_ratio = 0.9423 >= 0.90` (with adaptive `+0.12` stuck-turn bump at `--repair-temp 0.80`).
  - **Tier-1 DEV Difficulty Band (`15%–70%` target):** `G0_T0 = 3/8 (37.5%)` → `Any(<=2 repairs) = 5/8 (62.5%)` across `3` clusters (`noble_t1_ct_fold 0/2 -> 1/2`, `noble_t1_q4_dot 1/2 -> 2/2`, `noble_t1_tlv_frame 2/2 -> 2/2`), with real repair headroom on `noble_t1_slab_op`.
  - **Tier-2 DEV Difficulty Band:** `G0_T0 = 1/8 (12.5%)` → `Any(<=2 repairs) = 3/8 (37.5%)` (`noble_t2_tlv_stream 0/2 -> 2/2` on Turn 1, `noble_t2_slab_batch 1/2`, `noble_t2_ct_tag_select` `10/20` vectors on Turn 0, `noble_t2_q16_gemv_relu` `6/22–11/22` vectors on Turn 0) — strong multi-generation transfer headroom!

## 3. Controls, Promotion Gates, Blind External Lockbox & Compute Caps

- **Causal Controls (All Matched Compute & Evaluated at Bit-Exact `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0` (Stage-B trained directly from `G0_raw` on matched budget), `placebo_wrong_route` (cyclic cluster misrouting), `placebo_shuffled` (cross-cluster deranged Tier-2 completions, verified `<= 5%` execution pass rate).
- **Stage-A DEV Gate:** `>= 2` admitted clusters, `G1` strictly lifts `DEV_GUARD_32` (`p1 < 0.05` exact one-sided McNemar), `0` chat/coding retention losses, `trunc <= 5%`, `raw_think_hits == 0`, `distinct >= 0.90`.
- **Stage-B Held-Out Confirmation (`EVAL_TIER2_24`, `B = 1`):** All `5/5` Berger IUT exact one-sided McNemar contrasts (`p1 < 0.05` vs `G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`), continual `EVAL_TIER1_16` retention, `EVAL_OOD_16` non-regression, `0` chat/coding gross losses.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 5165938` `noble-nssa-t2`):** Invoked ONLY if Stage-B returns `PROMOTE`. `5` cohorts × `4` families = **`20` blind Tier-2 Noble v3 kernels × `20` hidden formal+execution vectors = `400` hidden tests/arm** (`expected == {}`, `hidden_tests == []`, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).
- **Hard Compute Caps (`<= 7,200.0s` DEV, `<= 7,200.0s` VAL + Blind Lockbox, `VOID_BUDGET_EXCEEDED` fail-closed):**

| Budget Bucket | Stage | Planned Work (`spark-6d1b` warm + `spark-a0a0` trainer) | Projected Worker-Secs | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `56` Tier-1 tasks (`14`/family) × `<= 3` repair turns (`workers=12`) | `~1,000s` | — |
| **DEV** | `train-and-gate-g1` | `K=4` LoRA trainings (`4` steps, `spark-a0a0`) + `DEV_GUARD_32` (`5` arms) | `~1,200s` | — |
| **DEV** | `search-stage-b` | `96` Tier-2 tasks (`48` `G1` + `48` `frozen_G0`) × `<= 3` repair turns | `~2,800s` | — |
| **DEV** | `train-stage-b` | `G2`, `frozen_G0`, `placebo_shuffled` LoRA trainings + `cluster_gate_g2` | `~1,100s` | — |
| **DEV Total** | — | — | **`~6,100s`** | **`<= 7,200.0s`** |
| **VAL** | `eval-stage-b` | `EVAL_TIER2_24` (`6` arms × `24` = `144`), `EVAL_TIER1_16` (`48`), `EVAL_OOD_16` (`32`), `CHAT_24` (`48`), `RET_32` (`64`) = `336` `B=1` calls | `~4,400s` (`<= 5,637.5s` pre-seal) | — |
| **Lockbox** | `blind-lockbox` | `5` cohorts (`20` blind Tier-2 kernels × `6` arms = `120` `B=1` calls) + `environment-lab` live grade | `~1,560s` (`1,562.5s` reserve) | — |
| **VAL + Lockbox Total** | — | — | **`~5,960s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A or Stage B saturation, `HOLD` at `eval-stage-b` (0 lockbox calls spent), `0.0` existing-campaign `α` spent.
