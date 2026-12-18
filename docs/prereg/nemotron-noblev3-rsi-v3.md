# Preregistration: `Nemotron-NobleV3-RSI-v3` (Sprint 76 v3 — Full-Power `DEV_GUARD_32` + Concise Chat-Template-Aligned Noble v3 RSI)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN`
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v3.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/noble-lang: added eval-json CLI, structured early return, if-expressions, lexical shadowing, fixed Rust unary ! bitwise-NOT miscompilation on integers, and added .wrapping_neg() for idiomatic @ct masking -> aa3eb9c5, c0974be9, 0a4f5b67, 65aab001, 4a8db495, f142986d, 90d6e948 (27/27 tests pass); OnixResearch/environment-lab: added native blind single-use noble-nssa-t2 lockbox, prompt footer sync, and synced 2-vault atomic StoreWorld noble_slab_batch -> ed919ef, 5165938, 435938f (47/47 unit + all integration tests pass)`.

## 1. Scientific Hypothesis & Surgical Deltas Over `v2` (Vault Note `129`)

`Nemotron-NobleV3-RSI-v2` (Vault Note `129`, Mneme seq `353`) validated exact Nemotron train/serve chat-template alignment (`chat_template_applied = true`): `final_loss` dropped `15×` (`0.088 → 0.0057`), all `3/3` trained clusters (`[0, 2, 3]`) were admitted with `+4W:0L` (`0` losses, `4/4` chat, `48/48` retention), and `g1_c3` transferred zero-shot to Tier-2 (`20/20` on `noble_t2_ct_tag_select`). `v2` stopped at Stage A (`HOLD_STAY_DEV`, `0` VAL/lockbox calls) for exactly two mechanical reasons fixed prospectively in `v3`:

1. **Restored Full-Power `DEV_GUARD_32` (`--guard-per-family 8`) + `min_t2_diff = 0.0` for `noble_t1_to_t2`:**
   - `v2`'s `DEV_GUARD_24` (`6`/family) achieved `3W:0L (p1 = 0.125 > 0.10)`, whereas `DEV_GUARD_32` (`8`/family) achieved `5W:0L (p1 = 0.03125 < 0.05)` in `v1`.
   - `routed_skill_v4_stage.py:1302` sets `min_t2_diff = 0.0` for `noble_t1_to_t2` (Tier-1 `G0` stays strictly gated inside `[0.15, 0.70]`; Tier-2 stays capped at `<= 0.70` and gated by Stage-B `g2_saturation_ok` requiring `>= 2` clusters with `>= 3` verified Tier-2 solves).
2. **Preserved Full `v2` `NOBLE_V3_SYSTEM_PROMPT` (with 1-shot `example_kernel` anchor) + Upstream `.wrapping_neg()` (`OnixResearch/noble-lang @ 90d6e948`):**
   - Initial `v3` attempt without `example_kernel` failed `search-g1` hygiene (`VOID_HARNESS_DEFECT: distinct=0.8889 < 0.90, trunc=0.0417, 14/32`), proving `example_kernel` is essential (`0.975–0.987` distinct, `0.0` trunc, `60–70%` solves in `v2`). Restored full `v2` prompt + `.wrapping_neg()` (`OnixResearch/noble-lang @ 90d6e948`, `27/27` tests).
   - At `v2`'s measured `63s/step`, `3`-cluster DEV (`search_g1 ~500s + train_g1 ~1,145s + gate_g1 ~1,280s + search_stage_b ~1,100s + train_stage_b ~2,090s + gate_stage_b ~450s`) projects `~6,565s <= 7,200.0s`, guarded fail-closed by `_enforce_dev_budget_cap`.
3. **100% Exclusion of Both `v1` and `v2` Exposed Pools & Exact `v2`-Anchored DEV Budget (`<= 7,200.0s`):**
   - Excludes all `8` `v1` + `v2` DEV/EVAL manifests on fresh `--base-seed 2028031501`.
   - `--g1-per-family 8 --g2-per-family 6 --max-steps 4 --lr 2.6e-4 --g2-steps 3 --g2-lr 2.8e-4 --frozen-steps 3 --frozen-lr 2.8e-4 --replay-t1-ratio 1` (`1.0` full epoch per adapter, keeping worst-case `4/4`-cluster DEV comfortably inside `7,200.0s` with early fail-closed `_enforce_dev_budget_cap` guards).

## 2. Pre-GPU Verification (`AGENTS.md §6.2–§6.3`)

- **Unit & Red-Team Suite (`tests/test_noble_v3_rsi.py` + `tests/test_agents_md_size_cap.py`):** `7/7 PASS`.
- **Zero-Overlap & Lineage Audit (`data-lab audit-multigen-lineage`):** `Verdict: PASS`, `0` held-out leaks, `0` cross-gen overlaps, `0` within-gen `alpha_ssa_sha256` duplicates, `0` teacher contamination, `0` imbalance flags; `positive_control = 1.0`, `rule_kill = 0.0`, `purity = 1.0`, `align_cos >= 0.85`, `OOD/chat false-route = 0.0%`.

## 3. Controls, Promotion Gates, Blind External Lockbox & `v2`-Anchored Compute Caps

- **Causal Controls (Matched Compute, Bit-Exact `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`<= 5%` exec pass).
- **Stage-A DEV Gate:** `>= 2` admitted clusters, `G1` lifts `DEV_GUARD_32` (`p1 <= 0.10`, gain `>= 6 pp`), `0` chat losses, `<= 1` coding retention loss, `trunc <= 5%`, `raw_think_hits == 0`, `distinct >= 0.90`.
- **Stage-B Held-Out Confirmation (`EVAL_TIER2_24`, `B = 1`):** All `5/5` Berger IUT exact one-sided McNemar contrasts (`p1 < 0.05` vs `G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`), continual `EVAL_TIER1_16` retention, `EVAL_OOD_16` non-regression, `0` chat/coding gross losses.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 435938f` `noble-nssa-t2`):** Invoked ONLY if Stage-B returns `PROMOTE`. `5` cohorts × `4` families = **`20` blind Tier-2 Noble v3 kernels × `20` hidden formal+execution vectors = `400` hidden tests/arm** (`expected == {}`, `hidden_tests == []`, 2nd replay refused `E_LOCKBOX_REPLAY_REFUSED`).
- **Hard Compute Caps (`<= 7,200.0s` DEV, `<= 7,200.0s` VAL + Blind Lockbox; `v2`-anchored at `390s` trainer load + `~45s/step`, worst-case sensitivity checked at `55s/step`, fail-closed `_enforce_dev_budget_cap`):**

| Budget Bucket | Stage | Planned Work (`spark-6d1b` warm + `spark-a0a0` trainer) | Projected (`3–4` Clusters @ `45s/step`) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `32` Tier-1 tasks (`8`/family) × `<= 2` repair turns (`workers=12`) | `~490s` | — |
| **DEV** | `train-g1` | `3–4` clusters × `4` steps (`390s` load + `12–16 × 45s`) | `~930–1,110s` | — |
| **DEV** | `gate-g1` | `DEV_CLUSTER_GATE_G1` + `DEV_GUARD_32` + chat/ret parity | `~1,250s` | — |
| **DEV** | `search-stage-b` | `48` Tier-2 tasks (`24` `G1` + `24` `frozen_G0`) × `<= 2` repair turns | `~1,050s` | — |
| **DEV** | `train-stage-b` | `3–4` clusters (`9–12` jobs × `3` steps = `27–36` steps: `390s` load + `27–36 × 45s`) | `~1,605–2,010s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~480s` | — |
| **DEV Total** | — | — | **`~5,805–6,390s`** | **`<= 7,200.0s`** |
| **VAL** | `eval-stage-b` | `EVAL_TIER2_24` (`144`) + `EVAL_TIER1_16` (`48`) + `EVAL_OOD_16` (`32`) + `CHAT_24` (`48`) + `RET_32` (`64`) = `336` `B=1` calls | `~2,900s` (`<= 5,637.5s` pre-seal) | — |
| **Lockbox** | `blind-lockbox` | `5` cohorts (`20` blind Tier-2 kernels × `6` arms = `120` `B=1` calls) + `environment-lab` live grade | `~1,050s` (`1,562.5s` reserve) | — |
| **VAL + Lockbox Total** | — | — | **`~3,950s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), `0.0` existing-campaign `α` spent.
