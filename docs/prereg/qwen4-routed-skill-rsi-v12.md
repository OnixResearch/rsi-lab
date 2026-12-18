# Preregistration — `Qwen4-RoutedSkill-RSI-v12` (Sprint 72: `v11` + `pos_all_solved` Cluster-1 Qualification Parity + Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v12`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v12.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Fleet:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules) across the 3-Spark DGX GB10 parallel fleet (`gb10-node-1` + `gb10-node-3` serving, `gb10-node-2` offline trainer; incumbent `vllm_dsv41` paused with explicit user authorization and to be restored on completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`, standard unified decode `rep_pen = 1.0`), `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a` [`python-algo-t4`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation & Exact Delta from `v11` (`cf69e8c7`)

In Sprint 71 (`Qwen4-RoutedSkill-RSI-v11`, Vault Note `117`), `G2` reached an all-time Qwen4 record **`18/24 (75.0%)`** on fresh `B = 1` `EVAL_TIER4_24`, passing **`4/5` Berger IUT contrasts at `p <= 0.0017`** (`G0 +12W:1L`, `G1 +11W:0L`, `placebo_shuffled +10W:0L`, `wrong_route +12W:0L`), **`instrument_ok = true`**, **`EVAL_TIER3_16 = 14/16 (87.5%, +4W:0L vs G1)`**, **`OOF_CHAT_64 = 64/64 (100%)`**, `0` OOD/coding losses, and **`VAL = 4,357.12s <= 4,700.0s`**, while beating `frozen_G0` (`13/24 [54.2%]`) by **`+20.8 pp` (`+7W:2L, p = 0.0898`)** — literally **1 task shy of `5/5` `PROMOTE`**.

**Exact DEV-diagnosed asymmetry fixed in `v12`:**
- In BOTH `v9` and `v11`, `G1` solved **`1` Turn-0 + `2` recovered = `3` verified Tier-4 DP tasks** on Cluster 1 (`rs69_t4_dp_mod_skip_quad`), while `frozen_G0` got `0` Turn-0 + `3` recovered = `3`.
- Because `frozen_G0` qualifies whenever `len(fr_sft_eff) >= 3` (`fixes + Turn-0`), `frozen_c1` trained on its `3` Tier-4 DP solves — whereas `stage_b_cluster_has_sufficient_fixes` only counted `n_fixes` (`2 < 3`), locking `g2_c1` out of training even when `--stage-b-pos-all-solved` trains on `n_fixes + n_turn0 = 3`!
- **`v12` fix (`tools/nemotron-rsi/routed_skill_v4_stage.py`, unit-tested in `tests/test_qwen4_routed_skill.py`):** Under `--stage-b-pos-all-solved`, an admitted `G1` cluster with `n_fixes >= 2` AND `n_fixes + n_turn0 >= 3` qualifies for Stage-B training (`g2_c{cid}` AND matched `placebo_c{cid}`), restoring exact `>= 3` total-solve parity with `frozen_G0`!
- **Matched step trim (`16 → 15` steps for both `G2` and `frozen_G0`):** Reclaims `~130s` DEV across 8–10 jobs so projected `DEV` stays **`~6,650–6,780s <= 7,200s`** even with `g2_c1 + placebo_c1` trained (`+2` jobs, `~6` steps each = `+190s`).
- **Fresh `base_seed = 2027031200`**, excluding all **`46`** prior EVAL manifests (including `v11`, `3,352` excluded prior fingerprints).

## 2. Empirical `v11`-Anchored Budget Table & Stop Rules

| Pool / Stage | `v11` Actual | `v12` Sizing | Projected `v12` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `802.3s` (`48` T3) | `48` T3 (`12/fam`) | `~800s` | — |
| `DEV: train_g1` | `695.9s` (`3` × 8) | `3` × 8 steps | `~700s` | — |
| `DEV: gate_g1` | `1,299.1s` (`32` gd + `20` CG1) | `32` gd + `20` CG1 | `~1,300s` | — |
| `DEV: search_stage_b` | `1,399.8s` (`40` T4, 4 turns) | `40` T4, 4 turns | `~1,400s` | — |
| `DEV: train_stage_b` | `2,084.6s` (`8` jobs × `<=16`, `95` st) | `8–10` jobs × `<=15` (`~98–105` st) | `~2,120–2,240s` | — |
| `DEV: gate_stage_b` | `317.7s` (`16` CG2) | `16` CG2 | `~320s` | — |
| **Total `DEV`** | **`6,599.4s`** | — | **`~6,640–6,760s` (`~440–560s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `4,357.1s` (`EVAL_TIER4_24`) | `EVAL_TIER4_24 + T3_16 + OOD_16` | `~4,100–4,450s` | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T4 tasks) | `~2,150–2,400s` | — |
| **Total `VAL + Lockbox`** | **`4,357.1s`** | — | **`~6,250–6,850s` (`~350–950s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v11` (`HOLD_STAY_DEV` on Stage-A/B saturation fail; `HOLD` with `0` lockbox spend if any of the 5 Berger IUT contrasts `p > 0.05`, Tier-3/OOD/chat/coding regresses, or instrument gates fail; `WEIGHT_RSI_CONFIRMED` requires `PROMOTE` on `EVAL_CONFIRM_56` AND blind single-use `environment-lab python-algo-t4` [`6`-cohort / `24`-task / `384`-hidden-test] lockbox passing all 5 Berger IUT contrasts at `p <= 0.05`).
