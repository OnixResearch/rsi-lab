# Preregistration — `Qwen4-RoutedSkill-RSI-v11` (Sprint 71: Frontier Tier-3 → Tier-4 + 4-Turn Stage-B Search + Stabilized Arm-C + `EVAL_TIER4_24` + Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v11`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v11.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Fleet:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules) across the 3-Spark DGX GB10 parallel fleet (`gb10-node-1` + `gb10-node-3` serving, `gb10-node-2` offline trainer; incumbent `vllm_dsv41` paused with explicit user authorization and to be restored on completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`, standard unified decode `rep_pen = 1.0`), `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a` [`python-algo-t4`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation & Exact Delta from `v10c` (`9789cfbe`)

In Sprint 70c (`Qwen4-RoutedSkill-RSI-v10c`, Vault Note `116`), `G2` (`18/32 [56.3%]`) ranked **`#1` overall ahead of ALL 5 baselines & controls** on fresh `B = 1` `EVAL_TIER4_32`, clearing `4/5` Berger IUT contrasts (`G0 p=0.0059`, `G1 p=0.0327`, `placebo_shuffled p=0.0195`, `wrong_route p=0.00098`) and achieving Qwen4's first-ever positive `G2 > frozen_G0` margin (`+5W:2L, +9.4 pp, p = 0.227`), with `+18W:0L (p = 4e-6)` Stage-A and `0` chat/coding/OOD regressions. Three concrete surgical refinements target full `5/5` Berger IUT PASS + blind `python-algo-t4` lockbox confirmation:

1. **Symmetric 4-Turn Stage-B Search (`--repair-turns 4` for BOTH `G1` and `frozen_G0`):** In `v10c`, `G2` beat `frozen_G0` by `+5W:2L` while only upgrading `2/4` clusters (`C2, C3`), because `C1` (`dp_mod_skip_quad`) recovered `0/10` in 3 turns for `G1`. Adding one extra symmetric repair turn gives `G1` a clean shot to unlock `C1` as a 3rd upgraded Tier-4 cluster.
2. **Stabilized Arm-C Stage-B Consolidation (`--g2-steps 16 --frozen-steps 16 --g2-lr 2.6e-4 --frozen-lr 2.6e-4 --kl-beta 0.035 --stage-b-pos-all-solved`):** In `v10c`, `kl_beta = 0.025` + `lr = 2.8e-4` drove `placebo_shuffled` to `delta_frob = 2.24` and `2/32 = 6.25%` truncation (the sole `instrument_ok = false` trigger, while `G0_raw = 3.1%`, `G1 = 0.0%`, `G2 = 1.6%`, `frozen_G0 = 0.0%`). Slightly tightening `kl_beta` (`0.025 → 0.035`) and `lr` (`2.8e-4 → 2.6e-4`) at `16` steps keeps `placebo_shuffled` truncation `<= 5.0%` while preserving `~1.8–2.0` epochs of Tier-4 consolidation and trimming Stage-B training time.
3. **Empirically Rebalanced DEV & VAL Budgets (`<= 7,200s` DEV, `eval_stage_b <= 4,700s`, `VAL + lockbox <= 7,200s`):**
   - `DEV`: Trims `--g1-per-family 12`, `--cg1-per-family 5`, `--guard-per-family 8` (`DEV_GUARD_32`) to keep projected `DEV ≈ 6,750–6,915s <= 7,200s` even with 4-turn Stage-B search and up to `8–10` Stage-B jobs (`C1` unlocked).
   - `VAL + Lockbox`: Sizes `--eval-t2-per-family 6` (`EVAL_TIER4_24`, `168–172` uncached `B=1` calls even when ALL `3` clusters `[C1, C2, C3]` upgrade and lose Wave-2 `G1` cache hits!) so `eval_stage_b` lands at **`~3,900–4,250s <= 4,700s`** (`450–800s` buffer below `LOCKBOX_RESERVE_SECS = 2,500s`), leaving `~2,950s` inside `7,200s` for the `6`-cohort (`24`-task / `384`-hidden-test) blind `python-algo-t4` lockbox (`~2,150–2,400s`).

## 2. Corpus, Disjointness & Budget Table

- **Base Seed:** `2027031100`
- **Excluded Prior EVAL Manifests:** `100%` of all `45` prior EVAL pools (`routed_skill_rsi_v1..v33_g3` + `qwen4_routed_skill_rsi_v1..v10c`), audited `0` overlap by `data-lab @ 2cb1f15`.
- **Empirical `v10c`-Anchored Budget Table:**

| Pool / Stage | `v10c` Actual | `v11` Sizing | Projected `v11` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `798.2s` (`56` T3) | `48` T3 (`12/fam`) | `~685s` | — |
| `DEV: train_g1` | `733.5s` (`3` × 8) | `3` × 8 steps | `~730s` | — |
| `DEV: gate_g1` | `1,437.2s` (`40` gd + `24` CG1) | `32` gd + `20` CG1 | `~1,120s` | — |
| `DEV: search_stage_b` | `1,357.2s` (`40` T4, 3 turns) | `40` T4, 4 turns | `~1,540s` | — |
| `DEV: train_stage_b` | `2,164.9s` (`8` jobs, `105` steps) | `8–10` jobs × `<=16` (`~109–114` steps) | `~2,200–2,285s` | — |
| `DEV: gate_stage_b` | `434.4s` (`16` CG2) | `16` CG2 | `~435s` | — |
| **Total `DEV`** | **`6,925.4s`** | — | **`~6,710–6,795s` (`~405–490s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `4,845.4s` (`186` uncached calls, `2` cls) | `EVAL_TIER4_24 + T3_16 + OOD_16` (`168–172` uncached, up to `3` cls) | `~3,900–4,250s` | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T4 tasks) | `~2,150–2,400s` | — |
| **Total `VAL + Lockbox`** | **`4,845.4s`** | — | **`~6,050–6,650s` (`~550–1,150s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v10c` (`HOLD_STAY_DEV` on Stage-A/B saturation fail; `HOLD` with `0` lockbox spend if any of the 5 Berger IUT contrasts `p > 0.05`, Tier-3/OOD/chat/coding regresses, or instrument gates fail; `WEIGHT_RSI_CONFIRMED` requires `PROMOTE` on `EVAL_CONFIRM_56` AND blind `python-algo-t4` lockbox passing all 5 Berger IUT contrasts at `p <= 0.05`).
