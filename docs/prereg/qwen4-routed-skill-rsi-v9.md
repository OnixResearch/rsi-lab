# Preregistration — `Qwen4-RoutedSkill-RSI-v9` (Sprint 69: Frontier Tier-3 → Tier-4 Ladder + Native Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v9`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v9.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Architecture:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules on upper full-attention layers `{23, 27, 31, 35, 39}` and upper shared MoE experts `{24..39}`; frozen FP8 routed experts, linear attention, visual tower, and PLE untouched)
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`) for all EVAL/gate/lockbox scoring, `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) is strictly untouched.
- **Target Provenance:** Strictly `DEV`-verified self-generated repair trajectories (`max_repair_turns = 3`, `repair_temp = 1.25`, AST/canonicalized SFT code, `0%` VAL/EVAL/lockbox overlap audited by `data-lab audit-multigen-lineage @ 2cb1f15`).
- **Upstream Friction:** `OnixResearch/environment-lab: missing native K=4 Tier-4 blind lockbox (python-algo-t4) -> landed and pushed to origin/main at ac82e7a4533d13fb1e0a03b924d0e887ee0c627a (40/40 unit tests PASS, clippy -D warnings clean, ~/.local/bin/environment-lab rebuilt, verified 32/32 [8/8/8/8] zero-label Router_2 alignment)`

## 1. Motivation & Exact Delta from `v8`

In Sprint 68 (`Qwen4-RoutedSkill-RSI-v8`, `--ladder t2_to_t3`, Vault Note `114`), `Qwen4` cleared **4/5 Berger IUT contrasts** on fresh held-out `EVAL_TIER3_40` (`G2 = 28/40 [70.0%]` beating `G0_raw [p=0.000916]`, `G1 [p=0.019287]`, `placebo_shuffled [p=0.032715]`, and `wrong_route [p=0.024521]`), with zero Tier-2 forgetting (`EVAL_TIER2_16: 25.0% -> 68.8% -> 75.0%`, `0` chat/coding losses). Only `G2 > frozen_G0` (`28/40` vs `31/40`) missed, for two diagnosed DEV-level reasons:
1. `Qwen4 G0_raw` was still strong enough on Tier-3 (`40.0% [16/40]` on `EVAL_TIER3_40`, `45.8% [22/48]` Turn-0 on `DEV_SEARCH_G2`) for `frozen_G0` to recover `48/48 (100%)` of Tier-3 DEV tasks in 3 repair turns without `G1`.
2. `stage_b_cluster_has_sufficient_fixes` had a `>= 75%` high-mastery cutoff that skipped `g2_c3` when `G1` solved `8/12 (66.7%) + 2` fixes while `frozen_G0` trained all 4 clusters (`frozen_c0..c3`).

**Exact two prospective changes in `v9`:**
1. **Elevate the difficulty ladder one full tier (`--ladder t3_to_t4`):**
   - **Stage A (`G0 → G1`):** `RS33_TIER3_FAMILIES` (`rs33_t3_bitpack_keysched`, `rs33_t3_parity_heat_dijkstra`, `rs33_t3_sliding_triphase_pos`, `rs33_t3_dp_quad_triphase`).
   - **Stage B (`G1 → G2` & `frozen_G0`):** Calibrated frontier `RS69_TIER4_FAMILIES` (`tools/nemotron-rsi/routed_skill_t4_tasks.py`: `rs69_t4_bitpack_sbox_cbc`, `rs69_t4_parity_heat_cooldown`, `rs69_t4_sliding_quadphase_budget`, `rs69_t4_dp_mod_skip_quad`), preserving exact `fn_name`, `signature`, and `K = 4` zero-label router clusters.
   - **Pre-GPU Live Calibration Gate (`AGENTS.md §6.2 & §6.3`, verified on 2-Spark DEV `n = 32`):**
     - Positive control: `32/32 (100%)`
     - Rule-kill control: `0/32 (0.0% <= 25%)`
     - Wrapper boilerplate parity: `True`
     - Zero-label `Router_1 → Router_2` alignment: `r1_on_t4_purity = 1.0`, `routed = 1.0`, `r1_r2_agree = 1.0`, `chat_false = 0.0`, `align_cos = 0.9560`
     - `Qwen4 G0_raw` Turn-0 on `RS69_TIER4`: **`9/32 (28.1%)`** (squarely inside `[15%, 70%]`)
     - `Qwen4 G0_raw` 3-turn repair total: **`22/32 (68.8%)`** (`8/8` bitpack, `8/8` parity-heat-cooldown, **`5/8` sliding-quadphase-budget**, **`1/8` dp-mod-skip-quad**) — `frozen_G0` genuinely cannot saturate Tier-4 without `G1` Tier-3 consolidation!
     - Truncation & think hygiene: `trunc = 4.65% <= 5.0%` (even across 3-turn `temp=1.25` repair), `raw_think_hits = 0`.
2. **Lower Stage-B high-mastery threshold (`0.75 → 0.60`):** `stage_b_cluster_has_sufficient_fixes` now qualifies an admitted `G1` cluster with `>= 60%` Turn-0 and `>= 2` fixes (unit-tested in `tests/test_qwen4_routed_skill.py`), preventing high-mastery `G1` clusters (`8/12 + 2`) from being skipped while `frozen_G0` trains.

## 2. Corpus, Disjointness & Controls

- **Base Seed:** `2027030900`
- **Excluded Prior EVAL Manifests:** `100%` of all prior EVAL pools (`routed_skill_rsi_v1..v33_g3` + `qwen4_routed_skill_rsi_v1..v8`), verified `0` overlap by `data-lab audit-multigen-lineage`.
- **Splits (sized empirically against `v8` `budget_ledger.json` to fit comfortably inside `7,200s` DEV and `7,200s` VAL + blind lockbox):** `DEV_SEARCH_G1 = 72` (`18/fam` Tier-3), `DEV_SEARCH_G2 = 48` (`12/fam` Tier-4), `DEV_CG1 = 24` (`6/fam`), `DEV_CG2 = 24` (`6/fam`), `DEV_GUARD = 48` (`12/fam` Tier-3), `EVAL_CONFIRM_56 = EVAL_TIER4_24 (6/fam) + EVAL_TIER3_16 (4/fam) + EVAL_OOD_16`.
- **Training Hyperparameters (identical to `v8`):**
  - Stage A (`train-and-gate-g1`): `max_steps = 8`, `grad_accum = 2`, `lr = 2.0e-4`, `kl_beta = 0.08`, `max_train_loss = 0.35`, `lora_rank = 16`, `lora_alpha = 32.0`.
  - Stage B (`train-stage-b`): `g2_steps = 8`, `g2_lr = 2.0e-4`, `frozen_steps = 8`, `frozen_lr = 2.2e-4`, `grad_accum = 2`, `kl_beta = 0.08`, `replay_t1_ratio = 1`.
- **Mandatory Controls Evaluated in `EVAL_CONFIRM_56` (`B = 1`, bit-exact 2-Spark serving `gb10-node-1` + `gb10-node-3`, two-wave read-only `G1` cache with 2-item live parity proof for non-upgraded clusters):**
  - `G0_raw`, `G1` (freshly reloaded promoted parent), `G2` (stacked child), `frozen_G0` (matched-budget single-hop Tier-4 fork from `G0_raw`), `placebo_shuffled` (response-shuffled LoRA control), `placebo_wrong_route` (mismatched cluster routing control).
- **Blind Single-Use External Lockbox (`--lockbox-prefix python-algo-t4 --cohorts 6`):**
  - Executed **only** if `EVAL_CONFIRM_56` passes all 5 Berger IUT contrasts + retention + instrument gates (`PROMOTE`).
  - Sealed fresh via `environment-lab seal-python-algo-t4-lockbox --cohorts 6` (`6` cohorts × `4` = `24` blind Tier-4 tasks, `384` hidden tests/arm, `expected == {}`, `hidden_tests == []`, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`), grading all 6 arms in a single pass.

## 3. Compute Caps, `v8`-Anchored Budget Plan, Stop Rules & Promotion Criteria

- **3-Spark GB10 Caps (`AGENTS.md §1`):** `DEV <= 7,200s` cumulative worker-seconds; `VAL + lockbox <= 7,200s` cumulative worker-seconds; `LOCKBOX_RESERVE_SECS = 2,500s` (so `eval_stage_b` MUST finish `<= 4,700s`).
- **Empirical `v8`-Anchored Budget Table:**

| Pool / Stage | `v8` Actual (`t2_to_t3`) | `v9` Sizing (`t3_to_t4`) | Projected `v9` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `569.3s` (`88` T2) | `72` T3 tasks (`18/fam`) | `~580s` | — |
| `DEV: train_g1` | `768.6s` (`4` clusters) | `4` clusters × 8 steps | `~770s` | — |
| `DEV: gate_g1` | `1,835.6s` (`64` guard + `32` CG1) | `48` guard + `24` CG1 | `~1,350s` | — |
| `DEV: search_stage_b` | `869.1s` (`48` T3 × 2 arms) | `48` T4 × 2 arms | `~1,050s` | — |
| `DEV: train_stage_b` | `1,191.3s` (`8` jobs) | `10–12` jobs × 8 steps | `~1,450s` | — |
| `DEV: gate_stage_b` | `426.8s` (`24` CG2) | `24` CG2 | `~480s` | — |
| **Total `DEV`** | **`5,660.7s`** | — | **`~5,680s` (`~1,520s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `5,990.4s` (`40×6 + 16×3 = 288` calls) | `24×6 + 16×3 − ~16` cached `g1` = `~176` calls + `ood/chat/ret` | `~3,870–4,470s` | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` T4 tasks × 6 − `~12` cached = `~132` calls) | `~2,240–2,500s` | — |
| **Total `VAL + Lockbox`** | **`5,990.4s`** | — | **`~6,110–6,970s`** | **`<= 7,200s`** |

- **Instrument Gates (`AGENTS.md §6.2`):** Pooled length-stopped truncation `<= 5.0%` and `raw_think_hits == 0` strictly from raw generated token IDs; `0` chat/coding retention losses; `Router_1`/`Router_2` agreement `>= 0.95` and `align_cos >= 0.85`; zero-label router purity & `<= 5%` OOD false-route rate.
- **Stop Rules (binding):**
  - Halt in DEV (`HOLD_STAY_DEV`, `0.0s` VAL, `0` lockbox) if Stage A fails `DEV_GUARD_48` admission (`< 2` admitted clusters or `p > 0.05` or retention loss) or Stage B fails `g2_saturation_ok`.
  - Halt before blind lockbox (`HOLD`, `0` lockbox calls spent) if `EVAL_TIER4_24` fails any of the 5 one-sided exact paired Berger IUT contrasts (`G2 > G0_raw`, `G2 > G1`, `G2 > frozen_G0`, `G2 > placebo_shuffled`, `G2 > placebo_wrong_route`, each `p <= 0.05`), Tier-3 retention regresses, OOD regresses, or instrument gates fail.
  - **`WEIGHT_RSI_CONFIRMED` Claim Gate:** Requires `PROMOTE` on `EVAL_CONFIRM_56` AND blind single-use `environment-lab python-algo-t4` (`6`-cohort / `24`-task / `384`-hidden-test) lockbox passing all 5 Berger IUT contrasts (`p <= 0.05`) with `0` replay/integrity violations.
