# Preregistration — `Nemotron-RoutedSkill-RSI-v34-G3` (Sprint 74: 3rd-Generation Stacked Weight-RSI `G0 → G1 → G2 → G3` with Arm-C + `[0, 1, 3]` Parity + Symmetric 8-Step `kl = 0.06`)

- **Wave ID:** `Nemotron-RoutedSkill-RSI-v34-G3`
- **Workflow DAG:** `workflows/nemotron-routed-skill-rsi-v34-g3.ncl` (11-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model, Parent & Fleet:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` reloading and SHA-256-verifying the promoted, blind-lockbox-confirmed `v32` (`WEIGHT_RSI_CONFIRMED`, Vault Note `110`, `verdict_digest_sha256 = f86ceb616b957d9f…`, `g1_c{0,1,3}`, `g2_c{0,1,3}`) parent with ZERO human edits across generations; served on warm `--enable-lora` `gb10-node-1:8101` (`max_loras=16`, `max_cpu_loras=24`) with offline `--network none` training on `gb10-node-2` (incumbent `vllm_dsv41` cleanly paused under active claim and to be restored immediately upon completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`, unified decode `rep_pen = 1.0`, `enable_thinking = False`), `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ a24f297` [`python-algo-t3`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Pre-Freeze Live DEV Smoke Catch (`AGENTS.md §6.2–§6.3`) & Design Rationale

Before freezing `v34-G3`, we ran a live DEV smoke (`n = 16`, `4`/fam, smoke-only seed `2027049900`) evaluating `G0_raw` and hash-locked `v32` `G2` (`g2_c{0,1,3}`) on `RS69_TIER4_FAMILIES`:
- `G0_raw` Turn-0: `2/16 (12.5%)`, `trunc = 6.2%`, `think = 0`.
- `v32` `G2` Turn-0: `5/16 (31.2%)` (`C0 bitpack = 4/4` zero-shot!), **BUT `trunc = 25.0%` (`4/16`)**.
- Per-cluster diagnostic proved `100%` of `G2`'s truncation came from frozen `v32` `g2_c3` looping `'NEG, NEG, NEG...'` to `4,096` tokens on 3D-table `rs69_t4_dp_mod_skip_quad` (`g2_c0`, `g2_c1`, and `base` were all `0%` trunc). Because frozen `v32` `g2_c3` cannot be edited pre-Stage-C, `RS69_TIER4_FAMILIES` would automatically fail `instrument_ok` (`arm_trunc_rates["G2"] = 0.25 > 0.05`).

**Exact `v33-G3 → v34-G3` fixes on verified-clean `RS33_TIER3_FAMILIES` (`v33-G3` proved ALL 7 arms `<= 3.1%` trunc, `0` think hits, `instrument_ok = true`):**
1. **Arm-C (`--stage-c-pos-all-solved`):** Both `G3`, `frozen_G0`, and cross-cluster deranged `placebo_shuffled` train symmetrically on **all verified Tier-3 solves (`fixes + Turn-0`)** in `pos`, with interleaved `1:1` Tier-2:Tier-1 continual replay capped to `max(4, len(pos))` in `rep` — eliminating `v33-G3`'s `82%` replay dilution (`g3_c1` had `pos = 7, rep = 31, loss = 0.3976`!).
2. **`[0, 1, 3]` Qualification Parity (`pos_all_solved = True`):** Unlocks `g3_c3` (`n_fixes >= 2 and n_fixes + n_turn0 >= 3`, matching `frozen_G0`'s `>= 3` total-solve bar — in `v33-G3`, `C3` had `2` fixes + `6` Turn-0 = `8/12` solved and was locked out!), upgrading all `3/3` active clusters instead of `2/3`.
3. **Symmetric Training (`--g3-steps 8 --frozen-steps 8 --g3-lr 2.4e-4 --frozen-lr 2.4e-4 --kl-beta 0.06`):** Fixes `v33-G3`'s `5`-step vs `7`-step asymmetry while keeping Nemotron `delta_frob` safe (`~1.8–2.0`, `trunc <= 5%`) and pushing `placebo_shuffled` (`8` steps of off-cluster deranged code at `kl = 0.06`) cleanly below `G3` instead of acting as 5-step gentle regularization.
4. **Budget-Clean `EVAL_TIER3_24` + `6`-Cohort Lockbox:** Resizes `eval_t3_per_family` from `8 → 6` (`24` Tier-3 tasks = `18` active routed tasks across `[0, 1, 3]`) + `EVAL_TIER2_12` + `EVAL_TIER1_12` + `EVAL_OOD_16` + `6`-cohort `python-algo-t3` blind lockbox (`24` blind tasks / `384` hidden tests), bringing `VAL` comfortably below the `4,700s` lockbox reserve cliff (`v33-G3` was `5,481s` at `8/fam`).
5. **Fresh Seed & Zero Overlap:** `base_seed = 2027040100`, auto-excluding all `56+` prior `routed_skill_rsi_v*` + `qwen4_routed_skill_rsi_v*` EVAL manifests PLUS all `v32` and `v33_g3` DEV/EVAL manifests (`0%` overlap verified by `data-lab`).

## 2. Empirical `v33-G3`-Anchored Budget Table & Stop Rules

| Pool / Stage | `v33-G3` Actual | `v34-G3` Sizing | Projected `v34-G3` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_stage_c` | `1,934.2s` (`48` T3, 3 turns) | `48` T3 (`12/fam`), 3 turns | `~1,930s` | — |
| `DEV: train_stage_c` | `1,843.5s` (`7` jobs, `40` st) | `9` jobs × `<= 8` st (`~72` st) | `~2,910s` | — |
| `DEV: gate_stage_c` | `828.3s` (`16` CG3) | `16` CG3 (`4/fam`) | `~830s` | — |
| **Total `DEV`** | **`4,606.0s`** | — | **`~5,670s` (`~1,530s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_c` | `5,481.5s` (`32` T3, `256` calls) | `EVAL_TIER3_24 + T2_12 + T1_12 + OOD_16` (`212` calls) | `~4,460–4,620s` | **`<= 5,325s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T3 tasks, `1,875s` reserve) | `~1,950s` | — |
| **Total `VAL + Lockbox`** | **`5,481.5s`** | — | **`~6,410–6,570s` (`~630–790s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** `HOLD_STAY_DEV` if Stage-C search fails saturation/hygiene or `< 2` clusters strictly upgrade on `DEV_CGATE_G3`; `HOLD` with `0` blind lockbox calls if any of the **6** Berger IUT contrasts (`G3 > G0_raw`, `G3 > G1`, `G3 > G2`, `G3 > frozen_G0`, `G3 > placebo_wrong_route`, `G3 > placebo_shuffled`) fails `p1 < 0.05` on `EVAL_TIER3_24`, or if Tier-2/Tier-1/OOD/chat/coding retention or instrument gates (`trunc <= 5%`, `think == 0`) fail; **`WEIGHT_RSI_G3_CONFIRMED`** requires `PROMOTE` on `EVAL_CONFIRM` AND passing the single-use blind external `environment-lab python-algo-t3` (`--cohorts 6`) lockbox with second-replay refusal verified.
