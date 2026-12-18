# Preregistration — `Qwen4-RoutedSkill-RSI-v10` (Sprint 70: Frontier Tier-3 → Tier-4 + DEV-Verified Arm-C Stage-B Consolidation + `EVAL_TIER4_32` + Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v10`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v10.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Architecture:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules) across the 3-Spark DGX GB10 parallel fleet (`gb10-node-1` + `gb10-node-3` serving, `gb10-node-2` trainer).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`) for all EVAL/gate/lockbox scoring, `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) untouched.
- **Target Provenance:** Strictly `DEV`-verified self-generated repair trajectories (`max_repair_turns = 3`, `repair_temp = 1.25`, canonicalized SFT code, `0%` VAL/EVAL/lockbox overlap audited by `data-lab @ 2cb1f15`).
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a` [`python-algo-t4`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation & DEV-Verified Delta from `v9`

In Sprint 69 (`Qwen4-RoutedSkill-RSI-v9`, Vault Note `115`), `--ladder t3_to_t4` completely broke `frozen_G0`'s DEV search saturation (`G1` solved **`35/48 [72.9%]`** vs `frozen_G0`'s **`25/48 [52.1%]`**, including **`9/12` vs `0/12`** on Tier-4 Sliding Cluster 3), with `0.0%` truncation on `G0_raw`/`G1`/`G2`, `0` chat/coding losses, and `EVAL_TIER3_16` jumping `43.8% → 62.5% → 81.3%`. However, `v9` under-trained Stage B (`8` steps, `lr = 2.0e-4`, `kl_beta = 0.08`, `61–75%` Tier-3 replay -> `0.57–0.80` realized epochs), leaving `DEV_CG2` flat (`0/12` on `C2+C3`).

A strictly **DEV-only sweep** (`0.0s` VAL, `0` lockbox) on `v9`'s saved `C2+C3` DEV trajectories directly compared `G1` vs three Stage-B consolidation recipes on `DEV_CG2` (`12` Tier-4 tasks) and `DEV_GUARD_48` (`24` Tier-3 tasks):

| DEV Sweep Arm | Stage-B Settings (`grad_accum=2`, `kl=0.025`) | `DEV_CG2` Tier-4 (`C2+C3`) | `DEV_GUARD` Tier-3 (`C2+C3`) | Trunc |
| :--- | :--- | :--- | :--- | ---: |
| `G1` (parent) | Stage A only | `0/12 (0.0%)` (`c2=0/6, c3=0/6`) | `11/24 (45.8%)` (`c2=6, c3=5`) | `0.0%` |
| `armA` | `16` steps, `lr=2.4e-4`, original replay | `5/12 (41.7%)` (`c2=3/6, c3=2/6`) | `20/24 (83.3%)` (`c2=11, c3=9`) | `0.0%` |
| `armB` | `20` steps, `lr=2.8e-4`, `t3_cap=4` | `7/12 (58.3%)` (`c2=5/6, c3=2/6`) | `15/24 (62.5%)` (`c2=6, c3=9`) | `0.0%` |
| **`armC` (selected)** | **`20` steps, `lr=2.8e-4`, `--stage-b-pos-all-solved` (`pos=t4_all`, `rep=t3_cap`)** | **`7/12 (58.3%)` (`c2=5/6, c3=2/6`)** | **`20/24 (83.3%)` (`c2=11, c3=9`)** | **`0.0%`** |

**Exact prospective changes in `v10` (applied 100% symmetrically to `G2`, `frozen_G0`, and `placebo_shuffled`):**
1. **Arm-C Stage-B Consolidation (`--stage-b-pos-all-solved`, `--g2-steps 18 --frozen-steps 18 --g2-lr 2.8e-4 --frozen-lr 2.8e-4 --kl-beta 0.025`):** Places all verified Stage-B solves (fixes + Turn-0) in `pos` and caps prior-tier replay to `max(4, len(pos))` in `rep` for exact `50/50` new-tier/prior-tier microbatch balance at every step (capped dynamically at `<= 2.0` epochs on `pos`). Applied identically to `frozen_G0` (and deranged `placebo_c*` receives matched `pos` length & `verdict_corr = 0.0`).
2. **Restored `EVAL_TIER4_32` Power (`--eval-t2-per-family 8`) + Trimmed DEV Splits (`g1=14, guard=8, cg1=6, g2=10, cg2=4`):** Reclaims `~1,065s` DEV to pay for `18`-step Stage-B training comfortably inside `7,200s` DEV, while utilizing `v9`'s `1,185s` spare VAL headroom (`3,515s` vs `4,700s`) to boost `EVAL_TIER4` from `24 → 32` tasks (`8/family`).

## 2. Corpus, Disjointness & Controls

- **Base Seed:** `2027031000`
- **Excluded Prior EVAL Manifests:** `100%` of all `42` prior EVAL pools (`routed_skill_rsi_v1..v33_g3` + `qwen4_routed_skill_rsi_v1..v9`), audited `0` overlap by `data-lab @ 2cb1f15`.
- **Splits:** `DEV_SEARCH_G1 = 56` (`14/fam` Tier-3), `DEV_SEARCH_G2 = 40` (`10/fam` Tier-4), `DEV_CG1 = 24` (`6/fam`), `DEV_CG2 = 16` (`4/fam`), `DEV_GUARD = 32` (`8/fam` Tier-3), `EVAL_CONFIRM_64 = EVAL_TIER4_32 (8/fam) + EVAL_TIER3_16 (4/fam) + EVAL_OOD_16`.
- **Controls (`B = 1`, bit-exact 2-Spark serving + two-wave read-only `G1` cache with 2-item live parity proofs):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`.
- **Blind Single-Use External Lockbox (`--lockbox-prefix python-algo-t4 --cohorts 6`):** Executed strictly on `PROMOTE` (`6` cohorts × `4` = `24` blind Tier-4 tasks, `384` hidden tests/arm, `expected == {}`, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).

## 3. Empirical `v9`-Anchored Budget Table & Stop Rules

- **3-Spark GB10 Caps (`AGENTS.md §1`):** `DEV <= 7,200s`; `VAL + lockbox <= 7,200s`; `LOCKBOX_RESERVE_SECS = 2,500s` (`eval_stage_b <= 4,700s`).

| Pool / Stage | `v9` Actual (`t3_to_t4`) | `v10` Sizing (`t3_to_t4`) | Projected `v10` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `873.9s` (`72` T3) | `56` T3 (`14/fam`) | `~680s` | — |
| `DEV: train_g1` | `687.6s` (`3` clusters × 8) | `3` clusters × 8 steps | `~690s` | — |
| `DEV: gate_g1` | `1,776.3s` (`48` guard + `24` CG1) | `32` guard + `24` CG1 | `~1,320s` | — |
| `DEV: search_stage_b` | `1,585.4s` (`48` T4 × 2) | `40` T4 × 2 | `~1,320s` | — |
| `DEV: train_stage_b` | `1,309.6s` (`7` jobs × 8) | `7` jobs × `<= 18` steps (`2.0`-ep cap) | `~1,850s` | — |
| `DEV: gate_stage_b` | `459.3s` (`24` CG2) | `16` CG2 | `~310s` | — |
| **Total `DEV`** | **`6,692.1s`** | — | **`~6,170s` (`~1,030s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `3,514.6s` (`EVAL_TIER4_24`) | `EVAL_TIER4_32 + T3_16 + OOD_16` | `~4,260s` (`~440s` below reserve) | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T4 tasks) | `~2,200–2,450s` | — |
| **Total `VAL + Lockbox`** | **`3,514.6s`** | — | **`~6,460–6,710s` (`~490s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v9` (`HOLD_STAY_DEV` on Stage-A/Stage-B saturation fail; `HOLD` with `0` lockbox spend if any of the 5 Berger IUT contrasts `p > 0.05`, retention/OOD regresses, or instrument gates fail; `WEIGHT_RSI_CONFIRMED` requires `PROMOTE` on `EVAL_CONFIRM_64` AND blind `python-algo-t4` lockbox passing all 5 Berger IUT contrasts at `p <= 0.05`).
