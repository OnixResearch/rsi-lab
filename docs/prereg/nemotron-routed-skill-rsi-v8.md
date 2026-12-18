# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v8` (Budget-Calibrated Full Native Lattice Path A `K = 4` Multi-Gen SkillBank — `12/11/13/11` Steps + `EVAL_TIER2_40` + Blind Lockbox)

- **Status:** Frozen Pre-GPU Preregistration (Directly Refining `v7` `Vault Note 85`)
- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Orchestrator & Upstream Labs:** Executed 100% end-to-end inside `lattice` ([nemotron-routed-skill-rsi-v8.ncl](file:///workspace/git/rwkv-clm/workflows/nemotron-routed-skill-rsi-v8.ncl)) invoking `OnixResearch/data-lab @ 2cb1f15` (native `ControlArm` `--gen frozen_G0=...`) and `OnixResearch/environment-lab @ 63e9b8c` (native `all_paired_comparisons` 30-pair exact McNemar blind lockbox).

## 1. Exact Calibration Over `v7` (Strictly Empirically Timed on Live GB10 Hardware)

`v7` (`Vault Note 85`) cleared **every scientific DEV gate** (`G1` `7W:1L p=0.0352`, `SAT_OK` `G1 = 50/56` vs `frozen_G0 = 43/56`, **`3/3` clusters `[0, 1, 3]` strictly upgraded to `g2_c0/c1/c3`**, `placebo exec_pass_rate = 0.0`, `data-lab` `PASS clean=true`, and strictly-DEV `B = 1` **`G2 = 7/12 [58.3%] > G1 = 6/12 [50%] == frozen_G0 = 6/12 [50%] > placebo_shuffled = 4/12 [33.3%] > G0_raw = 3/12 [25.0%]`**!), while hitting `VOID_BUDGET_EXCEEDED` (`8,257.8s > 7,200.0s`) before `EVAL_CONFIRM` and revealing `g2_c3` was starved (`8` steps = `4/9` positives vs `frozen_c3`'s `12` steps).

`v8` locks in both exact fixes so the ENTIRE wave (Stage A + Stage B + Bit-Exact `B = 1` `EVAL_CONFIRM` + 6-Arm Blind Lockbox) finishes cleanly inside both `<= 7,200s` caps:
1. **Symmetric `repair_temp = 1.05` from Step 1 + `repair_turns = 2`:** Eliminates `v7`'s `507s` retry (`99.1%` distinctness proven at `1.05`) and saves `~600s` across `search_g1` (`~480s`) & `search_stage_b` (`~780s` on `14/fam = 56` tasks).
2. **Balanced `12 / 11 / 13 / 11` Training Schedule:**
   - `G1`: `12` steps (`lr = 2.4e-4`, matching `v3`'s `+31.25 pp`).
   - `G2`: **`11` steps** (`lr = 2.5e-4`, warm-started from `g1_c{c}` — `+38%` more Tier-2 updates than `v7`'s `8` steps so `g2_c3` sees `>= 67%` of its Tier-2 recoveries!).
   - `frozen_G0`: **`13` cold steps** (`lr = 2.4e-4`, still MORE Stage-B steps than `G2`, zero handicap!).
   - `placebo_shuffled`: **`11` steps** (`lr = 2.5e-4`, warm-started from `g1_c{c}`, exact step symmetry with `G2`, cross-cluster deranged CPU `exec_pass_rate <= 0.05`).
3. **Empirically Timed Split Sizing (`DEV_GUARD_24` & `EVAL_TIER2_40`, `14.26 s/prompt` `B = 1` Tier-2):**
   - `DEV_GUARD_24` (`6`/fam = `24` tasks, same-server `B = 1` with unrouted parity probe) saves `~390s` DEV.
   - `EVAL_TIER2_40` (`10`/fam = `40` tasks × 6 arms = `240` `B = 1` calls = `3,422s`) + `EVAL_TIER1_16` (`736s`) + `EVAL_OOD_16` (`368s`) + same-server `B = 1` retention (`G0` full `112` + `G2` `8+8` parity probes when `0` routed, or full `112` if any routed = `486s`) = **`5,012s`**, leaving **`2,188s` (`> 1,300s` reserve)** for the 6-arm 48-task blind external `environment-lab` lockbox!

## 2. Corpus, Gates & Budget

- **Fresh Zero-Overlap Seed:** `base_seed = 2026122800` excluding `100%` of `v1–v7` `EVAL_CONFIRM` manifests (`608` prior eval fingerprints excluded), verified `0` leaks by `data-lab @ 2cb1f15`.
- **All Binding Gates Unchanged:** Identical `g1-dev-gate`, `stage-b-sat-gate`, `>= 2` strictly upgraded clusters pre-VAL, `VOID_PLACEBO_DEGENERATE`, `VOID_BUDGET_EXCEEDED`, 5-contrast Berger IUT (`p1 < 0.05`) on bit-exact `B = 1` `EVAL_TIER2_40` + `EVAL_TIER1_16` + `EVAL_OOD_16` + `B = 1` retention, and conditional 6-arm `environment-lab @ 63e9b8c` blind lockbox.
- **Budget Projection (Strictly Calibrated to `v7` Live Measurements):**
  - `DEV`: `search_g1 (480s)` + `train_g1 (930–1,089s)` + `gate_g1 (1,490s)` + `search_stage_b (780s)` + `train_stage_b (1,800–2,000s)` + `gate_stage_b (1,000s)` = **`6,480–6,839s <= 7,200s`**.
  - `VAL` (100% Bit-Exact Same-Server `B = 1` incl. 6-Arm Blind Lockbox): `5,012s + 1,300s` = **`6,312s <= 7,200s`**.
