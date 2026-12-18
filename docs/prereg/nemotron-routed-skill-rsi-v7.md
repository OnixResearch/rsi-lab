# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v7` (End-to-End Native Lattice Path A `K = 4` Multi-Gen SkillBank — Calibrated Tier-2 + `14`/fam `DEV_SEARCH_G2`)

- **Status:** Frozen Pre-GPU Preregistration (Directly Refining `v6` `Vault Note 84`)
- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Orchestrator & Upstream Labs:** Executed 100% end-to-end inside `lattice` ([nemotron-routed-skill-rsi-v7.ncl](file:///workspace/git/rwkv-clm/workflows/nemotron-routed-skill-rsi-v7.ncl)) invoking `OnixResearch/data-lab @ 2cb1f15` (native `ControlArm` `--gen frozen_G0=...`) and `OnixResearch/environment-lab @ 63e9b8c` (native `all_paired_comparisons` 30-pair exact McNemar blind lockbox).

## 1. Exact Surgical Calibration Over `v6` (Zero Gate Loosening, Full Same-Server `B = 1` Parity)

`v6` (`Vault Note 84`) proved our Stage-A engine is solved (**`9W : 0L`, `+28.1 pp`, `p1 = 0.0020`**, `0` chat/coding losses, `0.0%` trunc) and confirmed massive zero-shot Tier-1 → Tier-2 transfer (**`+40 pp` on `bitpack`, `+30 pp` on `parity`**, `+20 pp` pooled), while stopping cleanly at `stage-b-sat-gate` solely because `rs4_t2_sliding_weighted` was `90–100%` too easy and `10`/fam left `parity` 1 recovery short (`2` vs `3`).

`v7` applies two calibrated fixes verified live pre-freeze:
1. **Replace Saturated `rs4_t2_sliding_weighted` (`90–100%`) with `rs7_t2_sliding_triphase`:** Same `O(n)` (`n = 5000`) `solve_sliding_subarray_mod` signature and `100%` Cluster `2` alignment, adding forbidden-element barrier resets + 3-phase cyclic weighted subarray sum (`G0 = 4/6 [66.7%]`, `rec = 1/2`, `tot = 5/6`, `0.0%` trunc in pre-freeze live probe; `100%` brute-force verified).
2. **Expand `DEV_SEARCH_G2` from `10/fam → 14/fam` (`56` tasks total) with `repair_turns = 3` (`repair_temp = 1.05`, Pre-Train Amendment: initial `search-g1` at `0.85` hit `VOID_HARNESS_DEFECT` `distinct = 0.8983 < 0.90` [`106/118`, 1 call short] before any weights were trained or `VAL` touched; `507.33s` stays honestly charged to `DEV` ledger while symmetric `repair_temp` is raised to `1.05` across all search stages!):** Gives `parity_hard_cost`, `dp_decay`, and `sliding_triphase` (plus `bitpack_acc_nibble`) `4–8` misses each so `3–4` clusters cleanly clear `>= 3` recoveries while keeping pooled `G1` Tier-2 Turn-0 squarely `<= 70%`.
3. **100% Same-Server `--enable-lora` `B = 1` Parity + Fast Unrouted Parity Verification in `gate_g1`:** Evaluates `G0_raw` on all `32` `DEV_GUARD_32` tasks and `G1` on all routed tasks + `4` unrouted bit-exact parity probes (failing closed `E_SAME_SERVER_PARITY_DRIFT` on any flip), saving `~300s` DEV budget while keeping full `112 + 112` same-server `B = 1` retention in `VAL`.

## 2. Corpus, Gates & Budget

- **Fresh Zero-Overlap Seed:** `base_seed = 2026122400` excluding `100%` of `v1–v6` `EVAL_CONFIRM` manifests (`528` prior eval fingerprints excluded), verified `0` leaks by `data-lab @ 2cb1f15`.
- **Stage-A / Stage-B Schedules & Gates:** Identical binding gates to `v6` (`14`-step `G1`, `8/12/8` Stage B `g2`/`frozen`/`placebo`, `>= 2` strictly upgraded clusters pre-VAL, 5-contrast Berger IUT `p1 < 0.05` on bit-exact `B = 1` `EVAL_TIER2_48` + `EVAL_TIER1_16` + `EVAL_OOD_16` + full same-server `B = 1` retention, and conditional 6-arm blind external `environment-lab @ 63e9b8c` lockbox).
- **Budget Projection (Calibrated Strictly to `v6` Measured Timings):**
  - `DEV`: `search_g1 (540s)` + `train_g1 (960s)` + `gate_g1 (1,650s)` + `search_stage_b (950s)` + `train_stage_b (1,410–1,736s)` + `gate_stage_b (900s)` = **`6,410–6,736s <= 7,200s`**.
  - `VAL` (100% Bit-Exact Same-Server `B = 1` incl. Full `G0+G2` Retention & 6-Arm Blind Lockbox): **`6,076s <= 7,200s`**.
