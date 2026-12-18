# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v4` (Path A: In-Distribution Difficulty-Ladder `K = 4` Multi-Gen Routed LoRA SkillBank)

- **Status:** Frozen Pre-GPU Preregistration (Directly Informed by Live `v1`–`v3` Receipts & Pre-Freeze Transfer Probes `task-12101`/`task-12109`)
- **Date:** 2026-12-06
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

## 1. Scientific Hypothesis & Empirical Grounding

Across `v1`–`v3` (`Vault Notes 79–81`), we established two empirical laws for routed PEFT LoRA RSI on 30B `Nemotron-3.5`:
1. **In-Distribution 1st-Gen Mastery:** Per-cluster routed LoRAs reliably deliver **`+31` to `+35 pp` weight-level gain with `0` chat/coding forgetting** (`v1`: `+32.8–35.2 pp` on `EVAL_128`, `p < 1e-8`; `v3`: `+31.25 pp` on `DEV_GUARD_32`, `p = 0.0106`).
2. **Structural Compatibility Law for `G1 → G2` Transfer:** Routing out-of-distribution 2-skill compositions (`v3`: `-21.9 pp`) or changed-dimensionality state arrays (`3D` Dijkstra / `2D` DP) through single-skill Tier-1 LoRAs causes negative transfer, **whereas same-state difficulty-ladder extensions yield strong positive `G1 > G0` transfer** (verified live pre-freeze in `task-12101` & `task-12109` on `gb10-node-2`: `t2_bitpack_acc` `5/8 → 8/8` [`+50 pp` Turn-0], `t2_dp_decay` `3/8 → 7/8` [`+50 pp` total], `t2_parity_hard` `2/8 → 5/8` Turn-0 [`+37.5 pp`]; pooled **`G0 = 25.0% → G1 = 58.3%` Turn-0, `62.5% → 83.3%` total**!).

**Path A (`v4`) Hypothesis:** Keeping `K = 4` clusters strictly in-distribution and advancing from **Tier-1 Core** (`G1`) to **Tier-2 Same-State Hard Extensions** (`G2`) avoids both `v1`'s saturation and `v3`'s compositional hijacking, enabling causal stacked `G0 → G1 → G2` weight improvement (`G2 > G0_raw, G1, frozen_G0, placebo_wrong_route, placebo_shuffled` at `p1 < 0.05` on bit-exact `B = 1` `EVAL_TIER2_48`) plus non-regressing `EVAL_TIER1_16`, `EVAL_OOD_16`, `0`-loss `B = 1` retention, and confirmation on the untouched 48-task blind external `environment-lab` `python-algo` lockbox.

## 2. Same-State Difficulty-Ladder Families (`K = 4`, `100%` Cluster Alignment, `0.0%` Truncation)

| Cluster | Tier-1 Core Family (`G1`) | Tier-2 Same-State Hard Extension (`G2`) |
| :---: | :--- | :--- |
| `0` | `ss_bv64_bitpack_merge_lanes` | `rs4_t2_bitpack_acc_nibble`: same 8-lane `gf256_mul` + `rotl64`, adds odd-round nibble-swap + reverse + running `acc` XOR output |
| `1` | `ss_py_parity_shortest_path` | `rs4_t2_parity_hard_cost`: same 2D `dist[n][mod_k]` Dijkstra, adds departure-step penalty `r * rem_pen` + `min(dist[n-1][rem_a], dist[n-1][rem_b])` |
| `2` | `ss_py_sliding_subarray_mod` | `rs4_t2_sliding_weighted`: same `O(n)` 2-tuple `(pref_m, pref_o)` monotonic deque, maximizes `len(S) * len_w + sum(S)` via prefix-sum deque ordering |
| `3` | `ss_py_dp_forbid_run` | `rs4_t2_dp_decay`: same 1D `dp[0..max_run]` array, adds even/odd index modifier (`even_b` / `odd_b`) + terminal streak bonus `r * end_b` |

- **Zero-Overlap Hygiene:** Fresh base seed `2026121200` excluding `100%` of `v1`, `v2`, and `v3` `EVAL_CONFIRM` semantic fingerprints, verified `0` leaks by Rust `data-lab audit-multigen-lineage`.

## 3. Splits, Arms, Non-Degenerate Controls & Gates

- **DEV Splits:** `DEV_OOD_CAL (48)`, `DEV_OOD_PROXY_24 (24)`, `DEV_SEARCH_G1 (64 = 16/fam Tier-1)`, `DEV_SEARCH_G2 (40 = 10/fam Tier-2)`, `DEV_CLUSTER_GATE_G1 (16 = 4/fam Tier-1)`, `DEV_CLUSTER_GATE_G2 (16 = 4/fam Tier-2)`, `DEV_GUARD_32 (32 = 8/fam Tier-1)`.
- **VAL Splits (100% Bit-Exact `B = 1`, `0.0%` A/A Noise!):** `EVAL_TIER2_48 (48 = 12/fam Tier-2, 6 arms)`, `EVAL_TIER1_16 (16 = 4/fam Tier-1, 4 arms)`, `EVAL_OOD_16 (16 = 8/fam OOD, 2 arms)`, `OOF_CHAT_64 (64)`, `RET_CODING_48 (48)`, and `blind_lockbox (48 = 6 arms, environment-lab python-algo)`.
- **Search Exploration Parity:** Both `G1` and `frozen_G0` use identical `max_repair_turns = 2` and `repair_temp = 0.85` (Pre-Train Stage-A Amendment: initial `search-g1` at `0.65` hit binding `VOID_HARNESS_DEFECT` `distinct = 0.8909 < 0.90` [`98/110`, 1 call short] before any training or VAL spend; `526.87s` stays honestly charged to `DEV` ledger while `repair_temp` is raised symmetrically to `0.85` for all search stages!).
- **Training Schedule (All Fixed `routed_skill_trainer.py` Invariants Active: Alternating `grad_accum=1` Replay, `<= 2.0` Pos Epochs, `max_seq_len=4096`):**
  - `G1`: `10` steps/cluster (`lr = 2.4e-4`, `kl_beta = 0.05`) on `DEV_SEARCH_G1`.
  - `G2`: `10` steps/cluster (`lr = 2.2e-4`, `kl_beta = 0.05` anchored to `G0_raw`), **warm-started from `g1_c{c}`**, trained on `G1`'s `DEV_SEARCH_G2` recoveries + replay (`in_domain_replay_g2` + `sft_verified_g1`).
  - `frozen_G0`: **`14` cold steps/cluster** (`lr = 2.2e-4`, `kl_beta = 0.05`, un-handicapped cold start — MORE Stage-B steps than `G2`'s `10`) from `G0_raw` on `frozen_G0`'s `DEV_SEARCH_G1 + DEV_SEARCH_G2` discoveries.
  - `placebo_shuffled`: `10` steps/cluster warm-started from `g1_c{c}` on **cross-cluster deranged Tier-2 pairs** (measured CPU `exec_pass_rate <= 0.05`; fail-closed `VOID_PLACEBO_DEGENERATE` if any upgraded cluster lacks a valid placebo adapter!).
  - `placebo_wrong_route`: cyclic shift `(pos + 1) mod |admitted|` across `G2`'s admitted adapters.
- **Binding Gates:**
  - Stage A (`g1-dev-gate`): `len(admitted_g1) >= 2`, `DEV_GUARD_32` gain `>= +6.0 pp` & `p1 <= 0.10`, `B = 1` retention (`chat_gross_losses == 0`, `ret_gross_losses <= 1`), `trunc <= 5%`, `think == 0`, `distinct >= 90%`, `reload_max_diff == 0.0`.
  - Stage B Pre-Train Guard: `G1` Tier-2 Turn-0 `<= 70%` AND `>= 2` clusters with `>= 3` recovered misses (`min_recovered_misses_per_cluster = 3`).
  - Stage B Pre-Confirm Guard (`DEV_CLUSTER_GATE_G2`): **`>= 2` clusters strictly upgraded to `g2_c{c}` (`net_vs_g0 >= 0` & `net_vs_g1 >= 0`, `g2_c{c} != g1_c{c}`)**, `VOID_PLACEBO_DEGENERATE` check, and hard `dev_worker_secs <= 7200.0` (`VOID_BUDGET_EXCEEDED`).
  - `EVAL_CONFIRM` (`PROMOTE` vs `HOLD`): All **5** Berger IUT contrasts (`G2 > G0_raw, G1, frozen_G0, placebo_wrong_route, placebo_shuffled`, `p1 < 0.05`) on bit-exact `B = 1` `EVAL_TIER2_48`, plus `EVAL_TIER1_16` (`G2 > G0_raw` & `net_vs_g1 >= -1`), `EVAL_OOD_16` (`net >= 0`), `B = 1` retention (`chat_gross_losses == 0`, `ret_gross_losses <= 1`), `trunc <= 5%`, `think == 0`.
  - Blind Lockbox (`WEIGHT_RSI_CONFIRMED` vs `HOLD_LOCKBOX`): Invoked ONLY on `PROMOTE` & `val_secs + 1300 <= 7200`; requires `G2 > G0_raw (p1 < 0.05)`, `G2 >= G1`, `G2 >= wrong_route`, `G2 >= shuffled`, `trunc <= 5%`, `think == 0`, `replay_refused == true`.

## 4. Budget Summary (`<= 7,200s` DEV & `<= 7,200s` VAL)
- **Projected `DEV`:** `baseline (880s)` + `search_g1 (540s)` + `train_g1 (895s)` + `gate_g1 (908s)` + `search_stage_b (760s)` + `train_stage_b (2,067s)` + `gate_stage_b (850s)` = **`6,900s <= 7,200s`**.
- **Projected `VAL` (100% Bit-Exact `B = 1`):** `EVAL_TIER2_48 (3,312s)` + `EVAL_TIER1_16 (608s)` + `EVAL_OOD_16 (304s)` + `G2` retention (`392s`) + 6-arm `blind_lockbox` (`1,296s`) = **`5,912s <= 7,200s`**.
