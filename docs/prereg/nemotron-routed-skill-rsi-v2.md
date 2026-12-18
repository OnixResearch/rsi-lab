# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v2` (Compositional Multi-Generation Routed LoRA SkillBank RSI)

- **Status:** Stage-0 Preregistration (**v2** — resolves all blockers from `#574` `@rev-opus2` and `#575` `@rev-gemini2`)
- **Date:** 2026-12-06
- **Regime:** `sleep_consolidation` (`--enable-experiment`, strictly isolated from frozen `optimizer_updates = 0` weight-compiler campaigns; `0.0` existing-campaign `α` spent; production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`teacher_calls = 0`, zero retrieved helpers at evaluation)
- **Prior Lineage:** Direct successor to `Nemotron-RoutedSkill-RSI-v1` (`HOLD_INVESTIGATE`, `deb4655a`, Vault Note 79 / Mneme `seq 179`), which confirmed **`+32.8 pp` (`50W:8L`, `p1 < 1e-8`) 1st-generation routed-LoRA weight gain on 128 fresh held-out tasks**, while honestly holding at Stage B due to `G1` saturating `DEV_SEARCH_G2` Clusters `0..2`, `placebo_shuffled` fallback, `B = 12` jitter, and a `+562s` DEV cap overrun.

---

## 1. Scientific Hypothesis & Evolving Artifact

We test **causal 2-generation weight-level self-improvement (`G0 → G1 → G2`)** via a **Compositional Routed PEFT LoRA SkillBank**:
- **Evolving Artifact (`SkillBank_t`):** `(Router_t, {LoRA_c}_{c in admitted_t})`, where:
  - `Router_t` is a **generation-staged unsupervised TF-IDF spherical k-means router** (zero family labels; uses the generation-arrival boundary between Stage-A `DEV_SEARCH_G1` and Stage-B `DEV_SEARCH_G2`, universal `def <ident>(` + boilerplate stripping with verified cross-tier wrapper parity, and leak-free `τ` calibrated strictly on `DEV_OOD_CAL`).
  - Each `LoRA_c` is a `6.79 MB` BF16 PEFT adapter (`r = 16, α = 32`, `36` locked upper-layer modules: attention `q/k/v/o_proj` across `layers >= 26` + `12` upper `shared_experts.{up,down}_proj`), served dynamically via `vLLM --enable-lora` and hashed + reloaded in a fresh container process between generations (`reload_max_diff == 0.0`).
- **Core Compositional Bootstrapping Hypothesis:**
  1. **Generation 1 (`G0 → G1`, Tier 1, `K_1 = 4`):** `G0_raw` runs self-verified Python inner search (`<= 2` repair turns, `teacher_calls = 0`) on `4` base algorithmic families (`Tier 1`) and consolidates recovered misses into `SkillBank_1` (`4` isolated LoRA adapters `g1_c0..3`).
  2. **Generation 2 (`G1 → G2`, Tier 2 Compositional, `K_1 = 4 → K_2 = 8`):** `SkillBank_1` (`G1`, reloaded from disk) explores `4` **compositional Tier-2 algorithmic families** (each composing two Tier-1 sub-skills) under the **EXACT same search call budget** as `frozen_G0` (which explores Tier-2 using raw `G0_raw`). During `DEV_SEARCH_G2`, `G1` routes each Tier-2 prompt to its nearest admitted Tier-1 LoRA via `Router_1`; during `train-stage-b`, `G2` expands the router to `K_2 = 8` (`4` preserved Tier-1 clusters `c0..3` + `4` new Tier-2 clusters `c4..7`) and **warm-starts each `g2_c{c}` (`c in 4..7`) from its unsupervised nearest admitted `G1` parent LoRA** `parent(c)` (only when `cosine(centroid_c, centroid_p) >= tau_parent`, zero family labels).
  3. **Causal Attribution (`AGENTS.md §7.5`):** Because `G1` never trains on Tier 2, **`G2 > G1` proves continual non-forgetting skill expansion**, while **`G2 > frozen_G0` on `EVAL_TIER2_96` is the primary causal multi-generation inheritance contrast** (comparing `G1`-driven exploration + `G1` LoRA warm-start against un-handicapped cold-start `frozen_G0` on the exact same Tier-2 pool and `K = 8` router).

---

## 2. Task Families, Splits & Zero-Overlap Hygiene

### 2.1 Tier-1 Base Families (`K_1 = 4`, all empirically `0.0%` truncation on `Nemotron-3.5-30B-A3B`)
1. `ss_bv64_bitpack_merge_lanes` — `GF(2^8)` 8-lane byte SPN round transform.
2. `ss_py_parity_shortest_path` — Modular-length state-space Dijkstra.
3. `ss_py_dp_forbid_run` — Bounded consecutive-run pick/skip DP with streak bonus & skip penalty.
4. `ss_py_sliding_subarray_mod` — `O(n)` bounded-length subarray with modular sum + odd-count parity.

### 2.2 Tier-2 Compositional Families (`K_2 = 8`, clusters `c4..7`; each composes two Tier-1 primitives)
1. `rs2_comp_bitpack_parity_path` (`bitpack` + `parity_path`): Edge weights `(a, b)` transformed via `GF(2^8)` 8-lane bitpack merge (`2–3` rounds), then modular-length parity Dijkstra (`0 → n-1`).
2. `rs2_comp_parity_path_forbid_run` (`parity_path` + `forbid_run`): Modular-length shortest path distances `dist[u]` from `0` to all reachable nodes `u`, form `vals[u] = bonus[u] - dist[u]` over reachable nodes, then bounded-consecutive-run pick/skip DP on `vals`.
3. `rs2_comp_bitpack_sliding_mod` (`bitpack` + `sliding_mod`): Transform `(a_i, b_i)` pairs (`n <= 1500` stress test, `2` SPN rounds) into `nums[i]` via `GF(2^8)` 8-lane bitpack merge, then `O(n)` bounded-length modular-sum + odd-parity subarray search.
4. `rs2_comp_forbid_run_sliding_mod` (`sliding_mod` + `forbid_run`): For each integer array block `B_j` (including one `n = 3000` `O(n)` stress block), compute `L_j = max(0, sliding_subarray_mod(B_j))`, then solve bounded-consecutive-run pick/skip DP over `[L_0, ..., L_{m-1}]`.

- **Verification & Hygiene:** Every Tier-2 family has `6` randomized test cases, executes `< 50 ms` under `RLIMIT_CPU = 2s`, is brute-force cross-checked in unit tests (`100%` positive control, `0%` rule-kill), uses identical prompt wrapper formatting as Tier 1 (preventing surface boilerplate shortcuts in `Router_2`), and uses fresh base seed `2026120700` with `0` SHA-256 semantic fingerprint overlap internally and against `v1`'s `eval_confirm_manifest.jsonl`, audited by Rust `data-lab audit-multigen-lineage`.

### 2.3 Disjoint Splits (Primary Tier-2 Confirm Re-Allocated to `N_eff = 96`!)
| Split | Pool | Count | Composition |
| :--- | :---: | :---: | :--- |
| `DEV_OOD_CAL` | DEV | `48` | `32` general chat + `16` general coding (matches `routed_skill_stage.py`; strictly disjoint from `OOF_CHAT_64` & `RET_CODING_48`) |
| `DEV_OOD_PROXY_24` | DEV | `24` | `2` unseen algorithmic families (`ss_bv64_popcount_prefix_xor`, `ss_py_cycle_jump_state`) for pre-GPU `Router_1` & `Router_2` check |
| `DEV_SEARCH_G1` | DEV | `48` | `12` × `4` Tier-1 families (shared pre-fork search pool) |
| `DEV_SEARCH_G2` | DEV | `56` | `14` × `4` Tier-2 compositional families (explored by `G1` vs `frozen_G0`) |
| `DEV_CLUSTER_GATE_G1` | DEV | `24` | `6` × `4` Tier-1 families (disjoint per-cluster `G1` admission gate, `routed_n >= 4`) |
| `DEV_CLUSTER_GATE_G2` | DEV | `24` | `6` × `4` Tier-2 families (disjoint per-cluster `G2` & `frozen_G0` Tier-2 admission gate, `routed_n >= 4`) |
| `DEV_GUARD_48` | DEV | `48` | `12` × `4` Tier-1 families (binding Stage-A `g1-dev-gate`, disjoint from `DEV_CLUSTER_GATE_G1`) |
| **`EVAL_TIER2_96`** | **VAL** | **`96`** | **`24` × `4` Tier-2 compositional families — PRIMARY 5-contrast causal multi-gen surface (`N_eff = 96`, zero Tier-1 dilution!)** |
| **`EVAL_TIER1_32`** | **VAL** | **`32`** | **`8` × `4` Tier-1 base families — Co-primary continual non-forgetting check (`G2 > G0_raw` & `G2` retains `G1`)** |
| **`EVAL_OOD_32`** | **VAL** | **`32`** | **`16` × `2` strictly unseen OOD families (`ss_oof_py_minmax_partition_k`, `ss_oof_bv64_gray_window_opt`)** |
| `OOF_CHAT_64` | DEV/VAL | `64` | General chat retention anchor (`B = 1` same-host deterministic, `0` gross losses required) |
| `RET_CODING_48` | DEV/VAL | `48` | General Python coding retention anchor (`B = 1` same-host deterministic, `<= 1` gross loss) |
| Blind Lockbox | VAL | `48` | External single-use `environment-lab` `python-algo` (`expected == {}`, 2nd replay refused), spent ONLY if `EVAL_CONFIRM` returns `PROMOTE` |

---

## 3. Generation-Staged Unsupervised Router Expansion (`K_1 = 4 → K_2 = 8`)

- **Stage A (`Router_1`, `K_1 = 4`):** Fit TF-IDF spherical k-means (`K = 4`) strictly on stripped `DEV_SEARCH_G1` prompts. Calibrate `τ_1 = clamp(p95(DEV_OOD_CAL) + 0.08, 0.16, 0.35)`.
- **Stage B (`Router_2`, `K_2 = 8`, generation-staged unsupervised, zero family labels):**
  1. Fit one shared TF-IDF vocabulary over stripped `DEV_SEARCH_G1 + DEV_SEARCH_G2`.
  2. Fit `4` spherical k-means centroids (`c = 0..3`) on `DEV_SEARCH_G1` inside the shared vocabulary and Hungarian-align to `Router_1` (fail closed if exact assignment agreement `< 0.95` OR mean centroid cosine `< 0.85`).
  3. Fit `4` new spherical k-means centroids (`c = 4..7`) on `DEV_SEARCH_G2` inside the shared vocabulary.
  4. Calibrate `τ_2 = clamp(p95(DEV_OOD_CAL) + 0.08, 0.16, 0.35)` strictly on `DEV_OOD_CAL`.
  5. **Bounded Parent Warm-Start (`tau_parent`):** For each Tier-2 cluster `c in 4..7`, compute `best_p = argmax_{p in admitted_G1} cosine(centroid_c, centroid_p)`. Set `parent(c) = best_p` **if and only if** `cosine(centroid_c, centroid_{best_p}) >= max(0.15, tau_1)`; otherwise `parent(c) = None` (cold init, preventing warm-starting from an unrelated cluster if a constituent primitive failed `G1` admission).
- **Mandatory Pre-GPU CPU Router Gates (`prepare-corpus`, fail-closed `VOID_ROUTER_COLLAPSE`):**
  1. `Router_1` routes **`>= 85%`** of `DEV_GUARD_48` AND **`>= 85%`** of `DEV_SEARCH_G2` (so `G1` actually uses its Tier-1 adapters during `DEV_SEARCH_G2`!) AND **`>= 50%`** of `DEV_OOD_PROXY_24`, with `<= 10%` `DEV_OOD_CAL` chat false-route rate.
  2. `Router_2` achieves **`>= 95%` joint `K = 8` purity** AND **`<= 5%` Tier-1↔Tier-2 cross-tier misrouting** across combined held-out `DEV_GUARD_48 + DEV_CLUSTER_GATE_G2`, routes **`>= 50%`** of `DEV_OOD_PROXY_24`, and has `<= 10%` `DEV_OOD_CAL` chat false-route rate.
  3. Explicit wrapper-boilerplate parity check confirming Tier-1 and Tier-2 share identical `Task ID / Function signature / Specification / Emit ONLY` wrappers.

---

## 4. Matched Arms, Un-Handicapped `frozen_G0`, Trainer Bug Fixes & Non-Degenerate Placebos

### 4.1 Required `routed_skill_trainer.py` Bug Fixes (Unit-Tested Before GPU)
1. **Fix `grad_accum = 1` Dead-Replay Bug (`#575` Blocker 1b):** When `grad_accum == 1` and `replay_rows` is non-empty, alternate `step % 2 == 0` (positive) / `step % 2 == 1` (in-cluster replay) so replay is genuinely 50/50 active (`0%` dead code!).
2. **Fix `<= 2.0`-Epoch Cap Accounting:** Compute `dynamic_step_cap` strictly from `n_pos` (and `n_pos + n_rep` when alternating) so positive examples NEVER exceed `2.0` realized epochs (`max_steps_eff = min(max_steps, floor(2.0 * n_pos) * (2 if has_replay else 1))` — or for `n_pos >= 6`, `<= 12` positive steps = `<= 2.0` pos epochs!).
3. **Fix `max_seq_len = 2048` Silent Drop:** Raise `max_seq_len = 4096` and fail closed (`VOID_TRAJ_TRUNCATED`) if any verified training trajectory exceeds `max_seq_len` or is silently dropped.
4. **Fix Hardcoded `placebo_shuffled` `verdict_corr = 0.0` (`#575` Blocker 4a):** Require `len >= 2`, use **cross-cluster derangement across `c4..7`** (each Tier-2 prompt paired with a verified completion from a *different* Tier-2 cluster — true wrong-algorithm placebo!), assert `deranged_frac == 1.0`, and compute **actual CPU subprocess execution pass rate** (`<= 0.05` verified!).

### 4.2 Arm Matrix & Un-Handicapped Cold-Start `frozen_G0`
| Arm | Router | Tier-1 (`c0..3`) | Tier-2 (`c4..7`) | Tier-2 Steps & Init |
| :--- | :---: | :--- | :--- | :--- |
| **`G0_raw`** | None | `base_model` | `base_model` | `0` |
| **`G1`** | `Router_1` (`K=4`) | Admitted `g1_c0..3` (`12` steps, `lr=2.2e-4`) | Routed via `Router_1` (`K=4`) | `0` (Tier-1 only) |
| **`G2`** | `Router_2` (`K=8`) | Preserved `r1.admitted_clusters` (`g1_c0..3`) | Admitted `g2_c4..7` (failed clusters fall back to **`base_model`** symmetrically!) | **`12` steps** (`lr=2.2e-4`), warm-started from `g1_c{parent(c)}` using `G1`'s `DEV_SEARCH_G2` recoveries |
| **`frozen_G0`** | `Router_2` (`K=8`) | Shared pre-fork `g1_c0..3` (identical `G0_raw` `DEV_SEARCH_G1` output) | Admitted `frozen_c4..7` (failed clusters fall back to **`base_model`** symmetrically!) | **`16` cold steps** (`lr=2.0e-4`, proven `v1` `+35.2 pp` optimal cold-start step count — **MORE Tier-2 steps than `G2`'s `12`**, eliminating cold-start starvation!) from `G0_raw` using `G0_raw`'s `DEV_SEARCH_G2` recoveries + nearest-centroid `DEV_SEARCH_G1` Tier-1 replay when `frozen` Tier-2 replay is scarce |
| **`placebo_wrong_route`** | `Router_2` (`K=8`, **tier-local cyclic shift**) | Cyclic shift strictly within admitted `c0..3` | Cyclic shift strictly within admitted `c4..7` (NEVER onto own Tier-1 parent!) | Same `G2` weights |
| **`placebo_shuffled`** | `Router_2` (`K=8`, exact `G2` admitted mask) | Preserved `g1_c0..3` | **`placebo_c4..7`** (`12` steps from **same `G1` warm-start init**, cross-cluster deranged Tier-2 pairs, measured CPU `exec_pass_rate <= 0.05`!) | **`12` steps** (`lr=2.2e-4`), fail-closed `VOID_PLACEBO_DEGENERATE` if any admitted `c in 4..7` lacks `placebo_c{c}` |

- **Cluster Gate Isolation (`DEV_CLUSTER_GATE_G2`):** `_gate_arm` in Stage B **explicitly preserves `r1.admitted_clusters` for `c0..3`** and gates **ONLY `c4..7`** on `DEV_CLUSTER_GATE_G2` (`routed_n >= 4`, `net_vs_g0 >= 0`, and for `G2`, `net_vs_g1 >= 0`; symmetric `base_model` fallback on rejection for BOTH `G2` and `frozen_G0` — never falling back to `g1` on `c4..7`!).

---

## 5. Binding Gates, Deterministic A/A Control & Blind Lockbox Criteria

1. **Mandatory `G0` Live GPU Smoke (`AGENTS.md §7.2`, Before Freeze):**
   - Verify multi-LoRA logprob shift + `reload_max_diff == 0.0` (already verified on `NemotronHForCausalLM`, re-checked on `v2` trainer).
   - **Empirical A/A Jitter & Speed Benchmark (`32` Tier-2 tasks × 2 passes):** Measure empirical `s/prompt` AND A/A discordant pairs at `B = 1` and `B = 4` (plus `B = 12` for DEV). Lock `EVAL_CONFIRM` batch size `B_eval` to **`B = 1`** if `projected_val(B=1) <= 7200s`, else lowest `B` empirically achieving **`<= 1/32` A/A discordant pairs** AND `projected_val <= 7200s` (fail-closed **`E_AA_JITTER_EXCEEDED`** if no `B` qualifies!).
   - **Empirical Budget Projection Gate (`E_BUDGET_PROJECTION_EXCEEDED`):** Project full `DEV` and `VAL` seconds from measured `s/step`, `s/prompt`, trainer load (`430s`), and vLLM boot (`180s`); fail closed before Stage A if `projected_dev > 7200s` OR `projected_val > 7200s`.
   - **6-Arm `environment-lab` Smoke:** Unit-test `seal_and_export_envlab_lockbox` tuple unpack AND verify `environment-lab grade-python-algo-submission` accepts a 6-arm synthetic submission cleanly on a throwaway temp directory (zero lockbox spend!).
2. **Stage-A Binding `g1-dev-gate` (`STOP_DEV` vs `CONTINUE`):**
   - `DEV_BASELINE` difficulty band: `G0_raw` lands strictly inside **`15%–70%`** on BOTH `DEV_GUARD_48` (Tier 1) and `DEV_CLUSTER_GATE_G2` (Tier 2) (`VOID_DIFFICULTY_BAND` otherwise).
   - `len(admitted_g1) >= 2`, `DEV_GUARD_48` gain `>= +6.0 pp` AND `p1 <= 0.10` (same-host `gb10-node-2`), `pre_admission_routed_rate >= 0.85`, same-host `B = 1` retention (`OOF_CHAT_64`: `net >= 0` & **`gross_losses == 0`**; `RET_CODING_48`: `net >= 0` & `gross_losses <= 1`), `trunc_rate <= 0.05`, `raw_think_hits == 0`, `distinct_ratio >= 0.90`, `reload_max_diff == 0.0`.
3. **Stage-B Pre-Train Saturation Guard & Pre-Confirm Gate (`STOP_DEV` vs `EVAL`):**
   - After `search_stage_b`, require `G1` Tier-2 Turn-0 solve rate **`<= 65%`** AND **`>= 2` Tier-2 clusters with `>= 4` recovered misses** (else clean `STOP_DEV` before spending `train_stage_b`!).
   - After `gate_stage_b`, require **`len(g2_new_admitted) >= 2`** (at least 2 of `c4..7` admitted on `DEV_CLUSTER_GATE_G2`), **`len(placebo_c4..7_trained) == len(g2_new_admitted)`** (`VOID_PLACEBO_DEGENERATE` otherwise), AND **`dev_worker_secs <= 7200.0`** (`VOID_BUDGET_EXCEEDED` otherwise).
4. **Stage-B Single-Pass `EVAL_CONFIRM_160` (`PROMOTE` vs `HOLD`, Berger IUT `α = 0.05`):**
   - **Primary (`EVAL_TIER2_96`, `N_eff = 96`, deterministic `B_eval`):** ALL **5** exact one-sided paired McNemar contrasts must clear **`p1 < 0.05`** (with `net > 0`):
     1. `G2 > G0_raw`
     2. `G2 > G1`
     3. `G2 > frozen_G0` *(primary causal multi-generation inheritance contrast)*
     4. `G2 > placebo_wrong_route` *(tier-2-only cyclic shift)*
     5. `G2 > placebo_shuffled` *(cross-cluster deranged Tier-2 placebo, verified CPU `exec_pass_rate <= 0.05`)*
   - **Co-Primary Tier-1 Non-Forgetting (`EVAL_TIER1_32`):** `G2 > G0_raw` (`p1 < 0.05`) AND `G2` vs `G1` net `>= -1`.
   - **OOD Transfer (`EVAL_OOD_32`):** `G2 >= G0_raw` (`net >= 0`).
   - **Same-Host `B = 1` Retention:** `OOF_CHAT_64` (`net >= 0`, **`gross_losses == 0`**) and `RET_CODING_48` (`net >= 0`, `gross_losses <= 1`) for `G2` (comparing against same-host `B = 1` `G0_raw` from `baseline`; `G1` already verified on same host in `gate_g1`).
   - **Instrument Hygiene:** `trunc_rate <= 0.05`, `raw_think_hits == 0`, `in_family_routed_rate >= 0.85`, `placebo_shuffled_exec_pass_rate <= 0.05`, zero `EVAL_CONFIRM` trajectory inspection.
5. **Blind External Lockbox (`environment-lab` `python-algo`, 48 tasks):**
   - Invoked **if and only if** `EVAL_CONFIRM_160` returns `PROMOTE` AND `val_worker_secs + 1300.0 <= 7200.0`.
   - Runs all 6 arms at deterministic `B_eval` on stripped `expected == {}` tasks, checks `trunc_rate <= 0.05` and `raw_think_hits == 0`, logs explicit `c0..3` vs `c4..7` vs `base_model` lockbox routing breakdown, verifies 2nd-replay refusal (`replay_refused == true`).
   - **Explicit `WEIGHT_RSI_CONFIRMED` Criteria:** `G2 > G0_raw` (`net > 0`, exact one-sided McNemar `p1 < 0.05`), `G2 >= G1` (`net >= 0`), `G2 >= placebo_wrong_route` (`net >= 0`), `G2 >= placebo_shuffled` (`net >= 0`), `trunc_rate <= 0.05`, `raw_think_hits == 0`, `replay_refused == true`. Otherwise **`HOLD_LOCKBOX`**.

---

## 6. Itemized `v1`-Calibrated Cumulative GPU Budget (`<= 7,200s` DEV & `<= 7,200s` VAL)

Calibrated strictly to `v1` measured receipts (`430s` trainer load, `12.0s/step` Tier-1, `12.5s/step` Tier-2, `180s` vLLM boot, `3.6s/prompt` `B=12`, `3.5s/prompt` `B=1` retention, `4.2s/call` parallel search):

| Pool | Stage | Workload | Projected Worker-Secs |
| :--- | :--- | :--- | :---: |
| **DEV** | `baseline` (same-host `gb10-node-2`) | `DEV_GUARD_48 (48)` + `CG1 (24)` + `CG2 (24)` [`B=12`: `345s`] + `OOF_CHAT_64 (64)` + `RET_CODING_48 (48)` [`B=1`: `390s`] | `735s` |
| **DEV** | `search_g1` | `48` Tier-1 tasks (`<=2` repair turns, `~92` calls) | `390s` |
| **DEV** | `train_g1` | `1` load (`430s`) + `4 × 12 = 48` steps (`576s`) | `1,006s` |
| **DEV** | `gate_g1` | `1` vLLM boot (`180s`) + `CG1 (24)` + `DEV_GUARD_48 (48)` [`260s`] + `B=1` retention (`390s`) | `830s` |
| **DEV** | `search_stage_b` | `56` Tier-2 tasks × `2` arms (`G1` + `frozen_G0`, `~220` calls) | `925s` |
| **DEV** | `train_stage_b` *(includes `placebo_c4..7`!)* | `1` load (`430s`) + `4×12` `g2` (`600s`) + `4×12` `placebo` (`600s`) + `4×16` `frozen` (`800s`) = `160` steps | `2,430s` |
| **DEV** | `gate_stage_b` | `1` vLLM boot (`200s`, reused by `eval_stage_b`!) + `CG2 (24)` × `3` arms (`G1, G2, frozen`; same-host `G0` reused from `baseline`) [`260s`] | `460s` |
| **DEV TOTAL** | **Hard Cap `<= 7,200s`** | **All DEV stages + `placebo_c4..7` training** | **`6,776s`** *(margin `424s`, gated by `G0` smoke projection)* |
| **VAL** | `eval_stage_b` (`0s` boot, container reused) | `EVAL_TIER2_96 (96 × 6 = 576)` at deterministic `B_eval` [`~2,400–3,500s`] + `EVAL_TIER1_32 (32 × 4 = 128)` [`~500s`] + `EVAL_OOD_32 (32 × 6 = 192)` [`~700s`] + `G2` `B=1` retention (`112`) [`390s`] | `~4,000–5,090s` |
| **VAL** | `blind_lockbox` (if `PROMOTE`) | `48` blind `environment-lab` tasks × `6` arms (`288` prompts at `B_eval`) | `~1,200–1,400s` |
| **VAL TOTAL** | **Hard Cap `<= 7,200s`** | **`EVAL_CONFIRM_160` + `B=1` retention + 6-arm Blind Lockbox** | **`~5,200–6,490s`** *(margin `710–2,000s`)* |

*(Note: If `G0` live smoke measures Tier-2 `s/step` higher than `12.5s` such that `projected_dev > 7,200s`, `cmd_smoke_gpu` fails closed with `E_BUDGET_PROJECTION_EXCEEDED` before Stage A — zero silent overruns.)*

---

## 7. Pre-Freeze Amendment (Calibrated Strictly from `G0` Live Smoke #1, Zero EVAL Touch)

`G0` live smoke #1 (`f9764ae9`, `gb10-node-2`) delivered four decisive empirical measurements *before* pre-GPU freeze (`AGENTS.md §7.2`):
1. **Batch-Size A/A Noise Curve on Nemotron-3.5 Mamba-2 + MoE:** `B = 1` achieved **`0 / 8 (0.0%)`** bit-exact A/A discordance (`29.6s/prompt` on verbose Tier-2), `B = 12` had `1/16 (6.25%)`, `B = 24` had **`7/24 (29.2%)`**, and `VLLM_BATCH_INVARIANT=1` is unsupported on Nemotron-H Mamba-2 kernels. Therefore, **ALL `VAL` evaluation (`EVAL_CONFIRM` + `blind_lockbox`) is locked to bit-exact `B = 1` (`0.0%` A/A noise)**.
2. **`--max-loras 16` Boot Overhead (`664s`):** Lowered runtime GPU slot cap from `--max-loras 16` to **`--max-loras 8`** (registering all 16 adapters via `--lora-modules`, swapping inactive adapters from CPU RAM seamlessly since at most 8 clusters are ever active in a single arm), cutting vLLM boot overhead by `~50%`.
3. **Verbose `gf256_mul` Tier-2 Sequence Length (`28.8s/step`, `~850` tokens):** Replaced the verbose 12-line `gf256_mul` loop inside `rs2_comp_bitpack_parity_path` and `rs2_comp_bitpack_sliding_mod` with a concise 4-line 8-lane byte-rotate-mix kernel (`rotl64`, `state.bit_count()`, 8 byte lanes — preserving `100%` `Router_1` / `Router_2` purity and parent warm-start cosines while cutting Tier-2 code length by `~40%`).
4. **Budget-Safe Split & Step Calibration (Final Pre-Freeze Lock Verified Against `G0` Smoke #2 Empirical Measurements: `442.9s` trainer load, `664–741s` vLLM boot, `24.4s/step` Tier-2 uncached, `9.56s/prompt` Tier-2 `B=12`, `25.22s/prompt` Tier-2 `B=1`, `0.0%` trunc, `37.5%` baseline, `0/8` `B=1` A/A):**
   - `DEV`: `DEV_SEARCH_G1 = 40` (`10`/fam), `DEV_SEARCH_G2 = 36` (`9`/fam, `min_recovered_misses_per_cluster = 3`), `DEV_GUARD_32 = 32` (`8`/fam), `DEV_CLUSTER_GATE_G1 = 16` (`4`/fam), `DEV_CLUSTER_GATE_G2 = 16` (`4`/fam); `g1_steps = 10` (`lr = 2.4e-4`), `g2_steps = 6` (`lr = 2.8e-4`, warm-started from `G1`), `placebo_steps = 6`, `frozen_steps = 7` (`lr = 2.6e-4`, cold-start `frozen` still receives MORE Tier-2 steps than `G2`). Worst-case conservative `DEV` projection = `7,086s <= 7,200s`.
   - `VAL` (**100% bit-exact `B = 1`, `0.0%` A/A noise!**): `EVAL_TIER2_32` (`32` = `8`/fam × `6` arms = `192` prompts; at `0.0%` A/A noise, `5W:0L` gives `p1 = 0.03125 < 0.05` and `6W:0L` gives `p1 = 0.0156 < 0.05`), `EVAL_TIER1_16` (`16` × `4` arms = `64` prompts), `EVAL_OOD_16` (`16` × `2` arms [`G0_raw, G2`] = `32` prompts), `G2` full `B = 1` retention (`112` prompts), and 6-arm `blind_lockbox` (`48` × `6` = `288` prompts). Worst-case conservative `VAL` projection (including lockbox) = `6,858s <= 7,200s`.

