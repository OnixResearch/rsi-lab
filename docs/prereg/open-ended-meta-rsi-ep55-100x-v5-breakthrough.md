# Stage-0 Preregistration: 100× RSI + Meta-RSI v5 (Breakthrough Edition) — Tree-Search Meta-RSI, Live Kernel Evolution, `7×` Dual-Spark DEV Preflight, Full-Density 2-Parent SVD Blends, High-Yield `12 → 3` Funnel & `scale_1.25` Extrapolation Surgery (`meta_epoch_055+`)

- **Date:** 2026-12-31
- **Status:** **PENDING Stage-0 Adversarial Preregistration Review (`AGENTS.md §6.1`)** & **`<= 90s` Live Spark 2 Smoke Gate (`AGENTS.md §6.2`)** — Must pass independent Stage-0 review and commit to `main` strictly prior to any `meta_epoch_055` GPU spend.
- **Regime & Target Provenance (`AGENTS.md §1`):** `regime = "sleep_consolidation"` (`teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `retries = 0` at held-out `B=1` `EVAL`, `0.0` existing-campaign `α` spent). All training, triage, screening, preflight, and in-VRAM probe targets are strictly learner-continued, `DEV`-verified Noble Rust-to-NSSA trajectories verified by the deterministic in-repo `noble-rust-to-nssa` verifier (`0%` `VAL`/`EVAL`/`anchor`/`lockbox` overlap), paired with non-promotable causal controls (`frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`). Production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) remains strictly isolated.
- **Orchestration:** 100% Lattice-native 3-Spark overlapped DAG ([`workflows/open_ended_meta_rsi_3spark_v5.ncl`](../../workflows/open_ended_meta_rsi_3spark_v5.ncl), [`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)) with strict `V5 > V4 > V3 > V2 > V1` routing precedence and unconditional `Merge("settled")` `vllm_dsv41` custody restoration.
- **Activation Gate:** Strictly **default-off (`RSI_100X_V5=0`)** so `100× v4` (`RSI_100X_V4=1`), `100× v3` (`RSI_100X_V3=1`), and `100× v2` (`RSI_100X_V2=1`) remain bit-reproducible; enabled prospectively starting at `meta_epoch_055` via `RSI_100X_V5=1` (building on `RSI_100X_MODE=1`, `RSI_100X_V2=1`, `RSI_100X_V3=1`, `RSI_100X_V4=1`).

---

## 1. Evidence Motivation (`ep53–ep54` Live Aggregate Telemetry Only; Zero VAL/EVAL Trajectory Inspection)

Our first live `100× RSI v4 (Shift-Left Edition)` campaign (`meta_epoch_053 → meta_epoch_054`, `epoch_044_g3 → epoch_045_g3`, commit `1ddbec73`, Vault Note 219 `755f7f2d`) completed cleanly with **`0/SUCCESS`** in **`3h 6m 15s`** (`0` crashes, `0.0%` truncation, `0` think hits, `0/360` rolling Noble anchor losses across 29 pure-Noble epochs, `6,871` verified Mantle CA roots, and clean `Merge("settled")` `vllm_dsv41` restoration):
- **First live causal weight-inheritance proof inside in-VRAM probe (`ep54`):** On identical matched steps, `G_next` (warm-started from `g2_c2`) fired the first live **`PROBE_PASS`** (`task_dm = +0.0655` vs `frozen_G0` `+0.0415`, `+58%` higher margin gain), achieved **`2.26×` lower training loss (`0.369` vs `0.832`)** with `0` antipattern inflations, cleared DEV slot preflight (`admitted=[9]` vs `frozen_admitted=[]`), and delivered **`5/5` net-positive held-out `EVAL` contrasts** (`vs_parent +1W:0L`, `vs_g0 +1W:0L`, `vs_frozen +1W:0L`, `vs_pl_shuf +2W:0L`, `vs_pl_wrong +2W:1L`, `2/36` vs `1/36` / `0/36`, `0/24` anchor losses).
- **100% decoupled Branch B validated live (`V3` + `S4`):** Meta-program evolution ran on `2/2` (`100%`) epochs (`ep53`: `47.7%` CA cache hit saving `753.6s`; `ep54`: **`85.7%` CA cache hit** saving `1,277.8s`, `0` tamper rejects).

Strict aggregate-receipt inspection (zero `VAL`/`EVAL` trajectory inspection per `AGENTS.md §3`) isolated **six breakthrough bottlenecks** standing directly between `ep54`'s `5/5` net-positive proof-of-signal and decisive `G2 → G3` + `M_3 → M_4` + `K_t → K_{t+1}` promotions:
1. **`M_3` Flat `0.95` Rewrite Loop & Trivial `0.95 -> 0.97` Epsilon Tweaks (`0W:0L` Ties):** Across both `ep53` (`5 vs 5`) and `ep54` (`3 vs 3`), `M_3` (undefeated `29/29`) remained locked in a flat linear repair loop without structured action branching or partial test-pass progress signals, while meta candidates wasted slots on trivial threshold tweaks (`0.95 -> 0.97`) instead of structural algorithm-synthesis strategies.
2. **Blocked Live Kernel Evolution (`_dry_check_kernel_evolution` `store-backend-mismatch`):** All 4 parallel Noble kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`) failed dry-check validation because `_dry_check_kernel_evolution` copied `rsi_noble_meta_kernels.json` into a scratch directory lacking an initialized CA store backend, triggering `store-backend-mismatch` before `K_t → K_{t+1}` could ever promote.
3. **`dev_preflight` `1,082.2s` Bottleneck Pushing `ep54` `DEV` to `7,305.8s`:** Sequential single-Spark `dev_slot_preflight` consumed `1,082.2s` and 4-pair probe+surgery added `597.7s`, pushing `ep54` cumulative DEV worker-seconds to `7,305.8s` (`+105.8s` / `+1.47%` over the `7,200s` cap; `HOLD`, no promotion claim affected).
4. **Near-Miss 2-Parent SVD Blend (`g1_c3` Missed `0.18` by `0.0009`) & Sparse Shadow Donor Descriptors:** In `ep54`, `slot 9` warm-started single-parent from `g2_c2` (`0.2274`) while 2nd-best parent `g1_c3` scored `0.1791` — missing the `0.18` blend threshold by `0.0009` — and historical `<= ep50` shadow donors lacked top-40 DEV lexical token centroids (`lexical_tokens`), under-activating 2-parent thin-QR SVD composition (`A + B -> AB`).
5. **Under-Powered Pure-Noble Frontier Funnel (`10` Verified / `6–7` Probed vs `12` Target) & Non-Branching Search:** `36` proposal attempts at `3072` max tokens yielded `10` verified Noble families (`6–7` probed after novelty audit), leaving only `1/3` new slots clearing DEV preflight in `ep54` (`p = 0.50 > 0.05` despite `5/5` net-positive contrasts), while `search-frontier` lacked symmetric `best_attempt` (`cases_passed`) tracking.
6. **Conservative `scale <= 1.0` Surgery Ceiling & `9`-Step Training Budget:** `ep54` showed zero antipattern inflation (`0` anti) and low KL (`0.0295`) after `8–9` steps, leaving non-poisoned directional extrapolation (`scale_1.25`) and `12`-step consolidation headroom untapped.

---

## 2. Six `100× RSI + Meta-RSI v5 (Breakthrough Edition)` Pillars (`RSI_100X_V5=1`)

All six pillars are strictly **DEV-side**, **causally symmetric** across `G_next` and `frozen_G0`, preserve `0` held-out leakage, and default strictly off (`RSI_100X_V5=0`):

### (B1) Closed-Loop Tree-Search Meta-RSI (`M_3 → M_4`)
- **7th AST-Sandboxed Hook (`select_next_repair_action`):** Extend the deterministic AST-sandboxed meta-program interface with a 7th optional hook `select_next_repair_action(task_prompt, attempts_history, budget_left)` supporting structured repair actions (`patch_last`, `patch_best`, `rewrite_from_spec`, `verify_and_fix_case`) and `anchor_idx` tree-branching over prior attempts — while remaining 100% backwards-compatible so baseline `M_3` executes bit-identically and retains its `~85.7%` Mantle CA cache hit rate.
- **Partial-Pass Progress Tracking (`cases_passed / cases_total`):** Surface deterministic per-attempt `cases_passed` and `cases_total` counts from the in-repo `noble-rust-to-nssa` verifier inside `attempts_history` so tree-search meta-programs can branch from the highest-progress ancestor (`patch_best` / `anchor_idx`) instead of blindly rewriting from the latest broken draft.
- **Structural Diversity Gate (`E_META_TRIVIAL_EPSILON_TWEAK`):** Reject degenerate meta proposals that only perturb numeric constants (e.g., `0.95 -> 0.97` epsilon tweaks) without structural AST change, enforcing real algorithmic diversity across candidates.
- **Wider Meta Tournament Budget:** Default Branch B (on **both** `run_train` and `early-stop` paths in `open_ended_meta_rsi_3spark_v5.ncl`) to `RSI_META_CANDIDATES=6` (`K=6`), `RSI_META_ATTEMPTS=10`, and `RSI_META_SCREEN_TASKS=6` (strictly excluding `screen_task_ids` from the disjoint `N=24` `ca://`-cached DEV gate).

### (B2) Kernel Evolution Bugfix (`K_t → K_{t+1}` Live Across All 4 Noble Kernels)
- Fix `_dry_check_kernel_evolution` `store-backend-mismatch` by initializing a clean empty scratch CA store backend before copying `rsi_noble_meta_kernels.json` and evaluating candidate mutations.
- Unlocks live verified evolution across all four parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`) on 100% of epochs (both `run_train` overlapped Branch B and `early-stop` decoupled Branch B).

### (B3) `7×` Faster Dual-Spark DEV Slot Preflight + Compute-Cap Margin (`DEV <= 7,200s`)
- **Dual-Spark DEV-Only `dev_slot_preflight`:** Parallelize strictly **DEV-only** `dev_slot_preflight` across Sparks 1 (`RSI_PARENT_ENDPOINT`) and 3 (`RSI_PEER_ENDPOINT`), cutting `dev_slot_preflight` wall-clock time from `1,082.2s` to `~150s` (`~7×` speedup) while keeping held-out `EVAL` strictly single-Spark **`B=1` with explicit prefix-cache reset** (`eval-epoch` held-out scoring untouched).
- **Exact `B=1` 3-Pair In-VRAM Probe:** Set `RSI_PROBE_MAX_PAIRS=3` and `RSI_PROBE_BATCH_SIZE=1` in Node 10 (`train-epoch`), honoring the empirical GB10 hardware finding (Vault Note 219: `B=1` is zero-drift and faster than `B=4` on 2k-token Nemotron-3.5 30B MoE) while trimming probe/surgery time.
- **Net Compute-Cap Headroom:** Pulls full training-epoch cumulative DEV worker-seconds from `7,305.8s` down to `~5,000–5,500s <= 7,200s` (`>= 1,700s` headroom below cap).

### (B4) Full-Density Shadow Donor Lexical Centroids + `RSI_SECOND_MIN_COS=0.15`
- Extend `ShadowDonorEntry` with `lexical_tokens` (top-40 DEV lexical tokens extracted strictly from historical DEV `sft_g_next_s*.jsonl` rows; zero `VAL`/`EVAL` paths or `winning_domains`) and re-seed `shadow_donor_pool.json` strictly from completed epochs `<= meta_epoch_050` (`--max-epoch 50 --check-spark2`).
- Lower `RSI_SECOND_MIN_COS` from `0.18` to **`0.15`** in Node 10 (`train-epoch`), directly closing the `0.0009` near-miss observed on `g1_c3` (`0.1791`) in `ep54` and activating real 2-parent exact thin-QR SVD blends (`A + B -> AB`) live for `G_next` (never for `frozen_G0` or `placebo_*`).

### (B5) High-Yield Pure-Noble `12 → 3` Funnel & Symmetric Best-So-Far Search
- **High-Yield Pure-Noble Proposal Funnel:** In Node 2 (`propose-frontier`), keep `RSI_MULTIDOMAIN=0`, raise `RSI_FRONTIER_ATTEMPTS` from `36` to **`48`**, raise `RSI_PROPOSE_MAX_TOKENS` from `3072` to **`4096`**, and reuse the persistent `ThreadSafeNobleVerifierPool` inside `propose-frontier` to maximize verified Noble families reaching the `12 → 3` Goldilocks triage funnel.
- **Symmetric Best-So-Far Search:** Upgrade `search-frontier` with `best_attempt` (`cases_passed`) tracking and `select_next_repair_action` hook support enabled **identically for BOTH `G_next` and `frozen_G0`** (strict causal symmetry).

### (B6) `scale_1.25` Non-Poisoned Extrapolation Surgery + `RSI_MIN_TRAIN_STEPS=12`
- **5-Candidate Antipattern-First In-VRAM Weight Surgery:** Extend `weight_surgery_margin_sweep` with `RSI_SURGERY_INCLUDE_EXTRAPOLATION=1` to evaluate 5 geometry candidates: `raw_trained`, `scale_0.75`, **`scale_1.25`**, `ortho_stack_b1.0`, and `svd_denoise_0.92`.
- **Strict Non-Poisoned Extrapolation Guard:** `scale_1.25` is strictly gated by `antipattern_inflations == 0` (antipattern-first `< 1s` early prune under `max_antipattern_logp_shift = 0.15`) PLUS the downstream `0`-anchor-loss Hard Ratchet on rolling Noble anchors.
- **12-Step Matched Consolidation & 7-Capability Daemon Handshake:** Default `RSI_MIN_TRAIN_STEPS=12` in Node 10 (`train-epoch`, matched symmetrically via `cap_steps_by_pos_only=True`), and require Spark 2 `nemotron-trainer-daemon` (`EOF_TR1` + `EOF_TR2` pre-check & wait loop in Node 0) to advertise all **7** capabilities in `ready.json`, adding **`"weight_surgery_extrapolation_125"`**.

---

## 3. Frozen Runtime Parameters (`RSI_100X_V5=1`)

| Parameter | Frozen Value (`v5`) | Notes / Scope |
|---|---|---|
| `RSI_100X_MODE` / `V2` / `V3` / `V4` / `V5` | `1` / `1` / `1` / `1` / `1` | `RSI_100X_V5=0` default-off preserves bit-identical `v4` |
| Workflow DAG | `workflows/open_ended_meta_rsi_3spark_v5.ncl` | Selected by `open_ended_meta_rsi_campaign.ncl` (`V5 > V4 > V3 > V2 > V1`) |
| `RSI_MULTIDOMAIN` | `0` | B5 pure-Noble proposal mode (zero discarded Python families) |
| `RSI_FRONTIER_ATTEMPTS` / `PROPOSE_MAX_TOKENS` | `48` / `4096` | B5 high-yield `12 → 3` Noble funnel + `ThreadSafeNobleVerifierPool` |
| `RSI_TARGET_NOBLE_VERIFIED` | `12` | `should_stop_propose_loop` stops strictly on verified Noble count `>= 12` |
| `RSI_GOLDILOCKS_PROBE_FAMILIES` / `PROBE_TASKS` | `12` / `2` | Full `12 → 3` DEV-only Goldilocks triage (`<= 24` probes) |
| `RSI_DEAD_FRONTIER_MIN_HITS` / `MIN_COMPILE_OK` | `1` / `2` | Post-triage dead-frontier gate (`hits >= 1` OR `compile_ok >= 2`) |
| `RSI_META_REPAIR_MIN_GEN` / `RSI_REUSE_S2_TURN0` | `3` / `1` | Symmetric `M_3+` tree-search + exact 5-tuple S2 Turn-0 reuse |
| `RSI_PEER_ENDPOINT` | `http://127.0.0.1:18103/v1` | Dual-Spark propose, triage, search, Branch B, and B3 DEV slot preflight |
| `RSI_MIN_FIX_ROWS_FOR_EVAL` | `2` | Pre-train minimum verified DEV `is_fix=True` rows |
| `RSI_MIN_TRAIN_STEPS` / `RSI_SKILL_REPLAY_MAX` | `12` / `4` | B6 matched optimizer steps (`cap_steps_by_pos_only=True`) |
| `RSI_SECOND_MIN_COS` | `0.15` | B4 activates 2-parent exact thin-QR SVD blends (`A + B -> AB`) |
| `RSI_SHADOW_DONOR_POOL` | `1` | B4 re-seeded `<= ep50` with top-40 DEV `lexical_tokens` (`--check-spark2`) |
| `RSI_LOGIT_MARGIN_PROBE_ENABLE` / `RSI_STRICT_WEAK_KILL` | `1` / `1` | Exact in-VRAM margin probe (`min_delta=0.02`, `max_anti=0.15`) |
| `RSI_PROBE_BATCH_SIZE` / `RSI_PROBE_MAX_PAIRS` | `1` / `3` | B3 exact zero-drift `B=1` 3-pair probe for DEV cap margin |
| `RSI_WEIGHT_SURGERY_SWEEP` / `INCLUDE_EXTRAPOLATION` | `1` / `1` | B6 5-way sweep (`raw_trained`, `scale_0.75`, `scale_1.25`, `ortho_stack_b1.0`, `svd_denoise_0.92`) |
| `RSI_META_CANDIDATES` / `ATTEMPTS` / `SCREEN` / `VAL` / `BUDGET` | `6` / `10` / `6` / `24` / `6` | B1 tree-search `M_3 → M_4` (`screen_task_ids` excluded from `N=24` CA gate) |
| `RSI_META_FAILURE_TARGETED` / `RSI_META_UNSOLVED_SCREEN` | `1` / `1` | 100%-epoch decoupled Branch B + B2 4-kernel live evolution |
| `RSI_OPEN_ENDED_MAX_TOKENS` | `8192` | Unified object/meta search & eval decode cap (`AGENTS.md §6.2(c)`) |
| `RSI_NOBLE_VERIFIER_POOL_WORKERS` | `8` | Persistent auto-respawning `ThreadSafeNobleVerifierPool` (propose + search) |
| `RSI_CONTRASTIVE_ORPO_LAMBDA` / `BETA` / `MIN_KL_BETA` | `0.15` / `0.20` / `0.04` | Fast 2-pass diff-masked ORPO (disabled on `placebo_shuffled`) |
| `RSI_LOCKBOX_COHORTS` | `4` | Blind single-use external Tier-3 lockbox on promotion |

---

## 4. Causal Symmetry & Data-Hygiene Invariants (`AGENTS.md §1, §3, §6.5`)

1. **Symmetric Tree-Search `M_t`, `best_attempt`, Optimizer & 5-Way Surgery Budget (`G_next` vs `frozen_G0`):** `G_next` and `frozen_G0` MUST receive identical `M_t` repair policy (`select_next_repair_action` + `best_attempt` `cases_passed` tracking under `RSI_META_REPAIR_MIN_GEN=3`), identical optimizer steps (`RSI_MIN_TRAIN_STEPS=12`, `cap_steps_by_pos_only=True`), identical `orpo_lambda`/`orpo_beta`/`kl_beta`/`orpo_diff_mask=True`, and identical 5-candidate antipattern-first `weight_surgery_margin_sweep` budget (`probe_batch_size=1`, `probe_max_pairs=3`, `include_extrapolation=True`) on each arm's own DEV `pos_rows`. The **sole causal difference** is multi-generation inheritance (`G_next` inherits `ChampionState_t` + read-only `<= ep50` Shadow DEV Donor warm-starts + 2-parent SVD blends + `n_replay <= 4` prior DEV skill rows; `frozen_G0` initializes strictly from `G0` with `empty_replay.jsonl` and zero shadow donors).
2. **Held-Out `EVAL` Bit-Exact Isolation (B3):** Dual-Spark parallelization applies **strictly** to DEV-only `dev_slot_preflight`. Held-out `EVAL` and rolling Noble anchors MUST remain strictly single-Spark `B=1` on Spark 1 with explicit prefix-cache reset (`retries = 0`, deterministic `argmax`).
3. **Untainted Negative Controls:** `placebo_shuffled` enforces `orpo_active=false`, `orpo_lambda=0.0`, zero shadow donors, and no weight-surgery selection (`logit_margin_probe = null`, `weight_surgery_sweep = null`). `placebo_wrong_route` routes strictly to a mismatched slot.
4. **Zero VAL/EVAL Leakage & Zero-Human-Edit Inheritance:** All `B1–B6` components (including `lexical_tokens` backfill, `select_next_repair_action` screening, and `dev_slot_preflight`) MUST fail closed on any `eval`, `val`, `lockbox`, `heldout`, or `anchor` path/split/task ID. `100%` of prior `normalized_parent` scenario identities (including `<= ep50` donor epochs and `ep51–ep54`) are excluded from `ep55+`. Promoted parents, kernels, and `epoch_start_meta_program.py` are hash-verified and reloaded in fresh processes with zero human edits between generations.

---

## 5. Mandatory `<= 90s` Pre-`ep55` Live Spark 2 Smoke Gate (`AGENTS.md §6.2`)

Before launching `meta_epoch_055` under `RSI_100X_V5=1`, all six checks MUST pass within `<= 90s` of live Spark 2 GPU smoke time:
1. **Spark 2 7-Capability Handshake:** Restart `nemotron-trainer-daemon` on Spark 2 and verify `ready.json` advertises all **7** required capabilities: `"logit_margin_probe_in_vram"`, `"weight_surgery_margin_sweep"`, `"batched_logit_margin_probe"`, `"antipattern_early_prune_surgery"`, **`"weight_surgery_extrapolation_125"`**, `"orpo_exact_2pass_fast"`, and `"orpo_diff_masked"`.
2. **5-Way Extrapolation Surgery & Latency Smoke (`<= 45s`):** Run exact `B=1`, `probe_max_pairs=3`, `include_extrapolation=True` 5-way surgery sweep (`raw_trained`, `scale_0.75`, `scale_1.25`, `ortho_stack_b1.0`, `svd_denoise_0.92`) on Spark 2 DEV smoke inputs, confirming `0` NaN/OOM, valid PEFT safetensors reload, finite spectral telemetry, and deterministic `< 1s` antipattern-first disqualification of `scale_1.25` whenever `antipattern_inflations > 0`.
3. **Placebo Isolation Smoke:** Confirm `placebo_shuffled` runs with `orpo_active=false`, `logit_margin_probe=null`, `weight_surgery_sweep=null`.
4. **Positive-Control, Unified-Cap & Diversity Smoke (`AGENTS.md §6.2`):** Verify live DEV positive controls pass `>= 80%` (`0` passes = `VOID_HARNESS_DEFECT`), exact red-team `E_*` error codes (including `E_META_TRIVIAL_EPSILON_TWEAK`) fire, raw-token-ID truncation is `<= 5%` on both think and answer channels, unified `8192` eval decode cap is unit-tested, and multi-candidate sweeps achieve `>= 90%` distinct raw outputs.
5. **B2 Kernel Dry-Check & B4 Shadow Donor Backfill Verification:** Verify `_dry_check_kernel_evolution` passes with zero `store-backend-mismatch` on an empty scratch CA store, and re-run `shadow_donor_pool.py seed --evidence-root data/evidence/open_ended_rsi_v58 --max-epoch 50 --check-spark2` confirming every admitted donor populates non-empty DEV-only top-40 `lexical_tokens` with `epoch <= 50`, `anchor_losses == 0`, `max_trunc_rate <= 0.05`, and verified Spark 2 safetensors.
6. **Node-0 Zero-GPU Shift-Left Contract Gate:** Confirm `lattice lint --strict workflows/open_ended_meta_rsi_3spark_v5.ncl` (`fatal=0, warnings=0`), `lattice sim --all-branches workflows/open_ended_meta_rsi_3spark_v5.ncl` (`5/5` scenarios, `8/8` branches, `0` deadlocks, plus `--fail-at search-frontier` / `--fail-at train-epoch` custody restoration), `mneme check docs/architecture.mneme --strict`, and `workflows/pre-commit.ncl` AST `NameError` gate all exit `0`.

---

## 6. Compute Caps, Promotion Rules & Stop / Rollback Rules (`AGENTS.md §1, §2, §6`)

- **Compute Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative 3-Spark worker-seconds per epoch (`0.0` existing-campaign `α` spent), with B3 dual-Spark DEV slot preflight + `RSI_PROBE_MAX_PAIRS=3` targeting `~5,000–5,500s` DEV on full training epochs (`>= 1,700s` safety margin).
- **Object-Level Promotion (`G2 → G3` `PROMOTE`):** Requires ALL `5/5` Berger IUT paired contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) with `wins > losses` and exact one-sided `p < 0.05` + `0` rolling Noble anchor losses + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`expected == {}`, 2nd replay refused) + zero net regression on base/chat/solo skills.
- **Meta-Level Promotion (`M_3 → M_4` `PROMOTE_META`):** Requires strictly positive paired gain on the disjoint `N=24` `ca://`-cached DEV hard-miss tournament (`screen_task_ids` excluded) per `meta_rsi_core.evaluate_meta_promotion_gate`: `meta_wins - meta_losses >= 2`, `meta_losses == 0`, exact one-sided `p <= 0.25`, `0` `E_META_TRIVIAL_EPSILON_TWEAK` bypasses, `0` cache tamper/leak violations, and `0` verifier regression.
- **Kernel-Level Promotion (`K_t → K_{t+1}`):** Requires passing `_dry_check_kernel_evolution` against the initialized scratch CA store, deterministic functional equivalence on all kernel unit tests, strictly lower cycle/cost metric, and `0` regression on downstream Noble execution.
- **Clean Early-Stop Paths (`STOP_DEV_DEAD_FRONTIER` / `STOP_DEV_NO_REPAIR_GAIN` / `STOP_DEV_POISONED_OR_WEAK`):** Skip downstream object-level stages cleanly, still execute decoupled Branch B (`M_3 → M_4` + 4 Noble kernels) on idle Sparks 1 & 3 (for pre-train stops) or preserve already-completed Branch B results (for post-train margin kill), write clean `HOLD` receipts, and unconditionally execute `Merge("settled")` `vllm_dsv41` restoration.
- **Hard Abort & Rollback (`RSI_100X_V5=0`):** Immediately abort `v5` and roll back to `RSI_100X_V4=1` on any Spark 2 NaN/OOM, `scale_1.25` antipattern inflation bypass, truncation rate `> 5%`, `mean_kl > 0.50`, `>= 1` rolling Noble anchor loss, `DEV > 7,200s` on a promotable candidate, `M_3` baseline CA-cache drift, or any leak-guard / causal-symmetry audit failure.

---

## 7. Stage-0 Adversarial Preregistration Review Checklist (`AGENTS.md §6.1`) — **`PASS`**

- [x] Independent adversarial review of all `B1–B6` code diffs, Lattice v5 DAG (`open_ended_meta_rsi_3spark_v5.ncl` + `open_ended_meta_rsi_campaign.ncl`), and this preregistration: initial review identified 4 blockers (`B1`: Turn-0 `cases_passed` local re-eval on legacy `.ca_meta_step_cache` `E_EVAL_*` hits; `B2`: symmetric Turn-0 `cases_passed` preservation across S2 triage cache hits; `B3`: fail-closed `MetaRsiError` containment on AI-authored `select_next_repair_action` + `cases_total==0` & 6-turn self-test fixtures; `B4`: `ThreadSafeNobleVerifierPool` wiring inside `verify_noble_proposal_with_compiler` + `cmd_propose_frontier`) and 5 warnings (`W1`: `MAX_META_AST_NODES=2400` / `MAX_META_SOURCE_BYTES=24576`; `W2`: strict `>` `best_idx` & prompt parity; `W3`: `budget_left` hint; `W4`: `sha256_all_verified` filter + `dev_preflight_parallel`/`dev_preflight_endpoints` receipt telemetry; `W5`: behavioral regression tests). All 4 blockers & 5 warnings fixed and independently re-audited **`PASS` (`0` blockers, `0` warnings)**.
- [x] Full offline unit-test suite pass (`122/122` tests passing across `v1–v5` + `test_agents_md_size_cap.py` in `9.47s`).
- [x] `lattice lint --strict` (`fatal=0, warnings=0`), `lattice sim --all-branches` (`5/5` scenarios, `8/8` branches, `0` deadlocks), `--fail-at` custody checks, and `mneme check docs/architecture.mneme --strict` (`ok`) PASS.
- [ ] `<= 90s` live Spark 2 7-capability + 5-way extrapolation surgery smoke gate (`AGENTS.md §6.2`) PASS + B4 `<= ep50` shadow donor backfill verified (runs immediately after commit, strictly before launching `meta_epoch_055`).
- [x] Preregistration & reviewed implementation committed and pushed to `origin/main` strictly prior to launching `meta_epoch_055`.

---

## Campaign Ledger Status (`AGENTS.md §2.8`) & Upstream Friction Audit

- **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `29/29` + `ep53–ep54` (`100× RSI v4`, `1ddbec73`, Vault Note 219 `755f7f2d`, `0/SUCCESS` in `3h 6m 15s`, `ep53 HOLD / STOP_DEV_NO_REPAIR_GAIN`, `ep54 HOLD / LOW_FRONTIER_SOLVE` with first live `PROBE_PASS` `+0.0655` vs `+0.0415`, `2.26×` lower loss `0.369` vs `0.832`, `5/5` net-positive held-out contrasts, `85.7%` Branch B CA cache hit rate, `0/360` rolling Noble anchor losses across 29 pure-Noble epochs, `6,871` Mantle CA roots, `vllm_dsv41` restored) | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
- `Upstream Friction: kiln-fleet CLI on aspen3: cannot read /var/lib/kiln-fleet/iroh-secret.key (Permission denied) -> local host permission gap`
