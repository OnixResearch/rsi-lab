# Stage-0 Preregistration: 100× RSI v4 (Shift-Left Edition) — Pure-Noble 12-Family Funnel, Pre-Search Dead-Frontier Gate, 100% Decoupled Meta-Evolution, Symmetric `M_3` Search & `5×` Batched In-VRAM Surgery (`meta_epoch_053+`)

- **Date:** 2026-12-31
- **Status:** **Stage-0 Adversarial Review `PASS`** (`3d3caf4b`: `0` blockers, `0` warnings remaining after resolving `B1–B3` and `W1–W5`; `114/114` tests + `0/0` strict lint + `100%` sim + `mneme check --strict` PASS) — Frozen on `main` strictly prior to any `meta_epoch_053` GPU spend (pending `<= 90s` live Spark 2 batched-surgery smoke gate per `AGENTS.md §6.2`).
- **Regime & Target Provenance (`AGENTS.md §1`):** `regime = "sleep_consolidation"` (`teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `retries = 0` at held-out `B=1` `EVAL`, `0.0` existing-campaign `α` spent). All training, triage, screening, and probe targets are strictly learner-continued, `DEV`-verified Noble Rust-to-NSSA trajectories verified by the deterministic in-repo `noble-rust-to-nssa` verifier (`0%` `VAL`/`EVAL`/`anchor`/`lockbox` overlap), paired with non-promotable causal controls (`frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`). Production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) remains strictly isolated.
- **Orchestration:** 100% Lattice-native 3-Spark overlapped DAG ([`workflows/open_ended_meta_rsi_3spark_v4.ncl`](../../workflows/open_ended_meta_rsi_3spark_v4.ncl), [`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)) plus diff-routed AST/compile shift-left pre-commit gate ([`workflows/pre-commit.ncl`](../../workflows/pre-commit.ncl)).
- **Activation Gate:** Strictly **default-off (`RSI_100X_V4=0`)** so `100× v3` (`RSI_100X_V3=1`) and `100× v2` (`RSI_100X_V2=1`) remain bit-reproducible; enabled prospectively starting at `meta_epoch_053` via `RSI_100X_V4=1` (building on `RSI_100X_MODE=1`, `RSI_100X_V2=1`, `RSI_100X_V3=1`).

---

## 1. Evidence Motivation (`ep51–ep52` Live Aggregate Telemetry Only; Zero VAL/EVAL Trajectory Inspection)

Our first live `100× RSI v3 (Shift-Left Edition)` campaign (`meta_epoch_051 → meta_epoch_052`, commit `04e650be`, Vault Note 218 `140054f6`) validated the v3 shift-left architecture end-to-end (`0/SUCCESS`, `0` crashes, `0.0%` truncation, `0/336` rolling Noble anchor losses across 27 pure-Noble epochs, `6,649` verified Mantle CA roots, clean `Merge("settled")` `vllm_dsv41` restoration):
- **Wall-clock speedup:** `57m 47s` combined (`3.30×` faster than `ep49–ep50` `100× v2` at `3h 10m 53s`; `5.89×` faster than `ep44–ep45` `v1` at `5h 40m 17s`).
- **Proposer reliability (`S3`):** `E_PROP_NO_RUST_BLOCK` dropped from `10` to `1–2` (`-80%` to `-90%`), lifting verified proposals to `14/24` (`58.3%`) in both epochs (`269.05s` / `349.17s`).
- **Zero wasted VAL GPU (`S1`):** Both `ep51` (`1` DEV fix) and `ep52` (`0` DEV fixes) fired `STOP_DEV_NO_REPAIR_GAIN` cleanly (`DEV = 1,335.5s / 1,319.3s <= 7,200s`, `VAL = 0.0s / 0.0s`).

Strict aggregate-receipt inspection (zero `VAL`/`EVAL` trajectory inspection per `AGENTS.md §3`) isolated **seven concrete throughput and signal bottlenecks** preventing `G2 → G3` and `M_3 → M_4` breakouts:
1. **Multidomain Starvation of `S2` Noble Triage (`5` Probed vs `12` Target):** `RSI_MULTIDOMAIN=1` stopped `propose-frontier` once total `compiler_verified == 14` (`6` Noble + `8` Python in `ep51`; `7` Noble + `7` Python in `ep52`), after which `expand-router` discarded all Python families (`python_families_expanded: 0`), starving `S2` Goldilocks triage to only `5` Noble families.
2. **`~15 min` Dead-Frontier Search Burn (`ep52`):** `S2` triage already diagnosed `0` Goldilocks hits (`3/5` families `0/2` compile-ok) in `36.79s`, yet `search-frontier` still spent `933.3s` discovering `0` fixes.
3. **Branch B Starvation on Object-Level Early Stops:** Because Branch B (`M_3 → M_4` meta-program evolution + 4 Noble kernels) ran only inside `search-repair-gate`'s `run_train` branch, `ep51–ep52` skipped `100%` of `S4` failure-targeted meta-evolution on `STOP_DEV_NO_REPAIR_GAIN`.
4. **Dormant `M_3` During `search-frontier` & Redundant Turn-0 Probes:** Default `RSI_META_REPAIR_MIN_GEN=4` kept undefeated Gen-3 meta-program `M_3` (`27/27`) inactive during DEV search; `search-frontier` re-ran greedy Turn-0 calls already computed in `S2`; and single-endpoint fallbacks risked underutilizing Spark 3 when `RSI_PEER_ENDPOINT` was unset.
5. **Unbatched Spark 2 In-VRAM Probe & Surgery (`200.8s`):** Live Spark 2 smoke (`smoke_v3_1798698783`) confirmed finite 4-way surgery (`raw_trained`, `scale_0.75`, `ortho_stack_b1.0`, `svd_denoise_0.92`), but unbatched `B=1` forward passes took `200.8s` (`160.3s` sweep = `~40s`/candidate), exceeding the `< 20s` budget target.
6. **Cold Shadow DEV Donor Pool (`0` Seeded Donors):** Prior `<= ep50` `HOLD` specialists with strong causal DEV signal were never backfilled into `shadow_donor_pool.json`, leaving compositional 2-parent SVD warm-starts idle.
7. **Missing Static `NameError` Check in Pre-Commit:** `workflows/pre-commit.ncl`'s `check_nemotron_py` ran `compile()` syntax checks only, unable to catch undefined-symbol `NameError` defects before GPU dispatch.

---

## 2. Seven `100× RSI v4 (Shift-Left Edition)` Upgrades (`RSI_100X_V4=1`)

All seven upgrades shift failure detection, Noble frontier density, meta-RSI continuity, and Spark 2 surgery throughput strictly **left** (earlier in the pipeline, strictly on `DEV` data, with zero held-out leakage):

### (V1) Pure-Noble `12`-Family Funnel (`RSI_MULTIDOMAIN=0`, `RSI_TARGET_NOBLE_VERIFIED=12`)
- Disable discarded Python family generation on pure-Noble epochs (`RSI_MULTIDOMAIN=0` under `RSI_100X_V4=1`) and target `RSI_TARGET_NOBLE_VERIFIED=12` verified Noble families.
- Update `should_stop_propose_loop` (`tools/nemotron-rsi/open_ended_rsi_stage.py`) so proposal batching stops strictly on verified **Noble** family count (`>= target_noble_verified`) rather than total multidomain count, feeding `S2` triage all `12` Noble families (`2.4×` wider Goldilocks funnel).

### (V2) Shift-Left `post-triage-goldilocks-gate` Before `search-frontier` (`open_ended_meta_rsi_3spark_v4.ncl`)
- Insert a typed Lattice `Condition` gate (`post-triage-goldilocks-gate`) strictly **after** `expand-router-and-goldilocks` and **before** `search-frontier`:
  - `run_search` (`eq:RUN_SEARCH`): proceeds to `search-frontier` iff `goldilocks_hits_count >= 1` OR `total_compile_ok >= 2` (from `frontier_split_summary.json`).
  - `dead_frontier` (`ne:RUN_SEARCH`): short-circuits around `search-frontier`, `lint-noble-sft`, `train-epoch`, `eval-epoch`, and lockbox with reason `STOP_DEV_DEAD_FRONTIER` (saving `~15 min` of dead DEV search GPU), while still routing cleanly into **V3** Branch B (`M_3 → M_4` + 4 Noble kernels) before `finalize-epoch` and unconditional `Merge("settled")` `vllm_dsv41` restoration.

### (V3) 100% Decoupled Branch B (`M_3 → M_4` + 4 Noble Kernels on Every Epoch)
- Decouple Branch B (`propose-meta-program` + 4 parallel Noble kernels `skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc` -> `join-meta-parallel` -> `commit-kernels-and-gate-meta`) from object-level `run_train`:
  - On **`run_train`**: Branch B executes in full 3-Spark hardware overlap alongside Spark 2 `lint-noble-sft` -> `train-epoch` (preserving v2/v3 `95%` overlap), converging at `join-train-and-meta`.
  - On **`stop_dev`** (`STOP_DEV_NO_REPAIR_GAIN`) OR **`dead_frontier`** (`STOP_DEV_DEAD_FRONTIER`): idle Sparks 1 & 3 immediately execute Branch B (`M_3 → M_4` failure-targeted meta-tournament + 4 Noble kernels) before converging cleanly into `finalize-epoch` -> `Merge("settled")` -> `restore-3spark-vllm-dsv41`.
- Guarantees **100%** of epochs advance `M_t → M_{t+1}` and Noble kernel evolution regardless of object-level frontier difficulty.

### (V4) Symmetric `M_3` Search Activation, Causally-Safe `S2` Turn-0 Reuse & Dual-Spark Endpoint Fallback
- **Symmetric `M_3` Activation (`RSI_META_REPAIR_MIN_GEN=3`):** Activate promoted Gen-3 meta-program `M_3` during `search-frontier` identically for **BOTH** `G_next` and `frozen_G0` (preserving exact causal symmetry; zero asymmetric prompt or repair advantage).
- **Causally-Safe `S2` Turn-0 Reuse (`RSI_REUSE_S2_TURN0=1`):** Permit `search-frontier` to reuse deterministic greedy Turn-0 outputs already computed during `S2` Goldilocks triage **strictly conditioned** on an exact 5-tuple match `(task_id, model_name, prompt_sha256, seed, temperature == 0.0)`. Any mismatch (including adapter swap, different prompt hash, or `temperature != 0.0`) forces a fresh live inference call.
- **Guaranteed Dual-Spark Endpoint Resolution:** Resolve Spark 3 cleanly via `RSI_PEER_ENDPOINT` (auto-falling back to `http://127.0.0.1:18103/v1` whenever `RSI_PEER_HOST` is set and `RSI_PEER_ENDPOINT` is empty) across propose, triage, search, and Branch B stages.

### (V5) `~5×` Faster Spark 2 Batched In-VRAM Probe & Antipattern-First Weight-Surgery Sweep
- **Batched Logit-Margin Scoring (`_seq_logprobs_batch`):** Replace unbatched `B=1` passes inside `tools/nemotron-rsi/routed_skill_trainer.py` with strictly right-padded batched forward passes (`RSI_PROBE_BATCH_SIZE=4`, `probe_max_pairs=4`, preserving causal Nemotron-3.5 Mamba-2 Conv1d/SSM and RoPE positions), maintaining numerical equivalence within bf16 tolerance (`<= 1e-2` max logp diff vs `B=1`) and targeting `<= 40s` total 4-way surgery sweep (`~5×` faster than `200.8s`).
- **Antipattern-First Early-Prune Surgery:** Evaluate short static antipattern pairs **first** for each geometry candidate (`raw_trained`, `scale_0.75`, `ortho_stack_b1.0`, `svd_denoise_0.92`); any poisoned candidate (`antipattern_inflations > 0` under `max_antipattern_logp_shift = 0.15`) is disqualified in `< 1s` before scoring long task pairs.
- **Daemon Capability Handshake:** Spark 2 `nemotron-trainer-daemon` MUST advertise `"batched_logit_margin_probe"` and `"antipattern_early_prune_surgery"` (alongside all four v3 capabilities) in `ready.json`; `boot-3spark-nemotron-fleet` auto-syncs and restarts stale containers if any capability is missing.

### (V6) Historical Read-Only Shadow DEV Skill Donor Pool Backfill (`<= ep50`)
- Populate `shadow_donor_pool.json` once prior to `meta_epoch_053` via `python3 tools/nemotron-rsi/shadow_donor_pool.py seed --evidence-root data/evidence/open_ended_rsi_v58 --max-epoch 50 --check-spark2`:
  - **Strict Historical Boundary:** Scans strictly already-completed epochs `<= meta_epoch_050` (whose `normalized_parent` scenarios are 100% excluded from `ep53+`).
  - **Strict Aggregate Safety Admission Gates:** `anchor_losses == 0`, `max_trunc_rate <= 0.05`, `vs_parent_wins > vs_parent_losses`, `vs_parent_p1 < 0.10`, and verified remote Spark 2 `adapter_model.safetensors` existence.
  - **DEV-Only Descriptors & Hard-Ratchet Separation:** Extracts lexical centroids and Noble AST operator signatures strictly from historical DEV `sft_g_next_s*.jsonl` rows (zero `VAL`/`EVAL` paths or `winning_domains`). Remains strictly separate from Hard-Ratchet `G2 → G3` `ChampionState`.

### (V7) Shift-Left AST Undefined-Name (`NameError`) + `compile()` Gate in `workflows/pre-commit.ncl`
- Upgrade `check_nemotron_py` in [`workflows/pre-commit.ncl`](../../workflows/pre-commit.ncl) to run a deterministic Python AST scope analyzer over staged `tools/nemotron-rsi/*.py` blobs alongside `compile()`, failing closed at commit time on any unresolved variable/symbol (`NameError`) before code can ever reach Spark GPUs.

---

## 3. Frozen Runtime Parameters (`RSI_100X_V4=1`)

| Parameter | Frozen Value (`v4`) | Notes / Scope |
|---|---|---|
| `RSI_100X_MODE` / `V2` / `V3` / `V4` | `1` / `1` / `1` / `1` | `RSI_100X_V4=0` default-off preserves bit-identical `v3` |
| Workflow DAG | `workflows/open_ended_meta_rsi_3spark_v4.ncl` | Selected by `open_ended_meta_rsi_campaign.ncl` when `RSI_100X_V4=1` |
| `RSI_MULTIDOMAIN` | `0` | V1 pure-Noble proposal mode (zero discarded Python families) |
| `RSI_TARGET_NOBLE_VERIFIED` | `12` | V1 `should_stop_propose_loop` stops on Noble count `>= 12` |
| `RSI_GOLDILOCKS_PROBE_FAMILIES` / `PROBE_TASKS` | `12` / `2` | S2 + V1 full `12 → 3` DEV-only triage (`<= 24` probes) |
| `RSI_DEAD_FRONTIER_MIN_HITS` / `MIN_COMPILE_OK` | `1` / `2` | V2 `post-triage-goldilocks-gate` (`hits >= 1` OR `compile_ok >= 2`) |
| `RSI_META_REPAIR_MIN_GEN` | `3` | V4 symmetric `M_3` activation for BOTH `G_next` & `frozen_G0` |
| `RSI_REUSE_S2_TURN0` | `1` | V4 exact `(task_id, model_name, prompt_sha256, seed, temp==0.0)` reuse |
| `RSI_PEER_ENDPOINT` | `http://127.0.0.1:18103/v1` | V4 guaranteed dual-Spark fallback whenever `RSI_PEER_HOST` is set |
| `RSI_MIN_FIX_ROWS_FOR_EVAL` | `2` | S1 pre-train/pre-eval minimum verified DEV `is_fix=True` rows |
| `RSI_LOGIT_MARGIN_PROBE_ENABLE` / `RSI_STRICT_WEAK_KILL` | `1` / `1` | S1/V5 batched in-VRAM probe (`min_delta=0.02`, `max_anti=0.15`) |
| `RSI_PROBE_BATCH_SIZE` / `RSI_PROBE_MAX_PAIRS` | `4` / `4` | V5 padded `_seq_logprobs_batch` + antipattern-first early prune |
| `RSI_WEIGHT_SURGERY_SWEEP` | `1` | V5 4-way sweep (`raw_trained`, `scale_0.75`, `ortho_stack_b1.0`, `svd_denoise_0.92`) |
| `RSI_SHADOW_DONOR_POOL` | `1` | V6 backfilled from `<= ep50` (`--max-epoch 50 --check-spark2`) |
| `RSI_PROPOSE_MAX_TOKENS` / `RSI_OPEN_ENDED_MAX_TOKENS` | `3072` / `8192` | Unified object/meta search & eval cap (`AGENTS.md §6.2(c)`) |
| `RSI_NOBLE_VERIFIER_POOL_WORKERS` | `8` | Persistent auto-respawning `ThreadSafeNobleVerifierPool` |
| `RSI_META_FAILURE_TARGETED` / `RSI_META_UNSOLVED_SCREEN` | `1` / `1` | V3/S4 100%-epoch decoupled `M_3 → M_4` on disjoint `N=24` |
| `RSI_META_CANDIDATES` / `ATTEMPTS` / `SCREEN` / `VAL` / `BUDGET` | `4` / `6` / `4` / `24` / `6` | `screen_task_ids` excluded from `N=24` `ca://`-cached DEV gate |
| `RSI_MIN_TRAIN_STEPS` / `RSI_SKILL_REPLAY_MAX` | `9` / `4` | Exact matched steps (`cap_steps_by_pos_only=True`) |
| `RSI_FRONTIER_ATTEMPTS` / `PROPOSE_BATCH` / `SEARCH_WORKERS` | `36` / `12` / `12` | Dual-Spark concurrency across Sparks 1 & 3 |
| `RSI_CONTRASTIVE_ORPO_LAMBDA` / `BETA` / `MIN_KL_BETA` | `0.15` / `0.20` / `0.04` | Fast 2-pass diff-masked ORPO (disabled on `placebo_shuffled`) |
| `RSI_LOCKBOX_COHORTS` | `4` | Blind single-use external Tier-3 lockbox on promotion |

---

## 4. Causal Symmetry & Data-Hygiene Invariants (`AGENTS.md §1, §3, §6.5`)

1. **Symmetric `M_3`, Optimizer & Surgery Budget (`G_next` vs `frozen_G0`):** `G_next` and `frozen_G0` MUST receive identical `M_3` repair policy (`RSI_META_REPAIR_MIN_GEN=3`), identical optimizer steps (`cap_steps_by_pos_only=True`), identical `orpo_lambda`/`orpo_beta`/`kl_beta`/`orpo_diff_mask=True`, and identical `<= 4`-candidate batched antipattern-first `weight_surgery_margin_sweep` budget (`batch_size=4`, `probe_max_pairs=4`) on each arm's own DEV `pos_rows`. The **sole causal difference** is multi-generation inheritance (`G_next` inherits `ChampionState_t` + read-only `<= ep50` Shadow DEV Donor warm-starts + `n_replay <= 4` prior DEV skill rows; `frozen_G0` initializes strictly from `G0` with `empty_replay.jsonl` and zero shadow donors).
2. **Causally-Safe `S2` Turn-0 Cache Key:** Reuse is permitted **only** when `(task_id, model_name, prompt_sha256, seed, temperature == 0.0)` matches bit-for-bit; `frozen_G0` never reuses an adapter-bound `G_parent` completion (distinct `model_name`).
3. **Untainted Negative Controls:** `placebo_shuffled` enforces `orpo_active=false`, `orpo_lambda=0.0`, zero shadow donors, and no weight-surgery selection (`logit_margin_probe = null`, `weight_surgery_sweep = null`). `placebo_wrong_route` routes strictly to a mismatched slot.
4. **Zero VAL/EVAL Leakage & Zero-Human-Edit Inheritance:** V1–V6 components MUST fail closed on any `eval`, `val`, `lockbox`, `heldout`, or `anchor` path/split/task ID. `100%` of prior `normalized_parent` scenario identities (including all `<= ep50` donor epochs and `ep51–ep52`) are excluded from `ep53+`. Promoted parents and `epoch_start_meta_program.py` are hash-verified and reloaded in fresh processes with zero human edits between generations.

---

## 5. Mandatory `<= 90s` Pre-`ep53` Live Spark 2 Batched-Surgery Smoke Gate (`AGENTS.md §6.2`)

Before launching `meta_epoch_053` under `RSI_100X_V4=1`, all six checks MUST pass within `<= 90s` of live Spark 2 GPU smoke time:
1. **Spark 2 Capability Handshake:** Restart `nemotron-trainer-daemon` on Spark 2 and verify `ready.json` advertises all six capabilities: `"orpo_exact_2pass_fast"`, `"orpo_diff_masked"`, `"logit_margin_probe_in_vram"`, `"weight_surgery_margin_sweep"`, **`"batched_logit_margin_probe"`**, and **`"antipattern_early_prune_surgery"`**.
2. **Batched Logit-Margin Parity & Latency Smoke (`<= 45s`):** Run batched `batch_size=4`, `probe_max_pairs=4` probe + 4-way weight-surgery sweep on Spark 2 DEV smoke inputs, confirming `<= 45s` total sweep runtime (`~5×` faster than `200.8s`), `0` NaN/OOM, bf16 logp parity vs unbatched `B=1`, finite spectral metrics (`orth_fraction`, `rank_energy_retained`, `dw_cosine`), valid PEFT safetensors reload, and deterministic `< 1s` antipattern-first early prune on a red-team poisoned candidate.
3. **Placebo Isolation Smoke:** Confirm `placebo_shuffled` runs with `orpo_active=false`, `logit_margin_probe=null`, `weight_surgery_sweep=null`.
4. **Positive-Control, Unified-Cap & Diversity Smoke (`AGENTS.md §6.2`):** Verify live DEV positive controls pass `>= 80%` (`0` passes = `VOID_HARNESS_DEFECT`), exact red-team `E_*` error codes fire, raw-token-ID truncation is `<= 5%` on both think and answer channels, unified `8192` eval decode cap is unit-tested, and multi-candidate sweeps achieve `>= 90%` distinct raw outputs.
5. **Shadow Donor Backfill Verification (`V6`):** Run `shadow_donor_pool.py seed --evidence-root data/evidence/open_ended_rsi_v58 --max-epoch 50 --check-spark2` and confirm every admitted donor satisfies `epoch <= 50`, `anchor_losses == 0`, `max_trunc_rate <= 0.05`, `vs_parent_wins > vs_parent_losses`, `vs_parent_p1 < 0.10`, verified Spark 2 safetensors, and strictly DEV `sft_g_next_s*.jsonl` descriptors.
6. **Node-0 Zero-GPU Shift-Left Contract Gate (`V2/V3/V7`):** Confirm `lattice lint --strict workflows/open_ended_meta_rsi_3spark_v4.ncl`, `lattice sim --all-branches workflows/open_ended_meta_rsi_3spark_v4.ncl` (exercising `run_train`, `stop_dev`, `dead_frontier`, `kill_eval`, and unconditional `Merge("settled")` restoration), `mneme check docs/architecture.mneme --strict`, and `workflows/pre-commit.ncl` AST `NameError` + `compile()` gate all exit `0`.

---

## 6. Compute Caps, Promotion Rules & Stop / Rollback Rules (`AGENTS.md §1, §2, §6`)

- **Compute Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative 3-Spark worker-seconds per epoch (`0.0` existing-campaign `α` spent), explicitly accounting for V1 proposal, S2 triage, V3 Branch B, and V5 batched surgery inside `dev_gpu_secs_total`.
- **Object-Level Promotion (`G2 → G3` `PROMOTE`):** Requires ALL `5/5` Berger IUT paired contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) with `wins > losses` and exact one-sided `p < 0.05` + `0` rolling Noble anchor losses + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`expected == {}`, 2nd replay refused) + zero net regression on base/chat/solo skills.
- **Meta-Level Promotion (`M_3 → M_4` `PROMOTE_META`):** Requires strictly positive paired gain on the disjoint `N=24` `ca://`-cached DEV hard-miss tournament (`screen_task_ids` excluded) per `meta_rsi_core.evaluate_meta_promotion_gate`: `meta_wins - meta_losses >= 2`, `meta_losses == 0`, exact one-sided `p <= 0.25`, `0` cache tamper/leak violations, and `0` verifier regression.
- **Clean Early-Stop Paths (`STOP_DEV_DEAD_FRONTIER` / `STOP_DEV_NO_REPAIR_GAIN` / `STOP_DEV_POISONED_OR_WEAK`):** Skip downstream object-level stages cleanly, still execute V3 Branch B on idle Sparks 1 & 3 (for pre-train stops) or preserve already-completed Branch B results (for post-train margin kill), write clean `HOLD` receipts, and unconditionally execute `Merge("settled")` `vllm_dsv41` restoration.
- **Hard Abort & Rollback (`RSI_100X_V4=0`):** Immediately abort `v4` and roll back to `RSI_100X_V3=1` on any Spark 2 NaN/OOM, batched-vs-unbatched logp drift `> 0.05`, truncation rate `> 5%`, `mean_kl > 0.50`, `>= 1` rolling Noble anchor loss, `S2` Turn-0 reuse key mismatch, or any leak-guard / causal-symmetry audit failure.

---

## 7. Stage-0 Independent Adversarial Review Resolution (`AGENTS.md §6.1` — All 3 Blockers & 5 Warnings Resolved)

An independent Stage-0 adversarial reviewer (`3d3caf4b`) audited the full `v4` diff and preregistration prior to GPU spend and raised 3 blockers (`B1–B3`) and 5 warnings (`W1–W5`), all resolved and regression-tested before commit:
- **B1 (`open_ended_rsi_stage.py`):** Passed `use_meta=_mode_100x_v4_s` to `_search_arm("frozen_g0", ...)` so promoted `M_3` (`RSI_META_REPAIR_MIN_GEN=3`) runs symmetrically on BOTH `G_next` and `frozen_G0` under `RSI_100X_V4=1` while preserving exact `RSI_100X_V4=0` parity.
- **B2 (`open_ended_rsi_stage.py`):** Removed duplicate `frontier_split_summary.json` `goldilocks_prefilter.elapsed_secs` addition in `cmd_finalize_epoch` so `dev_gpu_secs_total` single-counts S2 triage accurately across both normal and `STOP_DEV_DEAD_FRONTIER` runs.
- **B3 (`open_ended_rsi_stage.py`):** Returned `reused_t0: bool` from `_solve_one` and summed deterministically on the main thread after `pool.map`, eliminating the unsynchronized nonlocal counter increment inside `ThreadPoolExecutor`.
- **W1–W5:** Updated `resolve_proposal_max_tokens` in `shift_left_verifier.py` to honor standalone `RSI_100X_V4=1`; passed `default_legacy=target_verified` to `resolve_target_noble_verified`; unlinked stale `triage_turn0_cache.json` before S2 triage; set `raw_trained_delta_margin=None` + logged `raw_trained_pair_count` when early-pruned and defaulted omitted `probe_batch_size` to `1` in `routed_skill_trainer.py`; aligned preregistration filename (`frontier_split_summary.json`), strictly `right-padded` Mamba-2 wording, and `--evidence-root` CLI flag.

---

## Campaign Ledger Status (`AGENTS.md §2.8`) & Upstream Friction Audit

- **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `27/27` + `ep51–ep52` (`100× RSI v3`, `04e650be`, Vault Note 218 `140054f6`, `0/SUCCESS` in `57m 47s`, `DEV = 1,335.5s / 1,319.3s`, `VAL = 0.0s / 0.0s`, `0/336` anchor losses across 27 pure-Noble epochs, `6,649` Mantle CA roots, `vllm_dsv41` restored) | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
- `Upstream Friction: kiln-fleet CLI on aspen3: cannot read /var/lib/kiln-fleet/iroh-secret.key (Permission denied) -> local host permission gap`
