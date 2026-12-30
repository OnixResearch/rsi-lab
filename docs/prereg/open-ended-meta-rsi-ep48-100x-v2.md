# Stage-0 Preregistration: 100× RSI v2 — Compounding Inheritance, `N=24` Cached Meta-Breakout & Overlapped 3-Spark Lattice DAG (`meta_epoch_048+`)

- **Date:** 2026-12-30
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, strictly `DEV`-only trajectories) + 100% Lattice-native overlapped 3-Spark execution ([`workflows/open_ended_meta_rsi_3spark_v2.ncl`](../../workflows/open_ended_meta_rsi_3spark_v2.ncl) and [`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)).
- **Activation Gate:** Strictly **default-off (`RSI_100X_V2=0`)** so live `meta_epoch_046 → meta_epoch_047` remains 100% bit-reproducible and undisturbed; enabled prospectively starting at `meta_epoch_048` via `RSI_100X_V2=1`.

## Evidence Motivation (`ep03–ep47` Aggregate Telemetry Only; Zero VAL/EVAL Trajectory Inspection)

Across `34` evaluated epochs (`meta_epoch_003..046`):
1. `G_next` crushes `G_parent` (`+77W:16L`) and `placebo_shuffled`, yet trails symmetric `frozen_G0` (`+27W:46L`) with `0` `G2 → G3` promotions because:
   - `2/3` of EVAL tasks (`24/36`) routinely fall on unadmitted slots (`0W:0L` dilution) when `expand-router-and-split` blindly selects `3` families without probing DEV Goldilocks solvability.
   - `SVD blends fired: 0` across all `34` epochs (`second_min_cos=0.25` never triggered against sparse lexical centroids of 5 old `v58` adapters), and `n_replay = 0` discarded all prior-epoch DEV skill accumulation.
   - 2-pass ORPO doubled training step time (`52s → 92–147s/step`) due to a redundant `no_grad` forward pass on `rejected` and diluted its margin across boilerplate tokens (`mean_orpo_loss = 0.6928 ≈ ln(2)`).
2. `M_3` remained undefeated `25/25` (`HOLD_META`) while `meta_propose + meta_eval` consumed `~2,000–3,350s` per epoch on `N=8` random uncached tasks (`0%` `ca_step_cache` hit rate in `ep46–ep47`, single-Spark proposal).
3. ~`60%` of 3-Spark silicon sat idle because Spark 2 training (`38–52m`) ran sequentially while Sparks 1 & 3 idled at `0%` GPU, and `search-frontier` hardcoded `max_workers=4` despite `32` concurrent vLLM slots (`16 × 2`).

## Four-Pillar `100× v2` Upgrade Specification (`RSI_100X_V2=1`)

1. **Pillar 1A — DEV-Only Goldilocks Turn-0 Pre-Filter (`RSI_GOLDILOCKS_PREFILTER=1`):**
   - Inside `expand-router-and-split`, expand up to `6` novel Noble families (strictly `DEV`-only probe variants, *before* emitting `frontier_eval.jsonl`) and run a fast dual-Spark Turn-0 greedy probe (`4` DEV tasks/family, `max_workers=12`) to select the top `3` families inside the Goldilocks difficulty band (`0 < turn0_hits < 4`, tie-broken by partial solvability & domain diversity).
   - **Zero VAL/EVAL leakage:** Probes touch strictly DEV variants; `frontier_eval.jsonl` and `frontier_anchor_next.jsonl` are written strictly from disjoint unseen parameter pairs `(P_A, P_B)` after family selection.
2. **Pillar 1B — Structural AST/Operator-Signature Compositional SVD Warm-Start + Cross-Epoch DEV Skill Replay (`RSI_AST_WARMSTART_SIM=1`, `RSI_SKILL_REPLAY=1`):**
   - Blend router lexical cosine (`0.60`) with Noble structural operator-signature Jaccard (`0.40`, pure-FCIS regex/AST idiom extractor in `compositional_skill_lib.py`) and calibrate `second_min_cos=0.18` so compositional Tier-3 clusters trigger exact thin-QR + `2r×2r` SVD 2-parent LoRA warm-starts (`A + B → AB`).
   - Curate up to `4` strictly **DEV-only prior-epoch verified skill rows** (`epoch_index < current_epoch`, zero current-family/EVAL/VAL/lockbox overlap, fail-closed path/split guards) into `G_next`'s `replay_jsonl` (`n_replay <= 4`) while enforcing **exact matched total training steps** (`eff_steps`, `grad_accum`, `orpo_lambda`, `orpo_beta`, `kl_beta`) between `G_next` and `frozen_G0` (`frozen_G0` keeps `empty_replay.jsonl` by definition of the frozen-`G0` causal inheritance control in `AGENTS.md §6.5`).
3. **Pillar 1C — Exact 2-Pass Fast LoRA-Grad-Buffer ORPO + Diff-Masked Multi-Turn Contrastive Margin (`RSI_DIFF_MASKED_ORPO=1`):**
   - Eliminate the redundant 3rd `no_grad` forward pass in `routed_skill_trainer.py` by computing `rejected` once (`fwd+bwd` into a `6.8 MB` LoRA-only gradient buffer), freeing the graph (`1×` peak VRAM), then computing `chosen` once (`fwd+bwd` with exact `sig_neg` scalar) and accumulating `+(c / len(mb)) * saved_rej_grad` onto LoRA `.grad` (**bit-identical gradient to joint autograd, ~33% faster per ORPO step**).
   - Record all intermediate failed repair attempts on DEV `is_fix=True` rows and select the highest-priority semantic failure (`contrastive_pair_miner.py`: `E_EVAL_WRONG_RETURN > E_STATIC_CT_BRANCH > E_STATIC_BOUNDS`) as `orpo_rejected`, weighting ORPO chosen/rejected logprobs with `repair_diff_distill.compute_token_diff_weights` (`orpo_diff_mask=True`, symmetric on `G_next` and `frozen_G0`, disabled on `placebo_shuffled`).
   - Advertise `"orpo_exact_2pass_fast"` and `"orpo_diff_masked"` in Spark 2 `ready.json` `trainer_capabilities`.
4. **Pillar 2 & 3 — `N=24` `ca://`-Cached DEV Hard-Miss Meta-Bench + Dual-Spark Concurrency + Overlapped 3-Spark Lattice DAG (`RSI_META_HARD_MISS_BENCH=1`, `workflows/open_ended_meta_rsi_3spark_v2.ncl`):**
   - Wire `meta_tournament_bench.curate_dev_hard_miss_bench` (`N=24` deduplicated historical DEV-only Noble tasks, fail-closed refusing any `eval`/`val`/`lockbox`/`anchor` path or split) into `eval-and-gate-meta`, converting `0%` `VerifiedCaStepCache` hits into **`~100%` `M_parent` cache hits** from the 2nd epoch onward while tripling `M_3 → M_4` statistical power (`N=8 → N=24`).
   - Parallelize `propose-meta-mutation` generation + candidate screening across both Sparks (`18101` + `18103`), raise `propose-frontier` `batch_size` (`6 → 12`) and `search-frontier` `max_workers` (`4 → 12`) under `RSI_100X_V2=1`.
   - Author typed Lattice DAG [`workflows/open_ended_meta_rsi_3spark_v2.ncl`](../../workflows/open_ended_meta_rsi_3spark_v2.ncl) that runs **Spark 2 `train-epoch` in parallel with Sparks 1 & 3 `meta_propose + 4 kernels + meta_eval`**, joining via `Merge("all")` strictly *before* `eval-epoch` (zero vLLM batch contention during held-out B=1 eval, unconditional `Merge("settled")` 3-Spark `vllm_dsv41` custody restore).

## Frozen Runtime Parameters, Mandatory Pre-`ep48` Smoke Gate & Stop Rules (`AGENTS.md §1, §6.2`)

- **Params (`RSI_100X_V2=1`):** `RSI_100X_MODE=1`, `RSI_100X_V2=1`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_GOLDILOCKS_PROBE_FAMILIES=6`, `RSI_GOLDILOCKS_PROBE_TASKS=4`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_PROPOSE_BATCH_SIZE=12`, `RSI_SEARCH_WORKERS=12`, `RSI_META_CANDIDATES=4`, `RSI_META_ATTEMPTS=6`, `RSI_META_SCREEN_TASKS=4`, `RSI_META_VAL_TASKS=24`, `RSI_META_BUDGET_CALLS=6`, `RSI_WARMSTART_MIN_COS=0.20`, `RSI_SECOND_MIN_COS=0.18`, `RSI_CONTRASTIVE_ORPO_LAMBDA=0.15`, `RSI_CONTRASTIVE_ORPO_BETA=0.20`, `RSI_MIN_KL_BETA=0.04`, `RSI_SKILL_REPLAY_MAX=4`, `RSI_LOCKBOX_COHORTS=4`.
- **Mandatory Pre-`ep48` Daemon Restart & `<= 90s` Live Smoke Gate:**
  1. Force-restart Spark 2 `nemotron-trainer-daemon` and verify `ready.json` includes `"orpo_exact_2pass_fast"` and `"orpo_diff_masked"`.
  2. Run a `<= 90s` DEV-only 1-step live smoke manifest on Spark 2 confirming: (a) fast 2-pass diff-masked ORPO completes with finite loss/KL and `0` OOM/NaN, (b) SVD 2-parent blend loads cleanly, (c) `placebo_shuffled` logs `orpo_active=false, orpo_lambda=0.0`, and (d) latency per step improves over `ep46` (`91.8s/step`).
- **Compute Caps (`AGENTS.md §1`):** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox per epoch (`0.0` existing-campaign `α` spent).
- **Promotion & Stop/Rollback Rules:**
  - Object-level `PROMOTE` (`G2 → G3`) requires ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox.
  - Abort `RSI_100X_V2=1` and roll back if Spark 2 hits NaN/OOM/truncation fault, `mean_kl > 0.50`, or `>= 1` rolling Noble anchor loss.

## Stage-0 Independent Adversarial Review Resolution (`AGENTS.md §6.1` — `PASS`)

Independent Stage-0 adversarial audit flagged and verified fixes for **4 pre-GPU blockers + 5 warnings** prior to committing:
1. **B1 (Causal Step Symmetry & Replay Ratio):** Added `cap_steps_by_pos_only=True` (`eff_steps` capped strictly on `pos_rows`, guaranteeing exact matched optimizer steps between `G_next` and `frozen_G0`) + `replay_every_n_steps=2` (25% inherited replay / 75% current cluster).
2. **B2 (Turn-0 CA Cache Normalization):** Extracted & normalized `g0_code_fenced` (`<= 4000` chars) and `err0` (`<= 360` chars) *before* both `meta_ca_cache.put` and `t0_state_sha` computation, preventing `<think>` truncation corruption and ensuring byte-identical cross-epoch `M_parent` cache hits.
3. **B3 (Overlapped Meta-Program Race):** Materialized immutable `ws/epoch_start_meta_program.py` from `ChampionState_t.meta_program_blake3` in `plan-epoch` and pinned v2 Branch A stages (`propose-frontier`, `search-frontier`, `train-epoch`) strictly to `epoch_start_meta_program.py` while Branch B atomically writes `ws/active_meta_program.py`.
4. **B4 (Trainer Capability Auto-Restart Guard):** Updated `workflows/open_ended_meta_rsi_3spark_v2.ncl` `boot_trainer` to verify `"orpo_exact_2pass_fast"` and `"orpo_diff_masked"` in `ready.json` before reusing a warm container.
5. **W1–W5:** Added family-diverse proven-miss prioritization in `curate_dev_hard_miss_bench`, pruned universal Noble boilerplate from `_STRUCTURAL_IDIOM_PATTERNS` + `>= 25%` per-slot frequency threshold, guarded `RSI_PEER_ENDPOINT` defaulting on non-empty `RSI_PEER_HOST`, preserved symmetric diff-masking on fallback ORPO path & strict `RSI_100X_V2=0` manifest parity, and added `goldilocks_prefilter.elapsed_secs` to `dev_gpu_secs_total`.

`Upstream Friction: none (kiln-fleet CLI on aspen3 lacks read permission on /var/lib/kiln-fleet/iroh-secret.key; tracked as local host permission gap)`
