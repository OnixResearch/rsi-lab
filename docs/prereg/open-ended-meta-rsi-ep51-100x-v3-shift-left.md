# Stage-0 Preregistration: 100× RSI v3 (Shift-Left Edition) — In-VRAM Logit-Margin Kill Gate, `12 → 3` Pre-Expansion Goldilocks Triage, Persistent Verifier Pool, Failure-Targeted Meta-RSI & Shadow DEV Donor Surgery (`meta_epoch_051+`)

- **Date:** 2026-12-31
- **Status:** **Stage-0 Adversarial Review `PASS`** (`dce00a67`, all 5 blockers `B1–B5`, 2 re-audit blockers `R1–R2`, and 6 warnings `W1–W6` resolved and verified with `86/86` tests + `lattice lint --strict` + `lattice sim --all-branches` + `mneme check --strict`) — Frozen on `main` prior to `meta_epoch_051` GPU spend (pending `<= 90s` live Spark 2 smoke gate per `AGENTS.md §6.2`).
- **Regime & Target Provenance (`AGENTS.md §1`):** `regime = "sleep_consolidation"` (`teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `retries = 0` at held-out `B=1` `EVAL`, `0.0` existing-campaign `α` spent). All training and screening targets are strictly learner-continued, `DEV`-verified Noble Rust-to-NSSA trajectories verified by the deterministic in-repo `noble-rust-to-nssa` verifier (`0%` `VAL`/`EVAL`/`anchor`/`lockbox` overlap), paired with non-promotable causal controls (`frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`). Production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) remains strictly isolated.
- **Orchestration:** 100% Lattice-native 3-Spark overlapped DAG ([`workflows/open_ended_meta_rsi_3spark_v3.ncl`](../../workflows/open_ended_meta_rsi_3spark_v3.ncl), [`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)) plus unified diff-routed shift-left gates ([`workflows/pre-commit.ncl`](../../workflows/pre-commit.ncl)).
- **Activation Gate:** Strictly **default-off (`RSI_100X_V3=0`)** so `100× v2` (`RSI_100X_V2=1`) remains 100% bit-reproducible; enabled prospectively starting at `meta_epoch_051` via `RSI_100X_V3=1` (building on `RSI_100X_MODE=1`, `RSI_100X_V2=1`).

---

## 1. Evidence Motivation (`ep49–ep50` Live Aggregate Telemetry Only; Zero VAL/EVAL Trajectory Inspection)

Our first full end-to-end `100× RSI v2` overlapped 3-Spark campaign (`meta_epoch_049 → meta_epoch_050`, commit `0eb49784`, Vault Note 217) proved the overlapped 3-Spark architecture end-to-end (`0` crashes, `0.0%` truncation, `0/336` anchor losses across 25 pure-Noble epochs, `6,463` verified Mantle CA roots, clean `Merge("settled")` `vllm_dsv41` restoration):
- **Wall-clock speedup:** `1.79×` faster (`3h 10m 53s` vs `5h 40m 17s` in `ep44–ep45`).
- **Search speedup:** `4.87×` faster (`442.7s` vs `2,156.6s` in `ep46`).
- **3-Spark hardware overlap:** `95%` overlap (`ep49` Spark 2 `train-epoch` `1,904.2s` overlapped simultaneously with Sparks 1 & 3 `meta_propose` `732.7s` + `meta_eval` `1,083.6s` = `1,816.3s`).
- **Mantle `ca://` cache savings:** `1,793.1s` saved across two epochs (`ep49`: `22/30` = `73.3%`, `1,045.28s`; `ep50`: `16/29` = `55.2%`, `747.83s`).
- **Compute-cap headroom:** Both epochs stayed comfortably below the `7,200s` DEV cap (`ep49`: `DEV = 5,309.6s`, `VAL = 779.3s`; `ep50`: `DEV = 5,287.1s`, `VAL = 2,449.4s`).

Strict aggregate-receipt inspection (zero `VAL`/`EVAL` trajectory inspection per `AGENTS.md §3`) exposed **five high-leverage bottlenecks** blocking reliable `G2 → G3` and `M_3 → M_4` breakouts:
1. **Unfiltered Weak/Poisoned Post-Train EVAL Burn (`ep50`):** `ep50` burned `~55 min` on DEV preflight + held-out `VAL` (`2,449.4s` VAL alone) only to score `0/36` across all 6 arms after DEV search produced just `1` verified repair fix (`3` matched training steps). No minimum fix-row threshold or sub-5-second post-train logit-margin kill gate existed to abort hopeless adapters before full `eval-epoch`.
2. **High `propose-frontier` Rejection & Verifier Subprocess Overhead:** `propose-frontier` rejected `67–72%` of generated family proposals (`E_PROP_NO_RUST_BLOCK: 10` dominated failures due to tight proposal token caps), while repeated per-candidate OS subprocess spawns of `noble-rust-to-nssa` added avoidable verification latency without a fast static syntax/NSSA pre-check.
3. **Goldilocks Slot Dilution (`1/6` Hit Rate):** Probing only `6` candidate families (after full family expansion) yielded just `1/6` Goldilocks family (`bitvec_19_sca` in `ep49`), leaving `2/3` (`24/36`) of held-out `EVAL` tasks idle on `0W:0L` unadmitted slots.
4. **Blind `M_3 → M_4` Meta-Search:** `M_3` tied `27/27` (`HOLD_META`, `4 vs 4` in `ep49`, `5 vs 5` in `ep50`) because `propose-meta-mutation` generated blind mutations without seeing structured diagnostics of `M_3`'s `~10` unsolved DEV hard-miss errors and screened candidates on random tasks rather than `M_3`'s unsolved DEV misses.
5. **Dormant Compositional SVD Warm-Starts (`init_adapter_blend = null`):** `0` SVD 2-parent blends fired across all epochs because strong `HOLD` specialists (`ep44` `+8W:0L`, `ep46` `+6W:1L`, `ep49` `+6W:2L` vs `G_parent`/`G0_raw`) were discarded instead of populating a read-only DEV donor pool, top-3 parent cosines were not logged, and trained adapters left Spark 2 VRAM without a fast geometric weight-surgery margin sweep.

---

## 2. Six Shift-Left & `100× v3` Mechanisms (`RSI_100X_V3=1`)

All six mechanisms shift defect detection, difficulty triage, verification, failure diagnosis, and adapter geometry selection strictly **left** (earlier in the pipeline, strictly on `DEV` data, before held-out `EVAL` GPU spend):

### (S1) In-VRAM `< 5s` `logit_margin_probe` Kill Gate + Lattice `post-train-margin-gate` + `RSI_MIN_FIX_ROWS_FOR_EVAL=2`
- **Minimum DEV Fix-Row Gate (`RSI_MIN_FIX_ROWS_FOR_EVAL=2`):** Require at least `2` verified DEV repair fix rows (`is_fix=True`) on the epoch before authorizing full `eval-epoch`, immediately preventing `ep50`-style 1-fix / `0/36` `VAL` burns.
- **In-VRAM `< 5s` Logit-Margin Probe (`logit_margin_probe_in_vram`):** Immediately after training completes inside Spark 2's offline `nemotron-trainer-daemon` (while base weights + trained adapter remain hot in VRAM, zero vLLM reload overhead), evaluate strictly **DEV-only** `(prompt, good_fix, bad_bug)` pairs plus static anti-pattern pairs via the pure decision core `evaluate_logit_margin_probe` (`tools/nemotron-rsi/logit_margin_probe.py`), emitting `mean_delta_margin`, `improved_pairs`, `antipattern_inflations`, and typed verdict (`PROBE_PASS`, `PROBE_WEAK_MARGIN`, `PROBE_REJECT_POISONED`).
- **Lattice `post-train-margin-gate` Condition Node:** Inserted in `workflows/open_ended_meta_rsi_3spark_v3.ncl` strictly after `join-train-and-meta` and before `eval-epoch`:
  - `run_eval` branch: proceeds to `eval-epoch` iff `dev_fix_rows >= RSI_MIN_FIX_ROWS_FOR_EVAL` AND `G_next` passes `PROBE_PASS` (`task_only_mean_delta_margin >= 0.02` when `task_pair_count > 0`, `antipattern_inflations == 0` under `max_antipattern_logp_shift = 0.15`; with `RSI_STRICT_WEAK_KILL=1` default under `RSI_100X_V3=1`).
  - `STOP_DEV_POISONED_OR_WEAK` branch: short-circuits around `eval-epoch` and `seal-and-eval-t3-lockbox` (saving `~40–55 min` of wasted VAL GPU), writes a clean `HOLD / STOP_DEV_POISONED_OR_WEAK` receipt in `finalize-epoch`, preserves any Branch-B `PROMOTE_META` / Noble kernel advances, and executes unconditional `Merge("settled")` 3-Spark `vllm_dsv41` custody restoration.

### (S2) Pre-Expansion `12 → 3` Goldilocks Triage
- Shift Goldilocks screening **before** compiling full 22-variant family splits (`8 DEV + 12 EVAL + 2 ANCHOR`):
  1. Generate strictly **`2` lightweight DEV probe variants** across up to **`12` novel candidate families** (`RSI_GOLDILOCKS_PROBE_FAMILIES=12`, `RSI_GOLDILOCKS_PROBE_TASKS=2`, `<= 24` dual-Spark Turn-0 greedy probes total).
  2. Select the top **`3` families** (`RSI_MAX_NOBLE_FAMILIES=3`) inside the Goldilocks difficulty band (`0 < turn0_hits < 2`, tie-broken by `compile_ok > 0`, partial solvability, and domain diversity).
  3. Materialize the remaining `DEV` variants plus strictly disjoint unseen parameter pairs `(P_A, P_B)` for `frontier_eval.jsonl` (`12/family`) and `frontier_anchor_next.jsonl` (`2/family`) **only for the 3 selected families**.
- **Zero VAL/EVAL Leakage:** Triage touches strictly the `2` DEV probe variants per candidate; `frontier_eval.jsonl` and `frontier_anchor_next.jsonl` do not even exist until after the top-3 families are frozen.

### (S3) Persistent `ThreadSafeNobleVerifierPool` (`NobleEvalStreamClient`) + `< 50ms` `guard_nssa_fastvc` + `RSI_PROPOSE_MAX_TOKENS=3072`
- **`ThreadSafeNobleVerifierPool`:** Replace per-candidate `noble-rust-to-nssa` subprocess fork/exec loops with a bounded, thread-safe pool of persistent `NobleEvalStreamClient` (`noble-rust-to-nssa eval-batch --stream`, `tools/nemotron-rsi/noble_eval_batch.py`) workers with lock-serialized framing and fail-closed automatic worker respawn on EOF/crash.
- **`< 50ms` `guard_nssa_fastvc` Pre-Filter Helper:** Provides `< 50ms` static Noble/NSSA syntax and contract verification (`noble guard-nssa --stdin --fastvc`) inside `ThreadSafeNobleVerifierPool` whenever a transpiled `.nssa` payload is supplied (gracefully skipped when Rust source goes directly to `noble-rust-to-nssa --stream`).
- **`RSI_PROPOSE_MAX_TOKENS=3072`:** Increase proposal generation headroom specifically for `propose-frontier` to eliminate `E_PROP_NO_RUST_BLOCK` truncations (`67–72%` rejection in `ep49–ep50`), while keeping the object/meta search & evaluation decode cap strictly unified at `RSI_OPEN_ENDED_MAX_TOKENS=8192` across all stages and arms (`AGENTS.md §6.2(c)`).

### (S4) Failure-Targeted `M_3 → M_4` Prompting & Unsolved-Miss Screening (`extract_parent_unsolved_diagnostics`)
- **`extract_parent_unsolved_diagnostics`:** Pure-FCIS extractor over strictly historical **DEV-only** hard-miss receipts from `M_parent` (fail-closed refusing any `eval`, `val`, `lockbox`, or `anchor` path/split/task-ID). Aggregates `M_parent`'s `~10` unsolved DEV failures by verifier error code (`E_STATIC_*`, `E_EVAL_*`), Turn-0→Turn-1 failure transitions, and recurring failure motifs, injecting concise structured diagnostics directly into `propose-meta-mutation`.
- **Unsolved-Miss Screening (Strictly Read-Only Cache & Disjoint Gate Split):** Screen the `RSI_META_CANDIDATES=4` proposed meta-programs on `RSI_META_SCREEN_TASKS=4` drawn specifically from `M_parent`'s unsolved DEV misses using **read-only** lookups against `.ca_meta_step_cache` (never writing concurrent screening misses into the strict `B=1` `M_parent` baseline cache). Those `4` `screen_task_ids` are recorded in `meta_mutation_proposal.json` and **strictly excluded** from `eval-and-gate-meta`'s disjoint `N=24` `ca://`-cached DEV hard-miss tournament (`0%` overlap, zero in-sample selection bias).

### (S5) Read-Only Shadow DEV Skill Donor Pool (`shadow_donor_pool.py`) + `< 20s` In-VRAM `lora_weight_surgery` Margin Sweep + Top-3 Parent Cosine Logging
- **Read-Only Shadow DEV Skill Donor Pool (`tools/nemotron-rsi/shadow_donor_pool.py`):**
  - Archives prior `HOLD` specialist adapters that passed DEV preflight + `0`-anchor-loss hygiene (e.g., historical specialists with strong DEV/causal learning signal such as `ep44`, `ep46`, `ep49`) in a strictly **read-only DEV-indexed donor registry** consumed exclusively by `compositional_skill_lib.py` to seed compositional 2-parent thin-QR SVD warm-starts (`A + B → AB`) for `G_next`.
  - **Hard-Ratchet Separation Guarantee (NON-NEGOTIABLE):** The Shadow DEV Donor Pool is **strictly separate** from Hard-Ratchet `G2 → G3` champion promotion (`ChampionState_t`). Adding or reading a shadow donor NEVER advances `ChampionState_t`, NEVER counts as a `PROMOTE`, NEVER relaxes the `5/5` Berger IUT + blind external Tier-3 lockbox promotion bar, and NEVER touches the production bundle (`5c2461cf…`).
  - **Zero Same-Epoch / Future-Epoch VAL/EVAL Selection Leakage:** Donor admission occurs strictly *after* a completed prior epoch (whose `normalized_parent` scenarios are 100% excluded from all future epochs) based on aggregate safety gates (`anchor_losses == 0`, `max_trunc_rate <= 0.05`, `vs_parent_wins > vs_parent_losses`, `vs_parent_p1 < 0.10`). Donor domain labels, structural AST operator signatures, and warm-start retrieval ranking use **strictly per-slot DEV `sft_g_next_s{slot}.jsonl` descriptors** (lexical centroid + Noble AST Jaccard + Spark-2 safetensors existence verification), never `winning_domains` or held-out `VAL`/`EVAL` trajectories.
- **Top-3 Parent Cosine Logging:** Record `top_3_parent_cosines` (adapter, blended score, lexical cosine, and structural AST Jaccard) in `slot_warmstart_diagnostics` for every active slot to make SVD blend triggering transparent and auditable.
- **`< 20s` In-VRAM `lora_weight_surgery` Margin Sweep on Spark 2 (`weight_surgery_margin_sweep`):**
  - After training completes on Spark 2 (while base weights remain resident in VRAM, whenever `task_pair_count >= 1`), use `tools/nemotron-rsi/lora_weight_surgery.py` (`O((out + in) r^2)` exact thin-QR SVD) to construct and score up to `4` deterministic geometry candidates against the strictly DEV-only `logit_margin_probe` set in `< 20s` total:
    1. `raw_trained` (unmodified trained LoRA),
    2. `scale_0.75` (conservative `0.75×` LoRA scaling to damp overfitting/KL),
    3. `ortho_stack_b1.0` (null-space orthogonal residual projection against the warm-start parent `G_parent` subspace via `orthogonal_stack_pair`, evaluated whenever a non-zero init adapter is loaded),
    4. `svd_denoise_0.92` (`92%`-energy top singular-value spectral denoising via `low_rank_svd`).
  - Select the highest DEV logit-margin candidate that passes anti-pattern hygiene (`antipattern_inflations == 0`), persist its adapter safetensors + full spectral diagnostics (`orth_fraction`, `rank_energy_retained`, `dw_cosine`) + margin receipt, and feed the selected geometry into S1's `post-train-margin-gate`.

### (S6) Pre-Commit & Node-0 Shift-Left Contract Gates
- **`workflows/pre-commit.ncl` Python Route:** Add a diff-routed `nemotron_py` shift-left syntax/compile gate over staged `tools/nemotron-rsi/*.py` files alongside existing `*.rs`, `*.nssa`, `.cairn/**`, and `docs/vault/*.adoc` routes.
- **Node-0 Zero-GPU Contract Gate:** Execute `mneme check docs/architecture.mneme --strict` (verifying declarative `[mneme]` epistemic contracts) and `lattice sim --all-branches workflows/open_ended_meta_rsi_3spark_v3.ncl` (verifying all DAG branches, including `post-train-margin-gate` `STOP_DEV_POISONED_OR_WEAK` and `Merge("settled")` restoration) **before booting any Spark GPU container**.

---

## 3. Frozen Runtime Parameters (`RSI_100X_V3=1`)

| Parameter | Frozen Value (`v3`) | Notes / Scope |
|---|---|---|
| `RSI_100X_MODE` / `RSI_100X_V2` / `RSI_100X_V3` | `1` / `1` / `1` | `RSI_100X_V3=0` default-off preserves bit-identical `v2` |
| `RSI_MIN_FIX_ROWS_FOR_EVAL` | `2` | S1 pre-eval minimum verified DEV `is_fix=True` rows |
| `RSI_LOGIT_MARGIN_PROBE_ENABLE` (`RSI_LOGIT_MARGIN_PROBE`) | `1` | S1 `< 5s` in-VRAM Spark 2 DEV margin probe (`RSI_STRICT_WEAK_KILL=1`) |
| `RSI_LOGIT_MARGIN_MIN_DELTA` | `0.02` | S1 `PROBE_PASS` threshold (`task_only_mean_delta_margin >= 0.02`) |
| `RSI_LOGIT_MARGIN_MAX_ANTIPATTERN_SHIFT` | `0.15` | S1 `PROBE_REJECT_POISONED` guard (`antipattern_inflations == 0`) |
| `RSI_GOLDILOCKS_PROBE_FAMILIES` / `PROBE_TASKS` | `12` / `2` | S2 pre-expansion `12 → 3` DEV-only triage (`<= 24` probes) |
| `RSI_MAX_NOBLE_FAMILIES` | `3` | Top 3 Goldilocks families expanded to full splits |
| `RSI_DEV_PER_FAMILY` / `EVAL` / `ANCHOR` | `8` / `12` / `2` | Full splits compiled strictly *after* S2 triage |
| `RSI_PROPOSE_MAX_TOKENS` | `3072` | S3 `propose-frontier` cap to eliminate `E_PROP_NO_RUST_BLOCK` |
| `RSI_OPEN_ENDED_MAX_TOKENS` | `8192` | Unified object/meta search & eval cap (`AGENTS.md §6.2(c)`) |
| `RSI_NOBLE_VERIFIER_POOL_WORKERS` | `8` | S3 persistent auto-respawning `ThreadSafeNobleVerifierPool` (`+ optional fastvc`) |
| `RSI_META_FAILURE_TARGETED` (`RSI_META_UNSOLVED_SCREEN`) | `1` | S4 DEV-only `M_parent` unsolved-miss prompting & disjoint read-only screening |
| `RSI_META_CANDIDATES` / `ATTEMPTS` / `SCREEN` / `VAL` / `BUDGET` | `4` / `6` / `4` / `24` / `6` | Disjoint `N=24` `ca://`-cached DEV hard-miss tournament (`screen_task_ids` excluded) |
| `RSI_SHADOW_DONOR_POOL` | `1` | S5 read-only DEV donor pool (separate from `ChampionState_t`) |
| `RSI_WARMSTART_MIN_COS` / `RSI_SECOND_MIN_COS` | `0.20` / `0.18` | AST + lexical blended cosine thresholds + top-3 logging |
| `RSI_WEIGHT_SURGERY_SWEEP` | `1` | S5 `< 20s` in-VRAM sweep (`raw_trained`, `scale_0.75`, `ortho_stack_b1.0`, `svd_denoise_0.92`) |
| `RSI_MIN_TRAIN_STEPS` / `RSI_SKILL_REPLAY_MAX` | `9` / `4` | Exact matched steps via `cap_steps_by_pos_only=True` |
| `RSI_FRONTIER_ATTEMPTS` / `PROPOSE_BATCH` / `SEARCH_WORKERS` | `36` / `12` / `12` | Dual-Spark concurrency across Sparks 1 & 3 |
| `RSI_CONTRASTIVE_ORPO_LAMBDA` / `BETA` / `MIN_KL_BETA` | `0.15` / `0.20` / `0.04` | Fast 2-pass diff-masked ORPO (disabled on `placebo_shuffled`) |
| `RSI_LOCKBOX_COHORTS` | `4` | Blind single-use external Tier-3 lockbox on promotion |

---

## 4. Causal Symmetry & Data-Hygiene Invariants (`AGENTS.md §1, §3, §6.5`)

1. **Matched Optimizer & Surgery Budget (`G_next` vs `frozen_G0`):** `G_next` and `frozen_G0` MUST execute identical optimizer steps (`cap_steps_by_pos_only=True`), identical `grad_accum`, `orpo_lambda`, `orpo_beta`, `kl_beta`, `orpo_diff_mask=True`, and an identical `<= 4`-variant in-VRAM `weight_surgery_margin_sweep` budget on each arm's respective DEV `pos_rows` probe set. The **sole causal difference** is multi-generation inheritance: `G_next` may inherit from `ChampionState_t` + read-only Shadow DEV Donor Pool warm-starts + `n_replay <= 4` prior-epoch DEV skill rows, whereas `frozen_G0` always initializes from `G0` with `empty_replay.jsonl` and zero shadow donors (`ortho_stack_b1.0` omitted when `init_adapter` is zero/None).
2. **Untainted Negative Controls:** `placebo_shuffled` runs with `orpo_active=false`, `orpo_lambda=0.0`, zero shadow donor warm-starts, and no weight-surgery selection. `placebo_wrong_route` routes strictly to a mismatched cluster slot.
3. **Fail-Closed Zero-Leakage Boundary:** S1 (`logit_margin_probe`), S2 (`12 → 3` triage), S4 (`extract_parent_unsolved_diagnostics`), and S5 (`shadow_donor_pool.py` + `weight_surgery_margin_sweep`) MUST fail closed if passed any path, split tag, or task ID referencing `eval`, `val`, `lockbox`, or `anchor`. Scenario exclusion enforces `100%` exclusion of previously exposed `normalized_parent` identities, and this preregistration + code commit MUST be frozen on `main` before generating or evaluating `meta_epoch_051` `EVAL`.
4. **Zero-Human-Edit Inheritance & Hash Reload:** Between promoted generations (`G0 → G1 → G2 → G3`), zero manual edits are allowed; every promoted parent adapter and `epoch_start_meta_program.py` is BLAKE3/SHA-256 hash-verified and reloaded in a fresh process.

---

## 5. Mandatory `<= 90s` Pre-`ep51` Spark 2 Live Smoke Gate (`AGENTS.md §6.2`)

Before launching `meta_epoch_051` under `RSI_100X_V3=1`, all six checks MUST pass within `<= 90s` of live GPU smoke time:
1. **Spark 2 Trainer Daemon Capability Handshake:** Force-restart `nemotron-trainer-daemon` on Spark 2 and confirm `ready.json` `trainer_capabilities` advertises all four capabilities: `"orpo_exact_2pass_fast"`, `"orpo_diff_masked"`, **`"logit_margin_probe_in_vram"`**, and **`"weight_surgery_margin_sweep"`** (with `boot_trainer` auto-restarting stale containers automatically).
2. **In-VRAM Logit-Margin Probe & Kill-Gate Smoke (`< 5s`):** Run `logit_margin_probe_in_vram` on a DEV smoke manifest verifying finite `mean_delta_margin`, `antipattern_inflations`, latency `< 5s`, and a red-team poisoned/antipattern input deterministically producing `PROBE_REJECT_POISONED` -> `STOP_DEV_POISONED_OR_WEAK`.
3. **In-VRAM Weight-Surgery Sweep Smoke (`< 20s`):** Run `weight_surgery_margin_sweep` over all 4 candidates (`raw_trained`, `scale_0.75`, `ortho_stack_b1.0`, `svd_denoise_0.92`) on Spark 2 verifying `< 20s` runtime, `0` NaN/OOM, finite spectral diagnostics (`orth_fraction`, `rank_energy_retained`, `dw_cosine`), and valid PEFT safetensors reload.
4. **Positive-Control, FastVC & Unified-Cap Smoke:** Verify `ThreadSafeNobleVerifierPool` + `guard_nssa_fastvc` passes `>= 80%` of live DEV positive-control Noble tasks (`0` passes = `VOID_HARNESS_DEFECT`), triggers exact red-team `E_*` error codes (`E_STATIC_*`, `E_EVAL_*`), maintains `<= 5%` length-stopped outputs on both think and answer channels measured from raw token IDs, enforces the unified `8192` eval decode cap (unit-tested), and achieves `>= 90%` distinct raw outputs on multi-candidate sweeps.
5. **Shadow Donor Pool & Diagnostics Leak-Guard Smoke:** Verify `shadow_donor_pool.py` and `extract_parent_unsolved_diagnostics` emit `top_3_parent_cosines` / structured DEV error diagnostics cleanly and fail closed on synthetic `eval`/`val`/`lockbox`/`anchor` inputs.
6. **Node-0 Shift-Left Contract Gate:** Confirm `mneme check docs/architecture.mneme --strict`, `lattice sim --all-branches workflows/open_ended_meta_rsi_3spark_v3.ncl`, and `workflows/pre-commit.ncl` Python route all exit `0`.

---

## 6. Compute Caps, Promotion Criteria & Stop / Rollback Rules (`AGENTS.md §1, §2, §6`)

- **Compute Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative 3-Spark worker-seconds per epoch (explicitly accounting for S2 `12 → 3` Goldilocks triage, S1 `< 5s` in-VRAM probe, and S5 `< 20s` weight-surgery sweep inside `dev_gpu_secs_total`). `0.0` existing-campaign `α` spent.
- **Object-Level Promotion (`G2 → G3` `PROMOTE`):** Requires ALL `5/5` Berger IUT paired contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) with `wins > losses` and exact one-sided `p < 0.05` + `0` rolling Noble anchor losses + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`expected == {}`, 2nd replay refused) + zero net regression on base/chat/solo skills.
- **Meta-Level Promotion (`M_3 → M_4` `PROMOTE_META`):** Requires strictly positive paired gain on the disjoint `N=24` `ca://`-cached DEV hard-miss tournament (`screen_task_ids` excluded) per `meta_rsi_core.evaluate_meta_promotion_gate`: `meta_wins - meta_losses >= 2`, `meta_losses == 0`, exact one-sided `p <= 0.25`, `0` cache tamper/leak violations, and `0` verifier regression.
- **Clean Early-Stop (`STOP_DEV_POISONED_OR_WEAK`):** Triggered deterministically when `dev_fix_rows < 2` (`STOP_DEV_NO_REPAIR_GAIN`) OR S1 returns `PROBE_REJECT_POISONED` / `PROBE_WEAK_MARGIN` (with `RSI_STRICT_WEAK_KILL=1` default under `RSI_100X_V3=1`). Skips held-out `eval-epoch` and lockbox, logs a `HOLD` receipt preserving `train_epoch_receipt.json` DEV GPU accounting, preserves Branch-B meta/kernel results, and runs `Merge("settled")` `vllm_dsv41` restoration.
- **Hard Abort & Rollback (`RSI_100X_V3=0`):** Immediately abort `v3` and roll back to `RSI_100X_V2=1` on any Spark 2 NaN/OOM, truncation rate `> 5%`, `mean_kl > 0.50`, `>= 1` rolling Noble anchor loss, `ThreadSafeNobleVerifierPool` deadlock/corruption, or any leak-guard / causal-symmetry audit failure.

---

## 7. Stage-0 Independent Adversarial Review Resolution (`AGENTS.md §6.1` — All 5 Blockers & 6 Warnings Resolved)

An independent Stage-0 adversarial review (`dce00a67`) audited the full `v3` diff and preregistration prior to GPU spend and raised 5 blockers (`B1–B5`) and 6 warnings (`W1–W6`), all resolved and regression-tested before commit:
- **B1 (`open_ended_rsi_stage.py`):** Unwrapped `prow["row"]` in pre-expansion S2 Goldilocks triage (`cmd_expand_router_and_split`) and recomputed `saturated_dropped` / `dead_dropped` against final selected families.
- **B2 (`shadow_donor_pool.py` & `open_ended_rsi_stage.py`):** Added atomic `build_warmstart_view_with_donors(...)` sharing `skip_adapter_names=frozenset(avail_map.keys())` so `DonorExtendedRouter` virtual slots can never misalign.
- **B3 (`open_ended_meta_stage.py`):** Made concurrent `_screen_meta_candidates_on_dev` strictly **read-only** on `.ca_meta_step_cache` (zero `.put()` calls, protecting strict `B=1` `M_parent` baseline cache) and persisted `screen_task_ids` in `meta_mutation_proposal.json` to strictly exclude them from `eval-and-gate-meta`'s disjoint `N=24` gating tournament.
- **B4 (`shadow_donor_pool.py`, `routed_skill_trainer.py`, `open_ended_rsi_stage.py`):** Enforced full-path `eval|val|lockbox|heldout|anchor|placebo` validation in `validate_donor_remote_path`, added fail-closed `assert_dev_only_probe_rows` in `build_dev_logit_probe_pairs`, added batched Spark-2 `adapter_model.safetensors` existence check before donor warm-start, switched shadow donor domain/AST feature extraction to per-slot DEV `sft_g_next_s{slot}.jsonl`, and surfaced `shadow_donor_warning` instead of swallowing exceptions.
- **B5 + W1–W6:** Aligned `RSI_STRICT_WEAK_KILL=1` default under `RSI_100X_V3=1`, separated `task_only_mean_delta_margin` from static antipattern pairs (and guarded `task_pair_count == 0`), logged `orth_fraction`/`rank_energy_retained`/`dw_cosine` spectral metrics in `weight_surgery_sweep`, upgraded `open_ended_meta_stage.py` to auto-respawning `ThreadSafeNobleVerifierPool`, verified all 4 v3 capabilities on fresh Spark-2 boot (`EOF_TR2`), added Nix Python / `mneme` auto-discovery in `pre-commit.ncl` & `campaign.ncl`, and synchronized all workflow filenames, env vars, candidate names, and `M_3 → M_4` gate constants in this preregistration.

---

## Campaign Ledger Status (`AGENTS.md §2.8`) & Upstream Friction Audit

- **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + stacked 3rd-gen `PROMOTE_META` (`M_3`, undefeated `27/27`) + Gen-1 `skill_router_dot` (`37` stmts) + `meta_epoch_049 → meta_epoch_050` (`100× RSI v2`, `0eb49784`, `0/SUCCESS` in `3h 10m 53s`, `DEV = 5,310s / 5,287s <= 7,200s`, `0.0%` trunc, `0/336` anchor losses, `6,463` Mantle CA roots, `vllm_dsv41` restored) | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
- `Upstream Friction: kiln-fleet CLI on aspen3: cannot read /var/lib/kiln-fleet/iroh-secret.key (Permission denied) -> local host permission gap`
