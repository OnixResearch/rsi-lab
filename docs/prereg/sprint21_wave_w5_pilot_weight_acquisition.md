# Sprint 21 Pre-Registration (Rev 3 — Stage-0 Cleared): Wave `W5-Pilot` — DEV-Only First-Order Weight Acquisition & Transfer Pilot on `Qwen3-8B`

- **Status:** Pre-Stage-2 Frozen (**Rev 3.2**, after `STAGE1A_PASS` + `STAGE1B_PASS` live smoke on `gb10-node-3`: `Search@4` at `T = 0.85, top_p = 0.95` + `1`-round `rustc`/public-test self-repair on `<= 48` family-balanced `DEV_TRAIN` failures [ZERO hidden tests shown], `20` LoRA steps = `64` coding + `16` replay = `80` slots, stratified `16`-task `G0_AA`, `>= 16` discoveries / `>= 6/8` families / `pre_update_discovery_nll >= 0.10` nats/tok, `bail cap = 1,720s < 1,800s` binding DEV cap, parent `model` dropped before fresh-child evals)
- **Date:** 2026-12-01
- **Explicit Scope & Non-Claim Boundary:**
  - **DEV-only first-order weight-acquisition & transfer pilot (`G0 → G1` ONLY, single training realization)** under the binding **`<= 1,800s` development GPU cap** on local free DGX GB10 Spark compute (hard runtime bail cap `1,560s` for Stage 2; separate `<= 90s` sub-cap for Stage 1b `G0` smoke).
  - **NO `WEIGHT_RSI_CONFIRMED` verdict is available in Sprint 21.** Recursion (`G1 → G2`), harvester-only counterfactuals, and a blind single-use external `environment-lab` lockbox (`expected == {}`) are strictly gated on Sprint 21 passing `ADVANCE_TO_SPRINT22_RECURSION`.
  - **Note on Retention Tolerance:** Clause 5's `<= 4/200` gross / `<= 2/200` net `OOF_200` tolerance is a **DEV pilot viability threshold**, NOT `AGENTS.md §1`'s zero-regression lockbox consolidation gate (which remains binding for Sprint 22's external lockbox).
  - **Regime:** Default-off `--enable-experiment`, `regime = "sleep_consolidation"`, `teacher_calls = 0`, `canonical_fallback_count = 0`, `optimizer_updates > 0` (exact count logged), `campaign_alpha_spent = 0.0`, `0` external lockboxes spent; `VAL`, `data/registry.jsonl`, `ratchet.json`, and production bundle `runs/coord/r2/best/bundle` untouched.

---

## 1. Benchmark Design: `RustSysComp-8` (`144` Disjoint Stateful Rust Tasks)

Eight genuinely non-isomorphic stateful Rust systems/algorithmic families (`#![forbid(unsafe_code)]`, `std` only, zero external crates, compiled & executed via pinned `rustc --edition=2021`):

- `F01`: **Varint / LEB128 & ZigZag framing** (10th-byte overflow, non-canonical encoding, truncated stream errors)
- `F02`: **Half-open interval algebra** (coalescing, gap extraction, range-set subtraction, unsorted/empty edge cases)
- `F03`: **Integer-only token-bucket & sliding-window rate limiters** (monotonic timestamps, burst caps, fractional refill)
- `F04`: **Bounded LRU / ring-buffer cache simulator** (eviction order, duplicate-key refresh, capacity `0/1` guards)
- `F05`: **Saturating fixed-point & checked rational arithmetic** (`i128` intermediates, rounding modes, div-by-zero)
- `F06`: **Escaped TLV / length-prefixed & quoted wire parser** (nested escapes, strict truncation & trailing-byte errors)
- `F07`: **Mini RPN / stack bytecode evaluator with traps** (underflow, signed overflow, div-by-zero, conditional jumps)
- `F08`: **Idempotent double-entry event ledger reconciler** (duplicate tx-ID dedup, overdraft rejection, atomic batch rollback)

### Splits (`144` Total Tasks — Zero `DEV_CALIB` Forking Path)

| Split | Count | Composition | Role |
|---|---|---|---|
| `DEV_SMOKE` | `16` | `8` Tier-1 (`1`/family) + `8` Tier-2 (`8` distinct **ordered** pairs `(F_i, F_j)`, `i != j`, `1`/family in each role) | `<= 90s` `G0` live smoke (`AGENTS.md §7.2`) |
| `DEV_TRAIN` | `64` | `8` distinct Tier-1 tasks per family (`F01–F08`) | `G0` `Pass@1` + `Search@6` discovery buffer (ONLY `Pass@1`-failed verified solutions enter `G1` coding training!) |
| `SHADOW_DEV_T1` | `32` | `4` unseen Tier-1 hard variants per family (`F01–F08`) | Primary Stratum A (`0%` overlap with `DEV_TRAIN`/`DEV_SMOKE`) |
| `SHADOW_DEV_T2` | `32` | `32` distinct **ordered** 2-family pipelines `(F_i, F_j)` (`i != j`), **exact role balance: `4` per family in Stage-1 role (`F_i`) AND `4` per family in Stage-2 role (`F_j`)**, strictly disjoint from `DEV_SMOKE_T2` pairs AND their reverses `(F_j, F_i)` | Primary Stratum B (compositional 2-stage transfer) |

### Stage 1a (`$0`/CPU) Benchmark, Mutant, Nonce-Verifier & Kill-Control Gates

1. **Trusted Nonce-Attested Isolated Rust Verifier:**
   - Production extractor accepts **only** the first fenced ```` ```rust ... ``` ```` block (`E_RUST_NO_CODE_BLOCK` if absent; unfenced text rejected).
   - Static AST/token firewall rejects `unsafe` (`E_RUST_UNSAFE_FORBIDDEN`), `include!`/`include_bytes!`/`include_str!`/`env!`/`option_env!`/`#[path]`/`std::fs`/`std::net`/`std::process`/`std::env`/`extern crate` (`E_RUST_FORBIDDEN_API`), and candidate `fn main` or `#[cfg(test)]` (`E_RUST_COLLISION_ITEM`).
   - Grader appends a grader-owned `fn main()` test driver containing `3` materialized public tests + `25` materialized hidden deterministic/property tests (never relying on `rustc --test` doc-tests!) and a fresh **per-run random 128-bit cryptographic nonce** (`GRADING_RECEIPT:<nonce>:PUB=3/3:HID=25/25`) printed ONLY if all 28 assertions pass without panic; candidate code runs inside a separate module with zero access to the nonce.
   - Executed in an isolated per-task temp directory with cleared environment (`env_clear()`), `RLIMIT_AS=512 MiB`, `RLIMIT_CPU=5s`, `RLIMIT_FSIZE=16 MiB`, `RLIMIT_NPROC=32`, `10s` compile timeout / `5s` exec wall timeout (`E_RUST_COMPILE_FAILED`, `E_RUST_PUBLIC_TEST_FAILED`, `E_RUST_HIDDEN_TEST_FAILED`, `E_RUST_TIMEOUT`).
2. **Stage 1a Mandatory Assertions:**
   - `144/144` fenced reference solutions pass through the exact production extractor + nonce-attested verifier (`PUB=3/3:HID=25/25`).
   - `144/144` reference solutions tokenize to **`<= 460` Qwen3 tokens** (`<= 60%` of `768` cap; `mean` and `p95` logged per split).
   - `144/144` prompts satisfy **`prompt_tokens + 768 + template <= 1,280`** (`0` training sequence truncation possible!).
   - Mechanical near-duplicate bound between `DEV_TRAIN` and `SHADOW_DEV`: spec 4-gram Jaccard `< 0.55` AND `0%` function-name/signature overlap.
   - **Dual Mutant Suite (`184/184` exact-code rejection):** Every Tier-1 task has `1` plausible wrong-solution mutant (`104` total); every Tier-2 pipeline `(F_i, F_j)` has **BOTH** an `F_i`-only mutant AND an `F_j`-only mutant (`40 × 2 = 80` total). ALL `184/184` mutants MUST pass the `3` public tests and fail with exact **`E_RUST_HIDDEN_TEST_FAILED`**.
   - **Red-team verifier suite (`8/8` exact error codes):** `E_RUST_NO_CODE_BLOCK`, `E_RUST_UNSAFE_FORBIDDEN`, `E_RUST_FORBIDDEN_API`, `E_RUST_COLLISION_ITEM`, `E_RUST_COMPILE_FAILED`, `E_RUST_PUBLIC_TEST_FAILED`, `E_RUST_HIDDEN_TEST_FAILED`, `E_RUST_TIMEOUT`.
   - **Kill-control suite (`3` CPU-only baselines, ALL must score `<= 25%` on `DEV_TRAIN`, `SHADOW_DEV_T1`, and `SHADOW_DEV_T2`):**
     - `arm_0a_const_default`: valid default/empty return matching the Rust signature.
     - `arm_0b_public_lookup_hardcoder`: hardcodes the `3` public examples from the prompt + default fallback.
     - `arm_0c_retrieve_splice`: retrieves the highest spec-4-gram Jaccard `DEV_TRAIN` reference, splices the target signature, and grades on `SHADOW_DEV` (and re-runs on the actual `G1` discovery buffer after Stage 2 discovery).

---

## 2. Frozen Engine, Decode, Training & Reload Specification

- **Model & Editable Surface:** `Qwen/Qwen3-8B` BF16 (`36` layers), `L24..=L35` (`o_proj`, `gate_proj`, `up_proj`, `down_proj`, `rank = 16`, `alpha = 32.0`, `11,010,048` params).
- **Frozen Decode Contract (Identical Across Smoke, Discovery & Shadow-DEV):**
  - `think_mode = "disabled_direct_code"`; prompt suffix `<|im_start|>assistant\n<think>\n\n</think>\n\n`; assert `0` `<think>` tags emitted in answer channel.
  - `MAX_ANSWER_TOKENS = 768`; stop tokens = `[151645, 151643]` **AND** stop sequence `"\n```\n"` (after opening ```` ```rust ````) so complete functions stop immediately without wasting tokens.
  - `length_stopped` is defined strictly as `generated_tokens == 768 && !hit_stop_token && !has_closing_fence`.
  - Stochastic search uses `ResidentQwen3Encoder::generate_sampled_batch(T = 0.70, top_p = 0.80, seed)` (`K = 6` draws per searched task, common RNG stream per task, unit-tested `T = 0.0` bit-exact parity with `generate_greedy_batch`), logging BOTH raw string distinctness (`>= 90%`) and whitespace/comment-normalized distinctness.
  - `OOF_200` uses W4's exact `10`-token raw completion grader (`eval_oof_200_qwen3_raw`), explicitly separate from the `512`-token Rust evaluator.
- **Frozen Trainer & Disjoint PCA + Self-Distilled Replay Contract:**
  - `generic_chat_72` (`0%` overlap / `0` 4-gram twins vs `OOF_200`) split into two strictly disjoint `36`-prompt halves:
    - **`PCA_ANCHOR_36` (`36` prompts):** Captures `G0` `L24..=L35` activations for `f64` SVD right-hand nullspace (`95%` energy, capped at `<= 128` rows/matrix).
    - **`REPLAY_SELF_36` (`36` disjoint prompts):** Prompt-only input to `G0`; `G0` generates its OWN greedy continuations (`max_new_tokens = 64`; **EOS appended/trained ONLY if `G0` actually emitted EOS — NEVER forcing EOS on 64-token length-stopped continuations!**).
  - **Frozen Hyperparameters (Committed SHA-256 Config, Zero Grid Search on `SHADOW_DEV`):**
    - `lr = 8e-5`, `min_lr = 8e-6` (cosine decay with 10% warmup), `weight_decay = 0.01`, `grad_clip_norm = 1.0`, `grad_accum_steps = 4`, `max_steps = 20` (`80` sample slots total: **`80%` = `64` coding discovery slots, `20%` = `16` `REPLAY_SELF_36` slots** by sample count, exact index-aligned schedule across `arm_2` and `arm_3`), `max_train_seq_len = 1,280` (`dropped_samples == 0` asserted), `merge_scale = 1.0`, shared fixed LoRA init seed `20261201`.
  - **Full-Buffer Diagnostics (Zero `step_losses.first()` Bug):** Compute exact mean completion-only NLL (nats/token) over the **entire** discovery buffer (separate from replay) at three points: (1) `pre_update_discovery_nll`, (2) `post_train_pre_merge_discovery_nll`, (3) `post_bf16_merge_discovery_nll` (after `P_null` projection & BF16 rounding), PLUS `fresh_child_install_rate` = fresh-child greedy `Pass@1` over the discovery tasks.
- **Exact Fresh-Process Reload & Parity Verification (`AGENTS.md §7.5`):**
  - Serialize `L24..=L35` merged BF16 tensors + manifest (base model revision, tensor names, shapes) to disk (`g1_upper_bf16.bin`, `g1_weights_sha256`), spawn fresh child OS process (`rsi-runner wave-w5-eval-child --weights-blob ... --expected-sha256 ...`), verify SHA-256 + live tensor readback + **bit-exact greedy decode & max-abs-logit parity (`0.0`)** on `4` fixed `DEV_SMOKE` probes between parent and reloaded child!
- **Arms Evaluated in Stage 2 (`3` Neural Arms + `G0_AA` + `3` CPU Kill-Controls):**
  1. `arm_0_{a,b,c}` (`0` GPU kill-controls).
  2. `arm_1_G0_base` (frozen `Qwen3-8B` BF16 + `G0_AA` re-eval on `SHADOW_DEV (64)` verifying `0/64` discordance).
  3. `arm_2_G1_pca_replay`: `24` steps on `1` lowest-index verified `Search@6` solution per `Pass@1`-failed `DEV_TRAIN` task (`80%` slots) + `REPLAY_SELF_36` (`20%` slots), `PCA_ANCHOR_36` merge, fresh-child reloaded.
  4. `arm_3_G1_verifier_ablated` (**True Verdict-Blind Verifier Ablation**): identical `24` steps, LoRA init seed, `PCA_ANCHOR_36`, `20%` `REPLAY_SELF_36`, and identical matched `DEV_TRAIN` discovery task prompts — **using the preselected verdict-blind `draw_idx = 0` from `Search@6` (selected BEFORE checking `rustc` verdicts; falling back only to lowest-index non-length-stopped fenced draw if `draw_idx = 0` has no code block or hit 512 tokens!)**, fresh-child reloaded.

---

## 3. Stage-by-Stage Costed Budget & Launch Gate (`<= 1,560s < 1,800s` DEV Cap)

All active GPU wall seconds (including model loads, child loads, SVD, LoRA BPTT, merges, and all decodes) are metered into `cum_gpu_secs`; `rustc` compilation runs in parallel on CPU cores and is logged separately in `cpu_verify_secs` (and included in `total_wall_secs`).

| Stage | Exact Work | Nominal GPU-s | Hard Cap |
|---|---|---:|---:|
| **Stage 1a** | CPU QA (`144` refs + `184` mutants + `8` red-team + `3` kill-controls + token/overlap checks) | `0s` | `0s` |
| **Stage 1b (`G0` Live Smoke — Separate Sub-Cap)** | `16` `DEV_SMOKE` `Pass@1` (`~22s`) + `4 × 6 = 24` production `Search@6` (`2` T1 + `2` T2, `~30s`) + `G0` `OOF_200` (`~14s`) + `2`-step timing LoRA at `grad_accum = 4, seq = 1,024` (synthetic non-ref, discarded) + full `P_null`→BF16→fresh-child reload parity test (`~22s`) | **`~88s`** | **`<= 90s` active GPU** (model load metered separately in smoke receipt) |
| **Stage 2 — Pre-Train `G0` Eval & Discovery** | `G0` `SHADOW_DEV (64)` + `G0_AA (64)` + `G0` `OOF_200` (`~190s`, checked against `SHADOW_DEV` band BEFORE training!) + `DEV_TRAIN (64)` `Pass@1` (`~85s`) + `Search@6` on deterministic family-balanced `<= 40` failures (`<= 240` gens, `~310s`) + `REPLAY_SELF_36` (`~14s`) + `PCA_ANCHOR_36` SVD (`~20s`) | `~619s` | — |
| **Stage 2 — Training (`arm_2`, `arm_3`)** | `2 × 24 = 48` LoRA steps (`~265s`) + full-buffer pre/post-merge NLL (`~30s`) + `2` merges & fresh-child reload parity (`~40s`) | `~335s` | — |
| **Stage 2 — Post-Train Eval & Retention** | `arm_2` + `arm_3` × (`SHADOW_DEV (64)` + `OOF_200`) (`~200s`) + `arm_2` `DEV_TRAIN (64)` install & retention check (`~85s`) | `~285s` | — |
| **Stage 2 Total (1 Spark)** | **Full DEV-only pilot** | **`~1,239s`** | **`<= 1,560s` (`1.15 × 1,239 = 1,425s <= 1,560s`!)** |

- **Pessimistic Launch Gate & Mid-Run Deadline:** Stage 1b outputs measured `s/tok` per tier, `s/step` at `seq = 1,024`, and child reload time. Before Stage 2 starts, the runner projects Stage 2 active GPU-s (`× 1.15` margin); if `> 1,560s`, it fails closed **before launch** (pre-registered descope order if needed before freeze: reduce `Search@6` cap from `40` to `32` family-balanced failures, then `K = 6` to `K = 4`). If Stage 2 ever hits `1,560s` mid-run -> fail-closed **`VOID_BUDGET_EXCEEDED`** (never drops arms or emits a partial verdict).

---

## 4. Stage 1b Smoke Tripwires & Stage 2 Total Verdict Map

### Stage 1b (`G0` Live Smoke) Required Gates (BEFORE Stage 2 Freeze)
- `G0` `OOF_200 >= 150/200 (75.0%)` (prevents vacuous `<= 4` loss check!).
- `DEV_SMOKE` per-tier band tripwire: Tier-1 `Pass@1 ∈ [1, 7] / 8` AND Tier-2 `Pass@1 ∈ [1, 7] / 8`.
- `DEV_SMOKE` `length_stopped <= 1/16` (`<= 6.25%` on `16`-task smoke; `<= 5.0%` on `64`-task Stage 2), `0` `<think>` tags emitted, `Search@6` raw distinctness `>= 90%`.
- `2`-step timing LoRA → `P_null` merge → BF16 blob → fresh-child reload parity **`0.0`** max abs logit diff PASS, AND `1.15×` projected Stage 2 GPU-s `<= 1,560s`.

### Stage 2 Pre-Registered Clauses & Total Verdict Precedence

1. **Clause 1 (Instrument, Band & Discovery Integrity):**
   - Stage 1a `144/144` refs (`<= 460` tok), `184/184` mutants (`E_RUST_HIDDEN_TEST_FAILED`), `9/9` red-team, all `3` kill-controls `<= 25%` (including `arm_0c` re-run on `G1` discovery buffer); `G0` `OOF_200 >= 150/200`; `G0` `DEV_TRAIN` `Pass@1 ∈ [10, 44]/64` (`[15.6%, 68.8%]`); `G0` `SHADOW_DEV_T1 ∈ [3, 27]/32` AND `SHADOW_DEV_T2 ∈ [3, 27]/32`; `>= 16` verified `Pass@1`-failed discoveries spanning `>= 6/8` families; `pre_update_discovery_nll >= 0.10` nats/token; `length_stopped <= 5.0%` on `arm_1_G0_base` and `arm_2_G1_pca_replay` (overall and per tier); `Search@4` raw distinctness `>= 90%`; `G0_AA` discordance `== 0/16`; `dropped_samples == 0`; `canonical_fallback_count == 0`; `teacher_calls == 0`; fresh-child SHA-256 & logit parity exact; `cum_gpu_secs <= 1,720s`.
2. **Clause 2 (Post-Merge Install & Merge Fidelity):**
   - `arm_2_G1_pca_replay` fresh-child greedy `Pass@1` install rate on its discovery tasks **`>= 50.0%`** AND `post_bf16_merge_discovery_nll < pre_update_discovery_nll`.
3. **Clause 3 (Statistically Significant First-Order Transfer `G1 > G0` on `SHADOW_DEV (64)`):**
   - On `N = 64` distinct tasks (task as sole sampling unit): exact paired two-sided McNemar **`p_2 < 0.05`** AND exact paired-difference 95% CI **`CI95_lo > 0.0`** (on `d_i = G1_i - G0_i ∈ {-1, 0, +1}`, paired Clopper-Pearson / exact permutation CI).
   - **Breadth & Non-Collapse:** `SHADOW_DEV_T1` net `>= 0` AND `SHADOW_DEV_T2` net `>= 0`; net-positive in **`>= 4/8` families**; **leave-one-family-out (LOFO)** net stays strictly `> 0` after dropping any single family.
4. **Clause 4 (Beats Verdict-Blind Verifier Ablation):**
   - `arm_2_G1_pca_replay > arm_3_G1_verifier_ablated` on `SHADOW_DEV (64)` (exact paired one-sided McNemar `p_1 < 0.05`).
5. **Clause 5 (Strict Pilot Retention Gate):**
   - `OOF_200`: **gross paired losses `<= 4/200` (`<= 2.0%`)** AND **net loss `<= 2/200` (`<= 1.0%`)** vs `G0_base`.
   - `DEV_TRAIN` in-domain coding retention: **`<= 1` regression** on `G0_base`'s already-solved `DEV_TRAIN` `Pass@1` tasks.

**Total Mutually Exclusive Verdict Map (Evaluated in Strict Precedence Order):**
1. `VOID_BUDGET_EXCEEDED` — hit `1,560s` hard bail cap before completion
2. `VOID_HARNESS_DEFECT` — any Stage 1a, truncation (`arm_1`/`arm_2`), distinctness, `G0_AA`, dropped-sample, or reload-parity failure
3. `VOID_RULE_SOLVABLE` — any of `arm_0a`, `arm_0b`, `arm_0c` `> 25%`
4. `VOID_DEV_BAND` — `G0` `OOF_200 < 150/200`, `DEV_TRAIN` outside `[10, 44]/64`, or `SHADOW_DEV` stratum outside `[3, 27]/32`
5. `VOID_LOW_DISCOVERY_SIGNAL` — `< 20` discoveries, `< 6/8` families, or `pre_update_discovery_nll < 0.15` nats/token
6. `FAIL_CLOSE_MERGE_COLLAPSE` — Clause 2 failed
7. `FAIL_CLOSE_RETENTION` — Clause 5 failed
8. `FAIL_CLOSE_VERIFIER_ABLATION` — Clauses 1, 2, 3, 5 passed, Clause 4 failed
9. `FAIL_CLOSE_NO_FIRST_ORDER_LIFT` — `G1 <= G0` net on `SHADOW_DEV`, or T1/T2 regression, or `< 4/8` family breadth / LOFO failure
10. `INCONCLUSIVE_UNDERPOWERED` — Clauses 1, 2, 4, 5 + positive net + breadth/LOFO passed, but `p_2 >= 0.05` or `CI95_lo <= 0`
11. `ADVANCE_TO_SPRINT22_RECURSION` — ALL Clauses 1–5 passed on this single training realization
