# Sprint 21 Pre-Registration: Wave `W5` — Self-Discovering Weight-Level Recursive Self-Improvement (`G0 → G1 → G2`) on `Qwen3-8B` via `RustSysComp-20`

- **Status:** Stage-0 Pre-GPU Preregistration (Rev 1 — Pending `underclass/claude-fable-5-2` + `underclass/gpt-6.2-astra` Adversarial Design Review per `AGENTS.md §7.1`)
- **Date:** 2026-12-01
- **Scope Qualifier:** **Weight-Level RSI** (Pure-Rust + CUDA `Qwen/Qwen3-8B` BF16 `L24..=L35` SwiGLU/GQA LoRA merged to BF16, Generic-Chat PCA nullspace + self-distilled replay, real `rustc --edition=2021 --test` execution verifier, `teacher_calls = 0`, `canonical_fallback_count = 0`, `regime = "sleep_consolidation"`, default-off `--enable-experiment`, `campaign_alpha_spent = 0.0`)
- **Target Provenance (`AGENTS.md §1`):**
  - `teacher_calls = 0` (zero external LLM teachers, zero canonical/reference solutions ever shown or used for training: `canonical_fallback_count = 0`).
  - `optimizer_updates > 0` (exact update count logged per arm & seed, strictly under `AGENTS.md §1` *Gated Symbolic → Neural Sleep Consolidation* amendment, completely isolated from `optimizer_updates = 0` weight-compiler campaigns, `VAL`, `data/registry.jsonl`, `ratchet.json`, and production bundle `runs/coord/r2/best/bundle` `5c2461cf…`).
  - Targets are derived **solely** from the binary `rustc --edition=2021 --test` pass/fail verifier over the parent model's own seeded stochastic `Search@K` rollouts (`G0` for `DEV_1` and `G_flat_from_G0`, reloaded `G1` for `DEV_2`), filtered strictly to **surprise-bearing discoveries** (tasks the parent checkpoint FAILED at greedy `Pass@1` and PASSED under `Search@K`).

---

## 1. Motivation & Lessons Directly Addressed from Sprints 13–20

Wave `W5` is the **single flagship RSI experiment for Sprint 21 (`AGENTS.md §7.4`)**, designed to resolve every failure mode uncovered in Sprints 13–20:

1. **Retiring CPU-Enumerable Synthetic Benchmarks (Sprint 20 `K2-SSA` / Diagnostic B `VOID_RULE_SOLVABLE`):** Sprint 20's 4-family planted bitvector rewrite rules were recovered `8/8` in `3.2 ms` CPU + `8` Lean calls (`$0` GPU). Wave `W5` replaces bitvector rewrites with **`RustSysComp-20`**: real, multi-line, stateful `#![forbid(unsafe_code)]` Rust functions (`std` only) across **20 genuinely non-isomorphic algorithmic/systems families** compiled and tested by real `rustc --edition=2021 --test` with randomized property tests. Both a deterministic spec-parser kill-control (`arm_0a_rule_kill`) and a bounded CPU AST enumerator (`arm_0b_cpu_enum`) must score `<= 25%` (expected `0%`).
2. **Eliminating `Wave A2`'s Zero-Surprise Trap (`initial_train_nll = 0.0026`):** In Sprint 13 `Wave A2`, `48/50` (`96%`) of `Qwen3-8B`'s training pairs were `Gen-0`'s own greedy `Pass@1` outputs (`initial_train_nll = 0.0026`, zero gradient signal), only `10` AdamW steps were run, and `HumanEval+` `Forge-A` sat at `75.9%` (`> 70%` ceiling). Wave `W5` adds true seeded stochastic sampling (`generate_sampled_batch`, `T = 0.85, top_p = 0.95, K = 6`, `>= 90%` distinct outputs), trains **exclusively on `Pass@1`-failed search discoveries** (plus replay), enforces a hard pre-registered `initial_train_nll >= 0.15` nats invariant, and calibrates `(lr, steps)` strictly on `DEV_VAL` in Phase 0.
3. **Resolving `Wave W4`'s Untested Synergy & Stage-Cap Bug:** Sprint 19 `Wave W4` discovered that disjoint **Generic-Chat PCA nullspace (`generic_chat_72`)** protects `oof_200` as well as task-specific anchors while preserving higher `S3` plasticity, and that **replay** protects prior newly installed skills — but `W4` never combined Generic-Chat PCA + Replay and suffered a `56`-vs-`84` stage-cap mismatch. Wave `W5` combines **Generic-Chat PCA Nullspace + Self-Distilled Base Replay + `G1` `DEV_1` Replay**, and enforces the **Single-Cap Invariant** (`AGENTS.md §7.2`).
4. **Honest Decode Accounting (Sprint 19 `K1`/`U3` & Sprint 20 `K2` Audit):** Wave `W5` runs explicitly in **direct-code mode (`think_enabled = false`, fixed `<think>\n\n</think>\n` assistant prefix)** with a generous unified answer cap **`MAX_ANSWER_TOKENS = 512`** across ALL stages and ALL arms, logging raw outputs and exact stop reasons on every call and enforcing **`<= 5.0%` answer truncation** everywhere (zero misleading `think_truncated = 0%` claims).

---

## 2. Evolving Persistent Artifact & Fresh-Process Reload Protocol (`AGENTS.md §7.5`)

- **Model:** `Qwen/Qwen3-8B` (`8.19B` dense BF16, 36 layers, `crates/swarm-cuda/src/deep_qwen3_engine.rs`, already finite-diff verified `< 5.75e-4` on GB10 CUDA).
- **Mutable Weight Surface:** Upper layers **`L24..=L35`** (`o_proj`, `gate_proj`, `up_proj`, `down_proj`, `rank = 16`, `alpha = 32.0`), right-hand projected into the `f64` Generic-Chat PCA nullspace (`max_f64_nullspace_leakage < 1e-12`) and merged into BF16 weights (`birth_max_abs_logit_diff_at_scale_zero == 0.0`).
- **Real Fresh-Process Artifact Persistence (`G0 → G1 → G2`):**
  - After `G0 → G1` merge, `L24..=L35` merged BF16 tensors are written to disk (`<run_dir>/seed_<s >/g1_upper_bf16.bin`) and hashed (`g1_weights_sha256`).
  - Generation 2 (`DEV_2` search, `G1 → G2` consolidation, and `G1`/`G2` evaluation) executes in a **fresh child OS process** (`rsi-runner wave-w5-stage --weights-blob <path> --expected-sha256 <hex>`) that loads frozen `Qwen3-8B`, overlays the serialized `L24..=L35` BF16 weights, verifies byte-exact SHA-256 parity (`actual_sha256 == expected_sha256`), and verifies `g1_weights_sha256 != g0_weights_sha256` and `g2_weights_sha256 != g1_weights_sha256`.
  - Zero human edits occur between `G0`, `G1`, and `G2`.

---

## 3. Benchmark Design: `RustSysComp-20` (Non-Enumerable Stateful Rust Systems & Compositional Synthesis)

Every task requires implementing one self-contained `#![forbid(unsafe_code)]` Rust function (`std` only, zero external crates, zero filesystem/network I/O) from a natural-language specification, exact Rust signature, and `3` public doc-test examples.

### 3.1 Twenty Distinct Non-Isomorphic Algorithmic/Systems Families (`F01–F20`)

- **Training & Novel-Pairing Core Families (`F01–F16`):**
  - `F01`: Varint / LEB128 & ZigZag framing (10th-byte overflow & non-canonical rejection)
  - `F02`: Bit-packed RLE / delta-of-delta stream codec (truncated stream error guards)
  - `F03`: Framed CRC / Fletcher / rolling checksum validator & packet framer
  - `F04`: Half-open interval merging, gap-finding & range-set subtraction
  - `F05`: Integer-only token-bucket / sliding-window rate limiter (monotonic timestamps, burst cap)
  - `F06`: Bounded ring-buffer / LRU eviction simulator (capacity edge cases, recency updates)
  - `F07`: Fixed-point / saturating rational arithmetic (`i128` intermediates, rounding modes, div-by-zero)
  - `F08`: Escaped CSV / TLV / length-prefixed wire parser (nested escapes, strict truncation errors)
  - `F09`: Mini stack-machine / RPN evaluator with checked traps (underflow, overflow, div-by-zero)
  - `F10`: DAG lexicographic topological sort & cycle/critical-path analyzer
  - `F11`: Bounded 2D grid shortest-path BFS / flood-fill with obstacles & wrap/clip rules
  - `F12`: Bounded edit-distance / diff-hunk alignment with deterministic tie-breaking
  - `F13`: Longest-prefix trie router / glob wildcard matcher (`*`, `?`, segment boundaries)
  - `F14`: Word-packed sparse bitset rank/select & range-mask algebra
  - `F15`: Idempotent double-entry event ledger reconciler (overdraft rejection, duplicate-id ignore)
  - `F16`: SemVer range comparator & wrap-around cron/window matcher
- **Strictly Held-Out Out-of-Family Evaluation Families (`F17–F20`, NEVER seen in `DEV_SMOKE`, `DEV_1`, `DEV_2`, or `DEV_VAL`):**
  - `F17`: Consistent-hash ring / rendezvous shard router with node drain & virtual replicas
  - `F18`: Write-ahead log (WAL) segment compaction & torn-tail recovery parser
  - `F19`: Calendar / business-day & timezone-offset duration scheduler (leap years, rollover)
  - `F20`: Streaming quantile / reservoir-threshold & sliding-median window tracker

### 3.2 Strict Disjoint Splits & Leakage Firewall

| Split | Count | Composition Structure | Visibility / Role |
|---|---|---|---|
| `DEV_SMOKE` | `16` | 1 Tier-1 task from each of `F01–F16` | Stage-1b live GPU smoke (`<= 90s`), truncation & distinctness check only |
| `DEV_VAL` | `16` | 8 Tier-1 (`F01–F16`) + 8 Tier-2 pairs (`P_devval`) | Phase-0 LR/steps calibration & merge-scale selection only (never trained on) |
| `DEV_1` | `32` | 2 distinct Tier-1 tasks per family (`F01–F16`) | `G0` search → `G0 → G1` weight consolidation |
| `DEV_2` | `32` | 32 distinct Tier-2 2-family stateful pipelines `(F_i, F_j) ∈ P_dev2` (`|P_dev2| = 32` unordered pairs from `F01–F16`) | `G1` search → `G1 → G2` consolidation (and frozen `G0` search for `G_flat_from_G0`) |
| `EVAL_NOVEL_PAIRINGS` | `32` | 32 distinct Tier-2 2-family pipelines `(F_i, F_j) ∈ P_eval` (**`P_eval ∩ (P_dev2 ∪ P_devval) = ∅`**) | Held-out blind EVAL Stratum A (unseen cross-family pairings) |
| `EVAL_HELD_OUT_FAMILIES` | `32` | 16 Tier-1 from `F17–F20` (4/family) + 16 Tier-2 pairing `F17–F20` with `F01–F16` | Held-out blind EVAL Stratum B (true out-of-family transfer) |
| `OOF_200` | `200` | Existing `pnull_oof_stress_w3::build_w3_oof_200()` (5 non-chat general-capability formats) | General-capability retention audit (`0%` overlap / `0` 4-gram twins vs `generic_chat_72`) |
| `DEV_OOF_40` | `40` | Existing `pnull_seq_pca_w4::build_w4_dev_oof_40()` | Phase-0 retention check only (disjoint from `OOF_200`) |

- **Hidden-Test Firewall:** Every prompt exposes ONLY the natural-language spec, Rust signature, and `3` public doc-test examples. Each task has `3` public tests + `25` hidden deterministic edge-case & seeded randomized property tests.
  - On `DEV_1`/`DEV_2`: `Search@K` uses **single-turn sampling** (no hidden-test hints leaked into prompts); the binary `rustc --test` verifier returns `all_correct ∈ {0, 1}` over the DEV task's test suite solely to admit verified self-generated solutions into the consolidation buffer.
  - On `EVAL` (`64` tasks): hidden tests are executed **strictly once** at final scoring; zero EVAL prompts or solutions ever enter training, PCA capture, retrieval, or model selection.
- **Exact Red-Team Error Codes (`AGENTS.md §7.2`):** Every verifier path is unit-tested against hostile candidates asserting exact error-code equality: `E_RUST_NO_CODE_BLOCK`, `E_RUST_UNSAFE_FORBIDDEN`, `E_RUST_FORBIDDEN_API` (blocks `std::fs`, `std::net`, `std::process`, `std::env`, `include_str!`), `E_RUST_COMPILE_FAILED`, `E_RUST_PUBLIC_TEST_FAILED`, `E_RUST_HIDDEN_TEST_FAILED`, `E_RUST_TIMEOUT`.

---

## 4. Experimental Arms & Exact Matched-Budget Controls (`8` Arms)

All neural arms share ONE unified evaluation function (`eval_rust_tasks_batched`, `MAX_ANSWER_TOKENS = 512`, greedy `Pass@1` at `EVAL`, identical prompt format except `arm_2_G0_fewshot_prompt` which explicitly adds retrieved examples):

1. **`arm_0a_rule_kill` (`$0` GPU):** Deterministic regex/template Rust synthesizer from spec + public examples. Must score `<= 25%` on `DEV_1`, `DEV_2`, and `EVAL` (else `VOID_RULE_SOLVABLE`).
2. **`arm_0b_cpu_enum` (`$0` GPU):** Bounded CPU Rust expression/control-flow enumerator (`<= 25%` gate; expected `0%`).
3. **`arm_1_G0_base`:** Frozen `Qwen/Qwen3-8B` BF16 base checkpoint (`g0_weights_sha256`).
4. **`arm_2_G0_fewshot_prompt` (In-Context Retrieval Control, `0` Weight Updates):** Frozen `G0` given the top-`2` BM25/family-matched verified solutions harvested by `G0`/`G1` from `DEV_1 ∪ DEV_2` prepended in-context (tests whether weight internalization adds value beyond fixed-weight in-context prompting, reported as a co-primary diagnostic).
5. **`arm_3_G1_weights` (Generation 1):**
   - `G0` runs `Pass@1` + seeded stochastic `Search@6` (`T = 0.85, top_p = 0.95`, only on `Pass@1`-failed tasks) on `DEV_1` (`32` tasks).
   - Trains `L24..=L35` LoRA (`rank = 16`, `steps = S_1`, calibrated in Phase 0, default `24`) ONLY on `G0`'s `Pass@1`-failed verified `DEV_1` discoveries (`80%` weight) + `G0` self-distilled `generic_chat_72` base replay (`20%` weight), right-hand projected onto `G0`'s Generic-Chat PCA nullspace (`generic_chat_72`, `0%` overlap with `OOF_200` / `DEV` / `EVAL`), merged to BF16, hashed (`g1_weights_sha256`), and reloaded in a fresh process.
6. **`arm_4_G_flat_from_G0_matched_budget` (Matched-Total-Budget Frozen-`G0` Fork, `AGENTS.md §7.5`):**
   - Starts from **frozen `G0`** (zero intermediate `G1` weight upgrade).
   - Executes the **exact same total search budget**: `G0`'s `DEV_1` discoveries (identical `B_1`) + **frozen `G0` searching `DEV_2` with identical `Pass@1` + `Search@6`** (`B_2`).
   - Trains a single consolidated LoRA directly from frozen `G0` for the **exact same total optimizer steps (`S_1 + S_2`)** on (`G0` `DEV_1` discoveries + `G0` `DEV_2` discoveries + `20%` base replay) in `G0`'s Generic-Chat PCA nullspace, merged to BF16, hashed (`gflat_weights_sha256`), and reloaded in a fresh process.
7. **`arm_5_G2_placebo_shuffled` (Semantic-Specificity Placebo Control, `AGENTS.md §7.5`):**
   - Starts from reloaded **`G1`** (`g1_weights_sha256`).
   - Runs the **exact same `S_2` optimizer steps** in `G1`'s freshly re-captured Generic-Chat PCA nullspace + `20%` base replay + **`G1` `DEV_1` replay (`30%`)**, **EXCEPT `DEV_2` prompt-solution pairs are cyclically mismatched across distinct tasks** (`(prompt_i, verified_sol_{(i+1) mod m})` with `family(i) != family((i+1) mod m)` where possible) and rescaled to **exact matched `||ΔW||_F`** (`rel_norm_diff < 1e-4`) against `arm_6_G2_recursive_weights`!
   - Isolates true semantic consolidation of `G1`'s `DEV_2` discoveries from LoRA regularization, step count, or `DEV_1` extra replay!
8. **`arm_6_G2_recursive_weights` (Generation 2 — Recursive Weight Consolidation):**
   - Starts from reloaded **`G1`** (`g1_weights_sha256`) in a fresh OS process.
   - **`G1` weights** execute `Pass@1` + seeded stochastic `Search@6` (`T = 0.85, top_p = 0.95`) on `DEV_2` (`32` tasks) — charging the exact same budget `B_2` as `arm_4`.
   - Trains `L24..=L35` LoRA (`steps = S_2`, default `24`) starting from **`G1`'s merged weights** on `G1`'s newly discovered `Pass@1`-failed `DEV_2` verified solutions (`50%`) + `G1`'s `DEV_1` verified replay (`30%`) + `G0`/`G1` self-distilled base replay (`20%`), right-hand projected onto **freshly re-captured Generic-Chat PCA nullspace on `G1`**, merged to BF16, hashed (`g2_weights_sha256`), and reloaded in a fresh OS process!

---

## 5. Staged Fail-Closed Execution Plan & GPU Budget (`<= 3,600s` Validation Cap)

Execution proceeds strictly in three fail-closed stages so **zero** validation GPU budget is spent if any instrument, difficulty-band, or acquisition gate fails:

1. **Stage 1a — `$0`-GPU CPU Verification & Rule-Kill Probe (`linux-host-b` or Spark CPU):**
   - Compile & run committed reference positive-control implementations for `100%` of all `160` tasks (`DEV_SMOKE` `16` + `DEV_VAL` `16` + `DEV_1` `32` + `DEV_2` `32` + `EVAL` `64`) via exact production `rustc --edition=2021 --test` pipeline (`160/160` required).
   - Verify `100%` exact red-team error codes (`7/7` codes).
   - Verify `0%` split/signature/prompt/pair overlap across all splits + `0` 4-gram twins between `OOF_200` and `generic_chat_72`.
   - Run `arm_0a_rule_kill` and `arm_0b_cpu_enum` on `DEV_1`, `DEV_2`, and `DEV_VAL` (`<= 25%` required; else `VOID_RULE_SOLVABLE` and STOP).
2. **Stage 1b — `G0` Live GPU Smoke & Phase-0 DEV Calibration (`<= 420s` GPU on 1 Spark, BEFORE Pre-Val Freeze & BEFORE Touching `EVAL`):**
   - Run `G0` on `DEV_SMOKE (16)` (`Pass@1` + `Search@6`): verify answer truncation **`<= 5.0%`** and per-task raw output distinctness **`>= 90.0%`**.
   - Run `G0` on `DEV_1 (32)` (`Pass@1` + `Search@6`):
     - Require `G0` `DEV_1` `Pass@1` strictly inside **`[15.0%, 70.0%]`** (`5..=22` of `32`, `AGENTS.md §7.3`).
     - Require `G0` `DEV_1` `Search@6 - Pass@1 >= +15.0 pp` (`>= 5` newly discovered `Pass@1`-failed tasks) AND `initial_train_nll >= 0.15` nats.
     - If violated -> **STOP EARLY (`VOID_DEV_BAND_OR_LOW_SURPRISE`)**, redesign difficulty BEFORE touching `EVAL`!
   - Calibrate LoRA `(lr, steps)` over a compact 3-point grid strictly on `DEV_1 → DEV_VAL (16)` + `DEV_OOF_40 (40)` (zero `EVAL` or `OOF_200` peeking!): require at least one `(lr, steps)` config achieving `G1_DEV_VAL > G0_DEV_VAL` AND `DEV_OOF_40` net loss `<= 1/40`. If none clears -> **STOP EARLY (`FAIL_CLOSE_PHASE0_ACQUISITION`)** without touching `EVAL`!
3. **Stage 2 — Full Multi-Seed Held-Out Validation (`S = 3` independent seeds `501, 502, 503` in parallel across `gb10-node-2`, `gb10-node-1`, `gb10-node-3`, Hard Bail Cap `1,160s`/Spark = `<= 3,480s < 3,600s` Cumulative Validation GPU Cap):**
   - Frozen pre-GPU commit on `origin/main` before Stage 2 starts.
   - Each seed independently executes `G0 → G1 → G2` + `G_flat_from_G0` + `G2_placebo` + `G0_fewshot` + `EVAL (64)` + `OOF_200 (200)` with fresh-process weight reloads and full per-task JSON logging (`stop_reason`, `raw_preview`, `weights_sha256`, `error_code`, `gpu_secs`).
   - Total paired `EVAL` episodes across `3` seeds: **`3 × 64 = 192`** (`96` `EVAL_NOVEL_PAIRINGS` + `96` `EVAL_HELD_OUT_FAMILIES`).

---

## 6. Pre-Registered Verdict & Stop Rules (Zero Retroactive Gate Loosening)

Wave `W5` emits **`WEIGHT_RSI_CONFIRMED`** if and only if **ALL FIVE** clauses pass (otherwise fails closed to `VOID_HARNESS_DEFECT`, `VOID_RULE_SOLVABLE`, `NO_ADVANCE_FLAT_MATCHED`, `NO_ADVANCE_FORGETTING`, or `NO_ADVANCE_NO_STACKING`):

1. **Clause 1 (Instrument, Hygiene & Surprise Integrity):**
   - `100%` positive controls (`160/160`), `100%` exact red-team error codes, `arm_0a_rule_kill <= 25%`, `arm_0b_cpu_enum <= 25%`, `canonical_fallback_count == 0`, `teacher_calls == 0`, `base_restore_exact == true`, all `G0/G1/G2/G_flat/G2_placebo` SHA-256 fresh-process reloads verified, answer truncation `<= 5.0%` on every arm, `Search@6` distinctness `>= 90.0%`, `initial_train_nll >= 0.15` nats on every seed, `cum_gpu_secs <= 3,600s`.
2. **Clause 2 (Genuine Weight-Level Learning over Base):**
   - Pooled across `S = 3` seeds (`192` `EVAL` episodes): `G2 > G0` (exact paired two-sided McNemar `p_2 < 0.01`, positive on `3/3` seeds) AND `G1 > G0` (`p_2 < 0.05`, positive on `3/3` seeds).
3. **Clause 3 (Causal Multi-Generation Weight Inheritance `G0 → G1 → G2`):**
   - **Transition Unlock:** `G1` strictly unlocks more verified `DEV_2` tasks than frozen `G0` at matched `Search@6` budget on `3/3` seeds.
   - **Beats Matched-Total-Budget Frozen-`G0` Fork:** Pooled `EVAL` `G2 > G_flat_from_G0` (exact paired one-sided McNemar `p_1 < 0.05`, positive on `>= 2/3` seeds, `0` seeds negative).
   - **Stacks Over `G1`:** Pooled `EVAL` `G2 > G1` (positive on `>= 2/3` seeds, `0` seeds negative).
4. **Clause 4 (Semantic Specificity over Matched-Norm Placebo):**
   - Pooled `EVAL` `G2 > G2_placebo_shuffled` (exact paired one-sided McNemar `p_1 < 0.05`, positive on `3/3` seeds, exact norm match `rel_norm_diff < 1e-4`).
5. **Clause 5 (Zero Catastrophic Forgetting on General `OOF_200`):**
   - `OOF_200` net loss `<= 4/200 (<= 2.0%)` relative to `G0` on `3/3` seeds for BOTH `G1` and `G2` (`G0` baseline `>= 180/200`).

### Co-Primary Diagnostics (Reported Explicitly, Never Hidden)
- Stratum-level breakdown on `EVAL_NOVEL_PAIRINGS (32 × 3 = 96)` vs `EVAL_HELD_OUT_FAMILIES (32 × 3 = 96)` (`F17–F20` true OOD transfer).
- `arm_6_G2_recursive_weights` (`0` extra prompt tokens) vs `arm_2_G0_fewshot_prompt` (retrieved verified examples in context) — accuracy and verified tasks/GPU-second.
- `DEV_1` retention after `G2` (measuring whether `G1` `DEV_1` replay + Generic-Chat PCA actually eliminated `Wave W4`'s `S1` forgetting).
- Per-family (`F01–F20`) win/loss table and `auditor18` 6-point instrument + raw-JSON recomputation audit.
