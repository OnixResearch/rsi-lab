# Sprint 20 Preregistration — Wave K2: Proof-Gated, Inherited Kernel-Rewrite Library RSI (`noble-lang @ 1821024b`)

- **Date:** 2026-12-01
- **Status:** Stage-0 Pre-GPU Preregistration (pending adversarial review by `underclass/claude-fable-5-2` & `underclass/gpt-6.2-astra` before implementation or GPU spend)
- **Scope Qualifier:** Standalone default-off experimental wave (`--enable-experiment`, `teacher_calls = 0`, `optimizer_updates = 0`, `campaign_alpha_spent = 0.0`). Tests **frozen-weight, artifact/library RSI** (evolving a persistent, Lean-verified kernel-rewrite library across generations on `x86_64` `noble-mem` + Lean 4.35 + `1 MiB` W^X `mmap`). Does **not** claim neural weight-level RSI and does **not** touch `VAL` or existing simulator campaign ledgers.
- **Pinned External Verification Substrate:** `OnixResearch/noble-lang @ 1821024b` (`GPU-HW-49`, strictly read-only, `noble_repo_writes = 0`), using `noble-gpu-lower`, pinned Lean 4.35.0 (`sha256 = f494cd9b0cbe5b85fe87ab98e31b4b1d2b3857db19db4acbfd5eb0c0af39380c`), `NobleMemSem.lean`, `X86_64MemSem.lean`, `X86_64LoopInv.lean`, and `X86_64Avx2Sem.lean`.

---

## 1. Scientific Question & Evolving Artifact

**Narrow Question:** *Given a frozen local open-weight proposer (`teacher_calls = 0`, `optimizer_updates = 0`), a typed kernel-rewrite interface, and an exogenous Lean 4.35 + W^X `mmap` verifier, does inheriting a first generation of proved-and-faster rewrite rules (`G1`) causally enable the same proposer to discover a strictly stronger second generation (`G2`) on unseen held-out kernels than an equally funded frozen `G0` parent can?*

**Evolving Persistent Artifact (`rewrite_lib_g{k}.json`):**
- `G0`: Empty verified rewrite library (`0` learned rules).
- `G1`: Content-addressed JSON library of Lean-proved, W^X-benchmarked rewrite rules discovered on `DEV_A`, **SHA-256 hashed and reloaded in a fresh process** with zero human edits.
- `G2`: Content-addressed JSON library produced by running the exact same proposer with `G1`'s inherited library on `DEV_B` (allowing composition/specialization of `G1` rules + discovery of new rules), **SHA-256 hashed and reloaded in a fresh process**.

---

## 2. Kernel Suite Design (`>= 4` Distinct Idiom Families, Real Headroom, Zero Overlap)

Every kernel is a valid `noble-mem` loop function (`PccMemFunction` supported directly by `noble-gpu-lower` + `X86_64LoopInv.lean`) with **measured `>= 1.5×` baseline headroom** (either `clang -O3 -march=native` or a scripted reference optimization achieves `>= 1.5×` over naive `Gen-0` on `1 MiB` W^X `mmap`; any kernel with `< 1.5×` headroom is excluded before freeze).

**Four Distinct Optimization Idiom Families** (preventing single-rule byte-set collapse):
1. **Family A (`byte_class_mask`):** Non-trivial byte-set / multi-range classification on `BufU8` (disjoint ASCII/protocol classes, range-shift folding `(b - lo) <=u (hi - lo)`, 64-bit bitmask-shift lifting, nibble dispatch).
2. **Family B (`branchless_ite_arith`):** Nested `Ite` (`if`/`yield`) conditional arithmetic & filtering inside `BufU8`/`BufWord64` loops where naive `Gen-0` uses multi-level branches, replaceable by branchless comparison/sign masks (`and`/`xor`/`sub`/`mul`).
3. **Family C (`algebraic_bitwise_fold`):** Redundant arithmetic/bitwise/shift expressions inside `BufWord64`/`BufU8` loops (strength reduction of multiplies/shifts, redundant XOR/OR/ADD/AND trees, loop-invariant subexpression factoring).
4. **Family D (`multi_acc_predicate_fusion`):** Multi-accumulator / `out_stats[0..3]` kernels where naive `Gen-0` recomputes overlapping predicates and branches independently per accumulator, vs fused shared intermediate masks + branchless updates.

**Strict Disjoint Splits (`0%` overlap in kernel IDs, predicate topology, or constant tuples; balanced evenly across Families A–D):**
- `DEV_SMOKE`: `8` kernels (`2` per family) — used ONLY for the Stage-1 `G0` live smoke + positive-control gate.
- `DEV_A` (`G0 → G1` discovery): `16` kernels (`4` per family).
- `DEV_B` (`G1 → G2` discovery): `16` kernels (`4` per family).
- `EVAL_FINAL` (single-use held-out test pool, untouched during `DEV_A`/`DEV_B` discovery & selection): **`24` kernels (`6` per family)**.

---

## 3. Dual Formal Soundness & Independent Confirmation Timing

Translation validation alone (`x86_64 ⊑ candidate_ssa`) is insufficient — every admitted rewrite and every accepted kernel must pass **all three** exogenous checks invoked directly by committed Rust code (zero uncommitted `/tmp` stage producers):

1. **Candidate-to-Spec Equivalence (`candidate_ssa ≡ spec_ssa`, `∀ n < 2^62`):**
   - Lean 4.35 proves loop-body step equivalence `∀ byte/word, acc: step_candidate = step_spec` (`bv_decide` / `rfl`, `0 sorryAx`, `0` library native axioms), lifted to arbitrary length `∀ n < 2^62` via `X86_64LoopInv.evalIterN_congr`.
2. **Emitted Machine-Code Translation Validation (`x86_64(.text) ⊑ candidate_ssa`, `∀ n < 2^62`):**
   - Invokes `noble-gpu-lower prove-mem-btv` + `verify-mem-pcc --proof-mode unbounded` with pinned `lean_binary_sha256`, anchored source closure, pinned `.olean` manifest, `0` library native axioms, `0 sorryAx`, `0` `E_PCC_LEAN_UNAVAILABLE`.
   - Red-team verification executes all `19` hostile attacks and asserts **exact equality** between `observed_error_code` and `expected_error_code` (never generic `"REJECTED"`).
3. **Two-Phase `1 MiB` W^X `mmap` Timing (Selection vs. Fresh Confirmation):**
   - Every candidate passing (1) and (2) is timed via zero-`dlopen` strict W^X `mmap` (`21` alternating rotating-order trials × `32` reps, `CLOCK_MONOTONIC_RAW`, full `1 MiB` bit-exact oracle + intact `64 B` guard bands) alongside `Gen-0` and `clang -O3 -march=native`.
   - **Confirmation separation:** Selection picks the fastest candidate per kernel using timing pass 1; final admission & reported speedups come strictly from a **fresh independent confirmation timing pass 2** (`paired CI95_lo > 1.0×`). Unsolved/failed kernels are scored as `Gen-0` (`1.00×`) fallback.

---

## 4. Typed Rewrite Proposal Interface & Token/Sampling Hygiene

To prevent Sprint 19 `K1`'s `97/120` mid-function truncation and `49/120` greedy duplicates:
- **Typed Rewrite Plan Output (not free-form full-file serialization):** The frozen local proposer (`Inkling-2-Mini` `26.4B/3.4B` active or `Qwen3-8B` dense, selected once on `DEV_SMOKE` — exact model & parameter count logged) emits a compact JSON/DSL **rewrite recipe** (`apply_rules: [rule_id, ...]` and/or `new_loop_body_ops: [...]`) that deterministic Rust lowers into well-formed `noble-mem` SSA.
- **Generous Matched Token Caps:** `max_think_tokens = 512`, `max_answer_tokens = 512` (identical across every phase, generation, and control arm — single shared eval/decode function, unit-tested!).
- **Seeded Non-Zero Sampling:** Temperature `T = 0.6`, `top_p = 0.95` with deterministic per-(task, attempt) seeds so every multi-attempt sweep achieves **`>= 90%` distinct raw outputs** per kernel.
- **Full Raw Logging:** Every attempt logs raw think/answer text, `think_tokens`, `answer_tokens`, `think_stop_reason`, `answer_stop_reason`, `extract/lower/lean_equiv/lean_btv/wx_timing` status, and wall-clock GPU + Lean seconds.

---

## 5. Pre-Registered Gates & Stop Rules (Zero Gate Loosening)

| Gate | Requirement | Failure Action |
|---|---|---|
| **G0 — Stage-1 Live Smoke & Positive Control (`<= 90s` GPU, before freeze)** | On `DEV_SMOKE` (`8` kernels): (a) scripted positive-control rewrites pass exact live `extract → lower → Lean equiv → Lean unbounded BTV → W^X mmap → CI95_lo > 1.0×` on `>= 7/8` (`>= 87.5%`) kernels; (b) length-stop `<= 5%` on **both** think and answer channels; (c) `>= 90%` distinct raw outputs per kernel; (d) `19/19` red-team exact `E_PCC_*` code equality; (e) `0` `E_PCC_LEAN_UNAVAILABLE`. | **`VOID_HARNESS_DEFECT`** — fix harness before freezing or running full experiment. |
| **G1 — Rule-Solvability Kill-Control** | Deterministic byte-set→bitmask rewriter (`arm_det_rewriter`) solves **`<= 25%`** (`<= 6/24`) of `EVAL_FINAL` (and `<= 25%` of `DEV_A`/`DEV_B`). | **`VOID_RULE_SOLVABLE`** — redesign suite idioms before running LLM arms. |
| **G2 — DEV Floor & Ceiling Band (before touching `EVAL_FINAL`)** | Empty-store `G0` proposer proves-and-speeds **`4–11 / 16` (`25%–69%`)** on `DEV_A`. | Outside band → **STOP & CLOSE LINE** (floor or ceiling; do not spend `EVAL_FINAL`). |
| **G3 — Causal Multi-Generation Inheritance (`EVAL_FINAL`, `N = 24`)** | Compare 5 **matched-total-budget** arms (charging discovery, rejected proposals, Lean proofs, selection, and timing equally): (1) `Gen-0`, (2) `arm_det_rewriter`, (3) **`arm_frozen_gen0_matched_budget`** (causal fork: same total budget using `G0`'s empty library), (4) **`arm_shuffled_lib_control`** (same prompt/library size with mismatched/shuffled rules + verbatim-DEV echo), (5) `Gen-1` & `Gen-2`. | Require ALL for **`ADVANCE_ARTIFACT_RSI`**: `G1` beats `G0` (`>= +3/24` proved-faster & paired geomean `>= 1.25×`), `G2` beats `G1` (`>= +3/24` proved-faster & paired geomean `>= 1.25×`), `G2/G0 >= 1.50×`, AND `G2` beats `arm_det_rewriter`, `arm_frozen_gen0_matched_budget`, and `arm_shuffled_lib_control` (one-sided exact paired family-stratified test, Holm-Bonferroni family-wise `α = 0.05`). |
| **G4 — Soundness & Budget Custody** | `0` `E_PCC_LEAN_UNAVAILABLE`, `0 sorryAx`, `0` library native axioms, `0` guard/oracle regressions across every admitted artifact; per-generation GPU runtime `< 1,560s` (`< 1,800s` cap) on DGX Spark GB10 + `linux-host-b` Lean 4.35. | Any soundness violation immediately voids the wave. |

**Hard Stop Rule:** If `G2` fails on `DEV_A` for the calibrated local proposer, or if `G2` fails to beat `arm_frozen_gen0_matched_budget` on `EVAL_FINAL`, record honest closure (`NO_ADVANCE_STOP`) — do not relaunch under a renamed harness.
