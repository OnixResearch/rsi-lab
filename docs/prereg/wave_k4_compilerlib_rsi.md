# Stage-0 Preregistration: `Wave K4-CompilerLib-RSI` (Counterexample-Guided Verified Multi-Generation `noble-ssa/0` Rewrite-Library RSI via Rust `compiler-lab` Cranelift JIT `-O3`)

- **Wave ID:** `Wave K4-CompilerLib-RSI` (Pillar 1 of the Rising-Tide RSI Trilogy)
- **Date:** 2026-12-05
- **Regime:** Standalone default-off **Artifact/Library RSI** (`--enable-experiment`, `teacher_calls = 0`, `optimizer_updates = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle untouched; `0.000` neural weight drift / `100%` retention by construction).
- **Model & Endpoint:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1`, `http://192.0.2.10:8101/v1`).
- **Target Provenance:** Exogenous 256-vector exact BitVec64 rule equivalence verifier (boundary + adversarial bitmasks + deterministic 64-bit random vectors, emitting exact failing 64-bit counterexamples `(env, lhs_val, rhs_val)` on `E_RULE_UNSOUND`) + compiled Rust **`compiler-lab noble-ssa-diff --opt-level speed`** (Cranelift `-O3` native `x86_64` `machine_inst_count_opt` `I_x86` & `semantic_equivalent == True` with `0` discrepancies on **100%** of evaluated outputs).
- **Zero Co-Designed LHS Extractor:** `Nemotron-3.5-30B` receives ONLY the full `noble-ssa/0` function + its lossless full-function S-expression AST + current Cranelift `I_x86` count — never verbatim oracle sub-pattern LHS extractions or family labels.

---

## 1. Root-Cause Fixes from `Wave K3` (`HOLD_INVESTIGATE`, `74-wave-k3-compilerlib-rsi-hold-investigate.adoc`)

Wave K3 achieved `0` Cranelift `-O3` discrepancies and up to `1.343×` real native `x86_64` speedup (`6/6` seeds over `L1` and `K_enum`), but withheld `ARTIFACT_LIBRARY_RSI_CONFIRMED` for three concrete, fixable reasons:

1. **Insufficient `G1` Hop-1 Coverage (`1.026×` -> `L_flat 1.188× > L2_recursive 1.154×`):**
   - *Fix:* **Verifier-Feedback Counterexample Repair Loop (100% Equal-Budget Matched Across ALL Arms).** Every task sample executes a fixed `1 + max_repair_turns` (= `2`) LLM calls: Turn 1 proposes 3–5 BitVec64 rules; Turn 2 receives the exact failing 64-bit counterexamples `(env, lhs_val, rhs_val)` from `E_RULE_UNSOUND` (or exact `E_*` parse/no-shrink diagnostics, or a verified-so-far refinement prompt when all Turn-1 rules passed). Every arm (`L1_recursive`, `L2_recursive`, `L1_union_fresh_B`, `L2_placebo_parent`, `L_flat`) receives the **identical** Turn-1 + Turn-2 counterexample loop and **exact same total LLM call count** (`48` calls/seed for `L1 + L2`, `48` for `L_flat`, `48` for `L1 + fresh_B`, `48` for `L1 + placebo_B`, enforced fail-closed by `E_BUDGET_MISMATCH`).
2. **Hop-1 Regression Trap in `k3_mba_2or_mux` (`Oracle_Hop1 = 0.698×`):**
   - *Fix:* Replaced `k3_mba_2or_mux` (where Cranelift ISLE collapsed the inner `(or (and u v) (and u (not v)))`) with `k4_mba_2or_mulcomp` (`_mba_add_mul2or((mul u v), (mul u (sub 1 v)))`, Hop-1 `1.387×` -> Full `3.858×`). Stage 1a now strictly requires **`Oracle_Hop1 > 1.00×` AND `Oracle_Hop1 solve_rate == 0.0%` on ALL `6/6` families**, **`Oracle_Full >= 2.50×`** overall (`~3.00×`), **every family `>= 1.50×`** (`100.0%` `36/36` solved), **Hop-2 strictly beating Hop-1 on ALL `6/6` families**, and **`K_enum = 1.000×` (`0.0%` solved)**.
3. **Slice Truncation (`11.1% > 5%`) & `1` Raw Think Token ID (`12`/`13`):**
   - *Fix:* Unified `K4_UNIFIED_MAX_TOKENS = 2048` across ALL stages and turns (single-cap invariant, unit-tested), concise `<= 2` `// CHECK` lines (`<= 60` words), explicit `"stop": ["END_RULES"]`, `"return_token_ids": True`, `"chat_template_kwargs": {"enable_thinking": False}`, and `24` calls per slice (`dev_per_family = 2`, `12` tasks × `2` turns), audited strictly per-slice (`max_trunc_rate <= 5%` on EVERY slice, `0` raw think token IDs `12`/`13`, `distinct_ratio >= 90%`).

---

## 2. Benchmark & Split Specification (`6` Distinct 2-Hop Cranelift-`-O3`-Blind Families)

| Family | Hop-1 Identity (Planted Oracle — Never Shown) | Hop-2 Identity (Unlocked Only After Hop-1 Residualization) |
|---|---|---|
| `k4_mba_2or_mulcomp` | `(sub (mul (or $x $y) 2) (xor $x $y)) -> (add $x $y)` | `(add (mul $x $y) (mul $x (sub 1 $y))) -> $x` |
| `k4_mba_or2_mulnot` | `(sub (add (or $x $y) (or $x $y)) (xor $x $y)) -> (add $x $y)` | `(add (mul $x $y) (mul $x (not $y))) -> (neg $x)` |
| `k4_mba_sub_succ` | `(sub (xor $x $y) (shl (and (not $x) $y) 1)) -> (sub $x $y)` | `(sub (mul $x (add $y 1)) (mul $x $y)) -> $x` |
| `k4_mba_sub2_pred` | `(sub (mul (and $x (not $y)) 2) (xor $x $y)) -> (sub $x $y)` | `(sub (mul $x $y) (mul $x (sub $y 1))) -> $x` |
| `k4_demorgan_to_2or` | `(and (or $x $y) (not (and $x $y))) -> (xor $x $y)` | `(sub (shl (or $x $y) 1) (xor $x $y)) -> (add $x $y)` |
| `k4_mba_disj_xor` | `(sub (and $x (not $y)) (and (not $x) $y)) -> (sub $x $y)` | `(sub (add $x $y) (shl (and $x $y) 1)) -> (xor $x $y)` |

- **Splits (0% overlap):**
  - `DEV_A (N = 12, 2/family)`: 1-hop curriculum (`variant_base = 10`).
  - `DEV_B (N = 12, 2/family)`: 2-hop compositional DAGs (`variant_base = 50`).
  - `EVAL_FINAL (N = 36, 6/family)`: Sealed held-out 2-hop compositional DAGs (`variant_base = 800`, zero trajectory/task inspection during discovery).
- **GPU Budget (`S = 6` seeds):** `5` proposer slices/seed (`24 + 24 + 24 + 24 + 48 = 144` calls/seed; `864` total calls across `S = 6` seeds), target wall-clock `<= 1,800s` (hard validation cap `<= 3,600s` if split across dev/val stages).

---

## 3. Causal Multi-Generation Inheritance Gate (`G0 -> G1 -> G2`) & Lockbox Replication

Between `G0 -> G1 -> G2`, every accepted library JSON is serialized to disk, SHA-256 hashed, and reloaded + re-verified in a **fresh Python subprocess** (`reload_library_fresh_process`, refusing any tamper with `E_LIB_SHA_MISMATCH`).

On sealed `EVAL_FINAL (N = 36)` across `S = 6` independent seeds (`temperature = 0.7`), claiming **`ARTIFACT_LIBRARY_RSI_CONFIRMED`** requires ALL 15 clauses simultaneously (if core clauses 1–14 pass while `environment-lab` lockbox subcommand is still `PENDING_ENVLAB_SUBCOMMAND`, `seal-verdict` emits **`ARTIFACT_LIBRARY_RSI_EVAL_CONFIRMED_LOCKBOX_PENDING`**, never mislabeling a pending lockbox as lockbox-confirmed):
1. **`stage1a_pass`:** Live compiled Rust `compiler-lab` confirms `Oracle_Full >= 2.50×`, every family `>= 1.50×`, `Oracle_Hop1 > 1.00×` on all `6/6` families with `0.0%` solve rate, Hop-2 strictly > Hop-1 on all `6/6` families, `K_enum <= 25%` (`0.0%`), `Placebo == 1.000×`.
2. **`stage1b_pass`:** `<= 90s` live GPU smoke on `6` `DEV_A` tasks passes `trunc <= 5%`, `0` raw think IDs `12`/`13`, `distinct_ratio >= 90%`, `turn1_distinct_ratio >= 90%`, `discrepancy_count == 0`, `>= 1` verified rule, and speedup `> 1.00×`.
3. **`zero_cranelift_discrepancies`:** `0` Rust `compiler-lab` discrepancies across ALL arms and ALL seeds (`100%` `semantic_equivalent == True`).
4. **`equal_budget_verified`:** Exact integer equality `calls(L1) + calls(L2) == calls(L_flat) == calls(L1) + calls(fresh_B) == calls(L1) + calls(placebo_B)` on every seed.
5. **`fresh_process_reload_verified`:** `S` distinct subprocess PIDs and `0` SHA-256 mismatches across `G0 -> G1 -> G2`.
6. **`l1_beats_l0_all_seeds`:** `L1_recursive > L0_base` on `6/6` seeds (`p1 = 0.0156 < 0.05`).
7. **`l2_beats_l1_all_seeds`:** `L2_recursive > L1_recursive` on `6/6` seeds (`p1 = 0.0156 < 0.05`).
8. **`l2_beats_l_flat`:** `L2_recursive > L_flat` on `>= 5/6` seeds AND pooled 36-task exact sign test `p1 < 0.05`.
9. **`l2_beats_l1_union_fresh_b_all_seeds`:** `L2_recursive > L1_union_fresh_B` on `6/6` seeds (`p1 = 0.0156 < 0.05`).
10. **`l2_beats_l2_placebo_parent_all_seeds`:** `L2_recursive > L2_placebo_parent` (`L1 ∪ placebo_B`) on `6/6` seeds (`p1 = 0.0156 < 0.05`).
11. **`l2_beats_k_enum_all_seeds`:** `L2_recursive > K_enum` on `6/6` seeds (`p1 = 0.0156 < 0.05`).
12. **`family_breadth_ge_4_of_6`:** `>= 4/6` families strictly positive for `L2_recursive > L1_union_fresh_B`.
13. **`instrument_hygiene_pass`:** `max_trunc_rate <= 5%` on EVERY individual slice, `min_distinct_ratio >= 90%`, **`cross_seed_turn1_distinct_ratio >= 90%`** across independent seeds per `(arm, task)`, and `total_raw_think_token_hits == 0`.
14. **`gpu_budget_within_cap`:** `total_gpu_wall_s <= 1,800s` (or `<= 3,600s` validation cap).
15. **`lockbox_graded_and_replay_refused`:** Blind single-use `environment-lab` lockbox (`expected == {}`, `hidden_vectors == []`, seed selected strictly on **`DEV_B`** — never `EVAL_FINAL`, fail-closed `E_LOCKBOX_SCHEMA_MISMATCH` on missing `sexpr` or `aggregate_verdict.json`) graded with `second_replay_refused == True`.

- **Blind Single-Use `environment-lab` Lockbox Replication Hook:** `wave_k4_compilerlib_rsi.py lockbox-replicate` exports stripped blind tasks (`expected == {}`, `hidden_vectors == []`) from compiled Rust `environment-lab`, evaluates the sealed `L2_recursive`, `L_flat`, and `L0_base` libraries deterministically without LLM calls, submits to `environment-lab`, records the aggregate-only verdict, and verifies single-use 2nd-replay refusal (`E_LOCKBOX_REPLAY_REFUSED`).
- **Orchestration:** Typed Lattice Nickel DAG (`workflows/wave-k4-compilerlib-rsi.ncl`).
