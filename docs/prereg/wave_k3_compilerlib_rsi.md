# Stage-0 Preregistration: `Wave K3-CompilerLib-RSI` (Verified Multi-Generation `noble-ssa/0` Rewrite-Library RSI via Rust `compiler-lab` Cranelift JIT)

- **Wave ID:** `Wave K3-CompilerLib-RSI` (Wave 2 of 3 sequential flagship waves)
- **Date:** 2026-12-05
- **Regime:** Standalone default-off **Artifact/Library RSI** (`--enable-experiment`, `teacher_calls = 0`, `optimizer_updates = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle untouched; `0.000` neural weight drift / `100%` retention by construction).
- **Target Provenance:** Exogenous 256-vector exact BitVec64 rule equivalence (boundary + adversarial masks + random 64-bit) + compiled Rust **`compiler-lab noble-ssa-diff --opt-level speed`** (Cranelift `-O3` native `x86_64` `machine_inst_count_opt` `I_x86` & `semantic_equivalent == True` with `0` discrepancies on **100%** of evaluated outputs).

---

## 1. Explicit Remedies to All Five `K2-SSA` (§5) Peer-Review Errata

1. **100% Machine-Code Soundness (`0` Skipped Failures):** Every rewritten `EVAL_FINAL` program across all arms and seeds is compiled & verified by compiled Rust `compiler-lab noble-ssa-diff --opt-level speed` (`semantic_equivalent == True`, `discrepancy_count == 0`, zero skipped ELFs).
2. **Zero Co-Designed LHS Extractor:** `Nemotron-3.5-30B` (`gb10-node-1`, `enable_thinking=False`, concise 3-line `// CHECK` truth-table check, `return_token_ids=True`, `max_tokens=1536`, `0` raw think IDs `12`/`13`, `<= 5%` trunc) sees ONLY the raw `noble-ssa/0` function + its lossless full-function S-expression AST + current Cranelift `I_x86` count — never verbatim oracle sub-pattern LHS extractions.
3. **Full-Strength Fair `K_enum` Baseline:** Exhaustively enumerates all sound size-1..4 BitVec64 expression rules over `{add, sub, and, or, xor, not, neg}` with the same 256-vector verifier and Cranelift `-O3` evaluator (proving `0.0% <= 25%` kill-control solve rate on `DEV_B`/`EVAL_FINAL`).
4. **Honest Placebo Parent (`L2_placebo_parent` INCLUDES `L1` at `EVAL_FINAL`):** `L2_placebo_parent` discovers Gen-2 rules on `DEV_B` residualized by verified inert placebo rules instead of `L1`, and then evaluates `L1 ∪ placebo_B` on `EVAL_FINAL` — strictly isolating whether `L1` residualization causally unlocked Hop-2 discovery.
5. **Non-Clone 6-Family Benchmark (`>= 1.50×` Cranelift `-O3` Headroom Verified in Stage 1a):** `6` distinct 2-hop Cranelift-`-O3`-blind MBA/BitVec64 families (`k3_mba_2or_mux`, `k3_mba_or2_mulnot`, `k3_mba_sub_succ`, `k3_mba_sub2_pred`, `k3_demorgan_to_2or`, `k3_mba_disj_xor`) across `DEV_A (18)`, `DEV_B (18)`, and sealed `EVAL_FINAL (36)` with distinct multi-term DAG structures and verified `>= 1.50×` Cranelift `-O3` `I_x86` oracle headroom (`2.597×` geomean) + strictly positive Hop-2 compounding on every family.

---

## 2. Causal Multi-Generation Inheritance Gate (`S = 6` Independent Seeds)

Between `G0 -> G1 -> G2`, every accepted library JSON is serialized to disk, SHA-256 hashed, and reloaded in a fresh subprocess (`verify_library_reload_sha256`). On sealed `EVAL_FINAL (N = 36)` across `S = 6` seeds (`temp = 0.7`, `distinct_ratio >= 0.90`, `trunc <= 5%`), claiming **`ARTIFACT_LIBRARY_RSI_CONFIRMED`** requires ALL clauses simultaneously:
1. **100% Soundness:** `0` Rust `compiler-lab` discrepancies across ALL arms & seeds (`100%` `semantic_equivalent == True`).
2. **Stage-1a Headroom & Kill Control:** `L_oracle` geomean Cranelift `-O3` `I_x86` speedup `>= 1.50×` (every family `>= 1.50×`); `L0 = 1.000×`; `K_enum` solve rate `<= 25%`.
3. **Gen-1 & Gen-2 Compounding:** `L1_recursive > L0` (`6/6` seeds, `p = 0.0156`) AND `L2_recursive > L1_recursive` (`6/6` seeds, `p = 0.0156`).
4. **Causal Inheritance Beat of ALL 4 Matched-Budget Controls:** `L2_recursive` strictly beats:
   - `L_flat` (matched total proposal budget, single generation, no `L1` residualization): `>= 5/6` seeds AND `p1 < 0.05` across `36` tasks pooled,
   - `L1_union_fresh_B` (matched budget, `L1` + fresh `DEV_B` without `L1` residualization): `6/6` seeds (`p = 0.0156`),
   - `L2_placebo_parent` (matched budget, `L1 ∪ placebo_B` with inert parent residualization): `6/6` seeds (`p = 0.0156`),
   - `K_enum` (fair size-5 brute-force enumerator): `6/6` seeds (`p = 0.0156`).
5. **Breadth & Hygiene:** `>= 4/6` families strictly positive for `L2_recursive > L1_union_fresh_B`, `0%` truncation (`<= 5%`), `>= 90%` raw proposal distinctness, `0` raw think token IDs, cumulative GPU `< 1,800s`.
- **Orchestration:** 4-node Lattice Nickel DAG (`workflows/wave-k3-compilerlib-rsi.ncl`).
