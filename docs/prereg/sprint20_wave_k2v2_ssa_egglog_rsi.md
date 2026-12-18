# Sprint 20 Preregistration (Rev 3) — Wave K2-SSA: Proof-Gated, Inherited `noble-ssa/0` Rewrite-Library RSI (`noble-lang @ 692e78b3`)

- **Date:** 2026-12-01 (Rev 3 — closes all `B1–B4` catches from Stage-0 Rev-2 review by `underclass/claude-fable-5-2` & `underclass/gpt-6.2-astra` before Stage 1a/1b execution)
- **Status:** Stage-0 Rev-3 Cleared for Stage-1a CPU Implementation (`$0` GPU) → Stage-1b `<= 90s` GPU Smoke → Freeze → Full `S = 8` Run
- **Scope Qualifier & Target Provenance (`AGENTS.md` §1):** Standalone default-off experimental wave (`--enable-experiment`, `teacher_calls = 0`, `optimizer_updates = 0`, `campaign_alpha_spent = 0.0`). Target provenance is **pure exogenous formal verification + real compiler output**: Lean 4.35.0 (`grind` / `bv_decide`) universal `BitVec 64` equivalence over `NobleSsaSem.Expr` + real post-`LLVM 21 opt -passes=default<O3> + llc -O2` `x86_64` machine instruction count + `noble-gpu-lower` PCC-ELF (`prove-elf-btv` / `verify-elf-pcc`) + strict W^X `mmap` execution. Scoped strictly as **frozen-weight, artifact/rewrite-library RSI on a planted 2-hop superoptimization curriculum** — does **not** claim weight-level RSI and does **not** touch `VAL` or existing simulator campaign ledgers.
- **Pinned Read-Only External Substrate (`noble_repo_writes = 0`):** Extracted via `git archive 692e78b3` (immune to live checkout movement), pinning:
  - `NobleSsaSem.lean` & `X86_64Sem.lean` (`692e78b3bc324aee1e897c64e3636148098b2cea`)
  - Lean 4.35.0 (`sha256 = f494cd9b0cbe5b85fe87ab98e31b4b1d2b3857db19db4acbfd5eb0c0af39380c`) + pinned `libleanshared`
  - `noble-gpu-lower` (`lower-noble-ssa`, `prove-elf-btv`, `verify-elf-pcc`)
  - LLVM 21.1.8 `opt -passes=default<O3>`, `llc -O2 -relocation-model=pic -filetype=obj`, `clang 21.1.8 -shared -nostdlib -Wl,--no-undefined -Wl,-Bsymbolic` (explicitly NO `-mcpu=native`).

---

## 1. Live Stage-1a CPU Substrate Probe Receipt (`$0` GPU, Executed `2026-12-01`)

Before finalizing families or writing any GPU runner, we ran a live CPU-only probe on `linux-host-b` against `git archive 692e78b3` testing (a) Lean 4.35.0 `grind` vs `bv_decide`, (b) LLVM 21 `opt -passes=default<O3> + llc -O2` (`K_llvm_O3`), and (c) end-to-end `prove-elf-btv --out-elf` + `verify-elf-pcc`:

1. **Lean 4.35 Portfolio (`grind` first, then `bv_decide`):**
   - `bv_decide` alone timed out at `10s` on symbolic 64-bit `mul` (`L0_mul_assoc`, `L0_mul_add_distrib`, `F3_sym_diff_sq`, `F4_hoist_mul`).
   - `grind` alone proved `L0_mul_assoc` (`188.5 ms`), `L0_mul_add_distrib` (`189.2 ms`), `F3_sym_diff_sq` (`238.8 ms`), and `F4_hoist_mul` (`226.4 ms`) with **`0` native axioms**.
   - `bv_decide` proved every cross-domain bitwise/arithmetic, MBA, lowest-set-bit, and guarded-`ite` identity in **`205–498 ms`**.
2. **LLVM 21 `opt -O3` Kill-Control (`K_llvm_O3`) & Exact `I_x86` Counter (`B1`/`B2` fix):**
   - **DROPPED 6 LLVM-already-solved idioms (`1.00×` post-`opt -O3`):** `min^max`, `min+max`, `(a+b)^2-(a-b)^2`, `5a+3a`, simple branch-hoist, and `(x&(x-1))|(x&-x)`.
   - **Exact instruction counter:** Stage 1a's Rust driver counts **every** instruction inside target symbol `<f>:` including operandless instructions such as `retq` (correcting the scratch probe's 3-tab-column filter that dropped `retq`; with `retq` included, probed headroom is `2.00×–5.50×`, still `>= 1.50×` across all 4 families!). Full unified Stage-1a receipt (all `30` `L0` + planted rules, per-hop LLVM `-O3` matrix `orig → hop1 → hop1+2`, `K_enum`, clean `(DEV_SMOKE, L0)` saturation, and `29+6` red-team) is committed in-repo as `data/evidence/wave_k2_stage1a_cpu_probe.json` **strictly before** any GPU spend!

| Retained Family | Representative Probed Identity | Lean `bv_decide` | Post-`LLVM 21 -O3` `x86_64` Insns incl. `retq` (Naive → Opt) | Headroom Over `LLVM -O3` | `prove-elf-btv` / `verify-elf-pcc` |
|---|---|---:|---:|---:|---|
| **F1 — Carry / Average Cross-Domain (Hacker's Delight)** | `F1_hd_2hop_cancel`, `F1_hd_avg_reconstruct`, `F1_hd_nested_mix` | `234–315 ms` | `6→3`, `5→2`, `11→2` | **`2.00× – 5.50×`** | PASS (`1,673 ms` / `1,673 ms`, `17 B`) |
| **F2 — Mixed Boolean-Arithmetic (MBA Sub/Neg/Not)** | `F2_mba_2or_sub_xor`, `F2_mba_sub_not_and`, `F2_mba_2hop_sum_diff` | `261–498 ms` | `6→2`, `7→3`, `7→2` | **`2.33× – 3.50×`** | PASS (`1,708 ms` / `1,672 ms`, `19 B`) |
| **F3 — Lowest-Set-Bit / Bit-Isolation (`x & -x`, `x & (x-1)`)** | `F3_lsb_add_clear`, `F3_lsb_2hop_mask` | `364–397 ms` | `7→2`, `8→2` | **`3.50× – 4.00×`** | PASS (`1,375 ms` / `1,377 ms`, `20 B`) |
| **F4 — Guarded `ite` / Condition-Propagation & Branch-Merge** | `F4_ite_branch_merge_mba`, `F4_ite_eq_and_or`, `F4_ite_abs_sub_2hop` | `221–493 ms` | `9→2`, `8→4`, `8→2` | **`2.00× – 4.50×`** | PASS (`1,770 ms` / `1,740 ms`, `25 B`) |

---

## 2. Evolving Executable Artifact, Formal Proof & Axiom Policy

**Executable Rewrite Rule Schema:**
Each library splits **immutable textbook `L0` (`30` rules)** from a **bounded learned-rule set** (`L1 <= 16` learned rules; `L2`, `L_flat`, `L1_union_fresh_B`, `L1_union_fresh_B_L1shown`, `L2_placebo_parent` each `<= 32` learned rules), hashed via SHA-256 and reloaded in a fresh process between transitions:
```text
Rule := {
  rule_id:          blake3(canonical_lhs, canonical_rhs, canonical_guards),
  lhs:              PatternExpr,   // DAG over NobleSsaSem 12 ops + metavars ?v0..?v3 + const holes ?c0..?c1
  rhs:              TemplateExpr,  // DAG strictly over the SAME 12 NobleSsaSem ops + subset of LHS vars/consts (NO unverified log2/ctz!)
  guards:           Vec<Guard>,    // bit-blastable predicates over ?c0..?c1 (e.g., ?c0 != 0, ?c0 &&& (?c0 - 1) = 0)
  parents:          Vec<rule_id>,  // exact L1 rule_ids firing in the DEV_B residual trace (recorded with replayable witness)
  soundness_tier:   "schema_proved_bv64",
  tactic_used:      "grind" | "bv_decide",
  lean_stmt_blake3: String,
  lean_axioms:      Vec<String>,   // strictly subset of {propext, Classical.choice, Quot.sound, <thm>._native.bv_decide.ax_*}
  lean_ms:          u64
}
```
- **Schema Proof Obligation & Anti-Vacuity Guards:**
  - Generated Lean theorem quantifies **both** value and constant holes: `∀ (v0..v3 c0..c1 : BitVec 64), G(c0..c1) → evalExpr [v0..v3] (inst lhs c) = evalExpr [v0..v3] (inst rhs c)`.
  - Reject unbound holes, param index `>= 4`, constant-only rules (require `>= 1` value metavar `?v0`), `size_dag(lhs) > 15` (**shared DAG nodes**, generous enough that fused 2-hop rules are NOT handicapped by construction!), and **unsatisfiable guards** (must witness `∃ c0..c1, G(c0..c1)` via Lean/checker before accepting any guarded rule!). Bidirectional rules are stored and counted as **two** directed rules against the learned-rule cap.
  - Programmatically audit BOTH `Lean.collectAxioms` AND `ConstantInfo.type` (matching `pcc_elf.rs:2947–2959` allowlist: `{propext, Classical.choice, Quot.sound}` + nonempty suffix under `<thm>._native.bv_decide.`; `0 sorryAx`, `0` foreign/library native axioms), with explicit `bv_decide` solver timeout set to `60s`.
  - **Timeout vs. Rejected Proposal vs. Wave-Voiding Refutation (`B4` fix):** An LLM-proposed rule that fails Lean verification (`E_RULE_UNSOUND`) or times out (`E_RULE_TIMEOUT`) is **rejected and charged in full** against that arm's budget — it does NOT void the wave! Only an **admitted** rule failing axiom/soundness audit or a **whole-program equivalence refutation** (`E_WP_UNSOUND`) on an accepted extraction voids the wave. (`E_WP_TIMEOUT` scores that program as unimproved `1.00×` fallback.)
- **Whole-Program & `x86_64` PCC-ELF Chain:**
  - Every program has **`<= 4` `i64` params** (matching `pcc_elf.rs:2727`).
  - For every improved `EVAL_FINAL` program in any arm, Lean 4.35 independently proves `∀ p0..p3 : BitVec 64, evalProgram orig_ssa = evalProgram rewritten_ssa` directly over the **exact SSA text** fed to `noble-gpu-lower`.
  - Pre-selected balanced PCC-ELF sample (preselected **`seed_0`** × lowest `2` task IDs per family = `8` tasks × both `L0`-saturated and `L2`-saturated = **`16` PCC-ELF proofs**): `prove-elf-btv --out-elf` → `verify-elf-pcc` → strict W^X `mmap` execution of `verified_text_bytes_hex` on `128` 64-bit boundary vectors (`0` mismatches).
  - **Red-Team Suite (`35` checks):** All **`29` pinned `pcc_elf.rs` (`milestone-45`) attacks** asserting exact expected `E_PCC_*` error codes (with passing clean twins paired to every `E_PCC_LEAN_FAILED` attack) PLUS **`6` rule-level negative controls** with exact single expected codes (`E_RULE_UNSOUND`, `E_GUARD_UNSAT`, `E_GUARD_DROPPED`, `E_AXIOM_VIOLATION`, `E_LHS_TOO_LARGE`, `E_PARAM_COUNT_EXCEEDED`).

---

## 3. Primary Metric, Deterministic E-Graph & Disjoint Splits

- **Primary Exogenous Metric (Directly Satisfying `AGENTS.md §7.3(c)`):**
  - **Real post-`LLVM 21 opt -passes=default<O3> + llc -O2` `x86_64` instruction count `I_x86(e) >= 1`** (deterministic, zero timing noise, directly measures genuine improvement beyond `LLVM 21 -O3`!).
  - **Co-primary finite DAG cost:** `C_total(e) = 1 + C_ops(e)` (`mul=4, ite=5, lt/eq=2, others=1`, computed on the deduplicated shared DAG — strictly `>= 1`, zero division-by-zero!).
  - Per-program log-gain: `g(e, L) = ln(I_x86(e_orig) / I_x86(sat(e, L)))` (and `ln(C_total(e_orig) / C_total(sat(e, L)))` co-primary). Original program is always retained in the e-graph so extraction never regresses `C_total`.
  - Independent full-target definition (`B2` exact integer fix): a task is `"solved"` iff **`3 * I_x86(sat(e, L)) <= 2 * I_x86(e_orig)`** (`>= 1.50×` exact post-`LLVM 21 -O3` instruction reduction, counting all instructions in `<f>:` incl. `retq`!). `C_total` is report-only co-primary (extraction minimizes `C_total` identically in all arms, with `e_orig` retained in the e-graph and post-extraction `I_x86` checked so regressions fall back to `e_orig` uniformly across all arms).
- **Pinned Deterministic E-Graph (Zero LLM at `EVAL_FINAL`):**
  - Oriented AC/distributivity rules, deterministic rule order sorted by `rule_id`, `BTreeMap` everywhere, cycle-safe shared-DAG extractor, `max_iters = 8`, `max_egraph_nodes = 4096` (logging `saturated | iter_limit | node_limit` separately per task/arm; require `>= 80%` non-`node_limit` termination on `(DEV, L0)` and verify sign preservation of primary contrasts at **`2×` limits** `16` iters / `8,192` nodes!).
  - One deterministic greedy overflow-pruning policy across all arms when learned rules exceed the cap (rank by solo DEV log-gain per rule over `L0`, tie-break by `rule_id`).
- **Frozen Seeded Procedural Splits (Generated & SHA-256 Committed BEFORE `L1` Exists; Mechanical Subtree + Topology-Hash Disjointness; Every Generated Task Filtered on DEV by `L_oracle_planted` Having `3 * I_oracle <= 2 * I_orig` AND Non-Collapsed Hop-2!):**
  - `DEV_SMOKE`: `12` tasks (`3`/family) — Stage 1b `Q0` live smoke + positive control ONLY.
  - `DEV_A` (`L0 → L1` discovery): `16` tasks (`4` clusters × `4` tasks, `1` cluster/family).
  - `DEV_B` (`L1 → L2` discovery, generated independently of which `DEV_A` rules succeed, including non-matching tasks): `16` tasks (`4` clusters × `4` tasks, `1` cluster/family).
  - `DEV_C` (held-out calibration pool for Q2 empty-store `§7.3(b)` band & power simulation, never used for discovery or rule selection): `32` tasks (`8` clusters × `4` tasks, `2` clusters/family).
  - `EVAL_FINAL` (sealed single-use test pool + pre-hashed `EVAL_RESERVE` of `32` additional tasks, never opened until Q0–Q2 pass): **`64` tasks across `16` disjoint topology clusters (`4` clusters × `4` tasks/family)**. Compile-time firewall guarantees zero reference-solution leakage into prompts (`0` n-gram overlap).

---

## 4. Clean Causal Arms (`10` Explicit Libraries) & Multi-Seed Budget Ledger (`S = 8` Seeds)

- **Round vs. Generation Separation:** Within every discovery stage (`DEV_A` or `DEV_B`), run **`R = 1` single pass (`K = 2` seeded samples/task, `T = 0.6`, `top_p = 0.95`, `max_think = 512`, `max_answer = 512`)** — zero within-stage residualization! Only the `L1 → L2` generation boundary applies inherited `L1` residualization.
- **Frozen Proposer:** Selected deterministically on `DEV_SMOKE` (`Inkling-2-Mini 26.4B/3.4B active` or `Qwen3-8B 8.19B dense`; exact weights SHA-256 & concurrency logged). Identical prompt template across all discovery arms (rule text/parent IDs kept out of prompts except in `L1_union_fresh_B_L1shown`).
- **All `10` Evaluable Arms (Every Library Frozen & Evaluated Deterministically With Zero LLM on `EVAL_FINAL`):**
  1. `K_llvm_O3`: Raw `LLVM 21 opt -O3 + llc -O2` (`I_x86(e_orig)` baseline).
  2. `L0_std_egraph`: `30` textbook rules (`0` learned).
  3. `K_enum`: Fingerprint-guided enumerative rule synthesizer on `DEV_A ∪ DEV_B` at **matched Lean calls** (strong §7.3(a) kill-control!).
  4. `L_dev_verbatim_echo`: Verbatim `DEV_A ∪ DEV_B` expression rules (leak detector; must score `0/64` on `EVAL_FINAL`).
  5. `L_oracle_planted`: Upper-bound ceiling (committed only inside sealed evaluator, firewalled from prompts).
  6. `L1_recursive(s)`: `L0` + `<= 16` rules discovered on `DEV_A` (`32` proposals/seed).
  7. `L_flat(s)`: `L0` + `<= 32` rules discovered from **`L0`** on `DEV_A ∪ DEV_B` (`64` proposals/seed, NO `L1` residualization).
  8. `L1_union_fresh_B(s)`: `L1(s)` unioned with rules discovered on `DEV_B` from **`L0`** (`32` `DEV_B` proposals → `64` total matched budget; identical prompt without `L1` text; `<= 32` cap).
  9. `L1_union_fresh_B_L1shown(s)`: Same as (8) except `L1(s)` rules are shown in the `DEV_B` prompt while `DEV_B` remains unreduced (`L0` residuals) — cleanly separating few-shot prompt exposure from `L1` residualization!
  10. `L2_placebo_parent(s)` & **`L2_recursive(s)`** (+ `L2_knockout(s)`):
      - `L2_placebo_parent(s)`: `DEV_B` residualized by a size-matched proved neutral/placebo parent during `DEV_B` discovery (`32` `DEV_B` proposals → `64` total matched budget).
      - **`L2_recursive(s)`**: Reloads hashed `L1(s)` in a fresh process → saturates `DEV_B` with `L1(s)` to expose `L1`-reduced residuals → runs `32` `DEV_B` proposals (`64` total matched budget!) → admits proved residual rules with replayable parent-removal witness → freezes `L2(s)` (`<= 32` cap).
      - `L2_knockout(s)`: `L2(s)` minus the inherited `L1(s)` rules (isolates `DEV_B` residual rules alone).
  - **Exact Budget Ledger (`S = 8` Independent Discovery Seeds, Sharded Across 3 Sparks — `B4` Independent `L_flat` Draw Fix):**
    - Per seed: `DEV_A` (`32` proposals, shared physically across `L1`/`L2`/`L1_union_fresh_B`/`L1_union_fresh_B_L1shown`/`L2_placebo_parent` and charged logically in full to each lineage) + `DEV_B` independent draws for `L2_recursive` (`32`), `L1_union_fresh_B` (`32`), `L1_union_fresh_B_L1shown` (`32`), `L2_placebo_parent` (`32`, pinned proved neutral/identity-expansion parent verified to fire on `>= L1`'s `DEV_B` match rate!), AND **`L_flat` independent `DEV_A ∪ DEV_B` draw (`64` proposals from `L0` with distinct seed stream)** = **`224` physical proposals/seed × `8` seeds = `1,792` total proposals** (`K_enum` matched at `64` Lean calls/lineage × `8` = `512` Lean calls). Exact throughput projection verified in Stage 1b `DEV_SMOKE` to fit all `8` seeds strictly `< 1,560` cumulative GPU worker-seconds across the 3 Sparks! All duplicate, rejected, lower-failed, and timed-out attempts are charged in full.

---

## 5. Pre-Registered Gates (`Q0–Q4`) & Hard Stop Rules (Zero Gate Loosening)

| Gate | Requirement | Failure Action |
|---|---|---|
| **Q0 — Stage-1a CPU + Stage-1b `<= 90s` GPU Smoke (`DEV_SMOKE`, before freeze)** | (a) All `30/30` `L0` + planted rules prove under `grind`/`bv_decide` (`60s` timeout, programmatic `collectAxioms`); `>= 80%` `(DEV_SMOKE, L0)` saturations stop cleanly (`saturated`/`iter_limit`, not `node_limit`); per-hop LLVM `-O3` check confirms `orig → hop1 → hop1+2` does NOT auto-collapse hop-2; (b) `L0_std_egraph` AND `K_enum` solve `<= 25%` of `DEV_SMOKE` (and `<= 50%`/family), and `L_oracle_planted` solves `>= 75%`/family with `>= 1.50×` geomean post-`LLVM 21 -O3` `I_x86` reduction (committed in `data/evidence/wave_k2_stage1a_cpu_probe.json` BEFORE GPU!); (c) scripted positive-control rules pass full `extract → parse → Lean schema proof → e-graph → whole-program Lean proof → PCC-ELF → W^X mmap` on `>= 10/12` `DEV_SMOKE` tasks covering all 4 families; (d) length-stop **`<= 5%` on BOTH think and answer channels per arm** (`max_tokens >= 2×` p99 positive-control length); (e) `>= 90%` distinct raw outputs per task + canonical normalized rule-AST distinctness logged; (f) `29/29` `pcc_elf` (with clean twins) + `6/6` rule-level red-team exact single `E_*` code equality; (g) measured GPU throughput projects all `8` seeds `< 1,560` cumulative GPU worker-seconds. | **`VOID_HARNESS_DEFECT`** or **`VOID_RULE_SOLVABLE`** — fix or close before freeze. |
| **Q1 — DEV Kill-Controls (Strictly on `DEV_A ∪ DEV_B`, NEVER on `EVAL_FINAL`)** | `L0_std_egraph` and `K_enum` each solve `<= 25%` (`<= 8/32`) on `DEV_A ∪ DEV_B` (and `<= 50%` in any single family); `L_dev_verbatim_echo` solves `0/16` on `DEV_B` from `DEV_A`. | **`VOID_RULE_SOLVABLE`** — regenerate procedural generator on DEV only; never inspect `EVAL_FINAL`. |
| **Q2 — Empty-Store DEV Band (`§7.3(b)`) & `DEV_C` Power Calibration (Before Opening `EVAL_FINAL`)** | Across `S = 8` seeds, evaluate **empty-store `L0`-prompted single-pass discovery (`L1_recursive` rules discovered on `DEV_A` applied to held-out `DEV_C`, `N = 32` / `8` clusters)**: mean solve rate on `DEV_C` must land strictly inside **`15%–70%`** (neither floor nor ceiling). Calibrate joint Q3 power on `DEV_C`; if `< 80%`, expand sealed `EVAL_FINAL` from pre-hashed `EVAL_RESERVE` *before* opening `EVAL_FINAL`, or record a feasibility pilot with no `ADVANCE_ARTIFACT_RSI` verdict. | Outside band or unpowerable → **STOP & CLOSE LINE** before opening `EVAL_FINAL`. |
| **Q3 — Causal Multi-Generation Inheritance on Sealed `EVAL_FINAL` (`N = 64`, `16` Clusters, `S = 8` Discovery Seeds)** | **Primary procedure-level statistic (`B4` pinned):** One-sided **exact sign test (`Binomial(S = 8, p = 0.5)`)** on seed-level `EVAL_FINAL` mean log `I_x86` gain (zero-difference seeds conservatively counted as non-positive: **`7/8` positive → `p = 9/256 = 0.0352`**, **`8/8` → `p = 1/256 = 0.0039`**), with the `16`-cluster paired sign test as co-primary (`intersection–union` conjunction: every required contrast tested at `α = 0.05` unadjusted!). **All 6 clauses required for `ADVANCE_ARTIFACT_RSI`:** (1) `L1_recursive > L0_std_egraph` (`p <= 0.05` seed & cluster); (2) `L2_recursive > L1_recursive` (`p <= 0.05` seed & cluster); (3) **`L2_recursive > L_flat`** (`p <= 0.05` seed & cluster); (4) **`L2_recursive > L1_union_fresh_B`** AND **`L2_recursive > L1_union_fresh_B_L1shown`** (`p <= 0.05` seed & cluster); (5) `L2_recursive > L2_placebo_parent`, `L2_knockout`, and `K_enum` (`p <= 0.05`); (6) **Breadth & causal witness:** positive mean log `I_x86` gain over `L1_union_fresh_B` in **`>= 3/4` families**, **`>= 3` distinct learned `rule_id ∉ L0`** firing in winning `EVAL_FINAL` derivations including **`>= 1` firing rule with non-empty `parents` (verified by parent-removal replay)**, sign preserved at `2×` e-graph limits, and `L_dev_verbatim_echo = 0/64`. | Any failed clause → **`NO_ADVANCE_STOP`** (zero gate loosening). |
| **Q4 — Soundness & Custody** | `0` `E_PCC_LEAN_UNAVAILABLE`, `0 sorryAx`, `0` foreign/library native axioms, `0` admitted unsound rules or whole-program equivalence refutations, `16/16` preselected `seed_0` PCC-ELF proofs verified + `128/128` W^X `mmap` vector parity, `cum_gpu_secs < 1,560s`, `auditor17` verifies all 6 `AGENTS.md §7.6` instrument invariants + `0`-mismatch JSON recomputation. | Any soundness failure voids the wave immediately. |
