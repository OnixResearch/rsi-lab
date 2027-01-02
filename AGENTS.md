# rsi-lab (`rwkv-clm`) — Agent & RSI Operating Rules

> **Size Ratchet:** Keep this file strictly `<= 22,000` bytes (below Antigravity's `24,000`-byte per-file truncation cliff; enforced by `tests/test_agents_md_size_cap.py`). Detailed Phase-2 statistical and historical Round 1–26 specs live in `docs/CAMPAIGN_GOVERNANCE.md`.

## 0. Cross-Repo Rising-Tide & Lattice-First Mandates (NON-NEGOTIABLE)

### Cross-Repo Rising-Tide Mandate
- **Never work around upstream bugs locally — fix them upstream:** Whenever an experiment, workflow, or integration uncovers a bug, missing primitive, performance bottleneck, or ergonomic gap in any of our repositories (`OnixResearch/*`, `onixcomputer/*`, `brittonr/*` — including `lattice`, `kiln`, `mneme`, `cairn`, `vein`, `octet`, `noble-lang`, `onix-core`, `dots-onixos`, `OnixOS`, `rsi-lab`, and all `*-lab` repos), spawn a dedicated swarm worker (with a narrow Kiln claim) to fix it upstream in that repository with regression tests and merge to `main`, then immediately update the consuming repository and verify end-to-end.
- **No silent local workarounds:** Never leave permanent monkey-patches, `sed -i` config hacks, manual file copies into another tool's working dir, or copy-pasted fallbacks for defects belonging to another owned repo (*rising tides raise all ships*).
- **Mandatory 1-line Upstream Friction Audit:** Every preregistration, Vault Note, and milestone/wave report MUST include:
  `Upstream Friction: none | <repo>: <gap> -> <upstream commit SHA / worker or Kiln-claim blocker>`

### Lattice-First Orchestration Mandate
- **Orchestrate multi-step & multi-lab workflows in Lattice (`*.ncl`), not Python or Bash glue:** Whenever a workflow chains two or more stages, invokes multiple `OnixResearch/*-lab` or fleet binaries, fans out parallel checks/arms, or branches on pass/fail/promotion gates, author and run it as a typed **Lattice Nickel DAG (`*.ncl`)** via `lattice` (using native `Condition`, `Merge(All)`, and `Merge(First)` edges) rather than sequential Python or Bash orchestrator scripts.
- **Keep leaf helpers thin and atomic:** Python or shell scripts are strictly for single-node atomic compute/adapters (e.g., thin JSON formatting, GPU worker kernels, or single-stage unit logic), never for multi-stage pipeline orchestration or stringing together multiple lab tools.
- **Fix Lattice upstream when orchestration hits a gap:** If a workflow cannot be expressed cleanly in Lattice, apply the **Cross-Repo Rising-Tide Mandate** — fix it upstream in `OnixResearch/lattice` with regression tests and merge to `main` instead of falling back to Python/Bash orchestration.

## 1. Target-Provenance, Compute Caps & Regime Separation
*(Full regime taxonomy & E4 evidence bar: `docs/CAMPAIGN_GOVERNANCE.md` §1.)*
- **Explicit target provenance always:** Never use unqualified "zero-teacher"; state exact target source (`rules.py`, `sim/plan_exec.py`, pure binary `all_correct ∈ {0, 1}`, or `DEV`-verified synthesis), rollout continuation policy, and peer driver.
- **Frozen weight-compiler campaigns:** `teacher_calls = 0`, `optimizer_updates = 0`, `retries = 0`, `sidecar = null`, deterministic `argmax` + `rules` communication unless prospectively amended; GPU caps `<= 1,800s` DEV / `<= 3,600s` VAL.
- **Default-off `regime = "sleep_consolidation"` (authorized 2026-11-27):** May compile/distill strictly `DEV` / online-crystallized verified trajectories (curated via `data-lab`, `0%` VAL/lockbox overlap, `teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly) + non-promotable negative-control adapters, gated by: (a) blind single-use external `environment-lab` lockbox (`expected == {}`, 2nd replay refused) before any promotion / `WEIGHT_RSI_CONFIRMED` claim, (b) zero net regression on base/chat/solo skills, (c) `0.0` existing-campaign `α` spent, and (d) Sprint 22+ 3-Spark GB10 caps `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative worker-seconds tracked against one hash-locked preregistered manifest.
- **Default-off `regime = "latent_telepathy"` (authorized 2026-11-28):** Strictly disjoint `DEV` tasks (`0.0` `α` spent) with mandatory `none`, norm-matched `placebo`, counterfactual-swap, equal-bandwidth text, and filler-survival (`F > 0`) controls.
- **Claiming iterated self-improvement** requires all four E4 clauses: learner-continued targets, score above both `rules.py` and anti-gaming constant-action baselines, independent external lockbox evaluator, and stacked verified generations (`G0 → G1 → G2`).

## 2. Campaign Statistical Governance, Production Separation & Status Footer
*(Full Phase-2 gate, group-sequential rules, and every-5th-round meta-review checklist: `docs/CAMPAIGN_GOVERNANCE.md` §2–§3.)*
- Promotions require campaign-level error-budget control (`α`-spending or LORD), primary one-sided exact stratified paired test, matched `TRAIN`/`VAL` distribution, solo retention (`solo_child >= solo_parent`, `<= 1/192` paired solo loss), separate root comparison, and single-use lockbox. Stop rules are binding.
- **Production Runtime Separation:** Experimental runs never modify or promote the production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`), which remains separately gated by `ratchet.json` and `rsi-tools ratchet check --quick` / `rsi-run sealed-eval`.
- **Mandatory Status Footer (`§2.8`):** Every progress, handoff, or milestone update must state: (a) latest campaign ledger verdict & `status`, (b) remaining `α` budget (or LORD++ wealth), (c) current `no_advance_streak`, and (d) the 1-line `Upstream Friction:` audit.

## 3. Strict Data, Split & License Hygiene
- **Zero Scenario Overlap:** Exclude `100%` of previously exposed scenario identities (`normalized_parent`) from every fresh `TRAIN`/`VAL`/`EVAL` pool.
- **Pre-VAL Freeze:** Commit the selected child's validation config / preregistration on `main` strictly before generating or running fresh `VAL`/`EVAL`.
- **Zero VAL/EVAL Trajectory Inspection:** Never read or inspect `VAL`/`EVAL` trajectory, step, or decision rows when diagnosing or designing mechanisms (read only aggregate receipts and `pool/` manifests for exclusion). Diagnose strictly on `DEV`/`TRAIN`.
- **Clean-Room Boundary:** External `AGPL-3.0` repos (e.g., `rwkv-agent`) are strictly clean-room references — never copy, translate, or link external `AGPL` code into this `MIT OR Apache-2.0` repo.

## 4. Compute Fleet, Custody & Git Discipline
- Run GPU workloads across the **3-Spark DGX GB10 fleet** (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`) under network-isolated `systemd-run --user` custody (`MemoryMax=48G`, `MemorySwapMax=0`).
- Attach event-driven completion hooks (`systemd-run --user --wait` in a background task, D-Bus/`inotifywait`/`ExecStopPost`) to wake immediately on job exit — never park on guessed check-in timers or `sleep` loops.
- **Never** use `linux-host-a`, **never** disturb incumbent services (`vllm_dsv41`, `deepseek-mesh-llm.service`), and **never** use `rsync --delete` on shared/evidence roots.
- Maintain `>= 2` independently `rsi-tools registry verify`-checked host copies for canonical runs in `data/registry.jsonl` (`rsi-tools ratchet check --quick` clean), and commit + push progress to `origin/main` after every milestone.
- Offload heavy `cargo build`/`clippy`/`test`, `cargo xtask mantle-check` / `mantle eval mantle.ncl` (zero-Nix Mantle environment), and GPU runs onto the 3-Spark fleet rather than saturating `linux-host-b`.

## 5. Durable Research Memory (Committed Source-First Mneme Vault)
- After every completed wave, significant finding, or negative result, record both **what was found** (metrics, commit SHAs, artifact SHA-256s, verdicts) and **how we got there** (failed hypotheses, audit catches, root-cause fixes) in aggregate-only AsciiDoc notes under `docs/vault/*.adoc` (zero VAL/lockbox trajectory details, zero host-local absolute paths).
- Commit and push updated `docs/vault/*.adoc` notes to `origin/main` alongside `docs/RESULTS.md` and `README.md`, and import them into the live Mneme vault (`--scope project:rsi-lab`) via `mneme document import` with deterministic idempotency keys.

## 6. Experimental Validity, Pre-GPU Smoke & Causal RSI Mandate (Sprint 20+)
Every prospective experimental wave must satisfy all six clauses:
1. **Stage-0 Pre-GPU Adversarial Preregistration Review:** Commit `docs/prereg/*.md` (evolving artifact, controls, decode/GPU caps, kill-controls, stop rules) and run independent adversarial review before spending GPU budget.
2. **Mandatory `G0` Live Smoke & Positive-Control Gate (`<= 90s` GPU, Pre-Freeze):** Verify on live DEV smoke inputs: (a) positive control passes exact production pipeline on `>= 80%` (`0` passes = `VOID_HARNESS_DEFECT`), (b) length-stopped outputs `<= 5%` on **both** think and answer channels measured strictly from **raw generated token IDs**, (c) single unified decode/eval cap across all stages (unit-tested), (d) multi-candidate sweeps achieve `>= 90%` distinct raw outputs, and (e) in-repo verifier invocation with exact expected `E_*` red-team error codes.
3. **Mandatory DEV Difficulty Band & Rule-Kill Gate (Before Touching EVAL):** Confirm on DEV: deterministic rule/rewriter kill-control `<= 25%` (`VOID_RULE_SOLVABLE`), baseline `G1` in `15%–70%` solved, and `>= 1.5×` real headroom on optimization benchmarks.
4. **One Flagship RSI Experiment Per Sprint:** Dedicate the 3-Spark cluster to one properly powered experiment per sprint.
5. **Causal Multi-Generation Inheritance Gate (`G0 → G1 → G2`):** Mutate a persistent artifact across generations with zero human edits between transitions, hash & reload each promoted parent in a fresh process, and prove causal inheritance at transition `>= 2` against a matched-total-budget `frozen_G0` fork + shuffled/placebo controls on a fresh held-out pool.
6. **Instrument-Level Internal Auditing:** Audit all six instrument invariants above in addition to `0`-mismatch JSON recomputation.

## 7. Standardized Plain-English Progress & Wave Reports
Every milestone or wave-completion report to the user (optionally rendered via `scripts/render-wave-report.py`) must follow this plain-English layout:
1. **Bottom Line First (2–3 Plain Sentences):** What we tested, whether the AI actually got smarter on its own (`Yes` / `No` / `Too close to call`), and what happens next.
2. **"How Close Are We to Provable RSI?" Ladder:** Compact checklist (`Pipeline Valid` → `1st-Gen G0→G1` → `2nd-Gen G1→G2` → `Blind External Lockbox`).
3. **Plain-English Scoreboard Table:** Everyday labels + 3–5 word parenthetical translations for any statistical terms (e.g. `p = 0.07` = *"7% chance this was luck"*).
4. **Visual Chart(s) as Needed:** Clean Unicode/ASCII bar chart (or Mermaid diagram in artifacts).
5. **What We Learned & What Happens Next (`<= 3` bullets):** Followed by the compact 1-line `§2.8` campaign ledger footer + `Upstream Friction:` audit line.

## 8. Engineering & Code-Quality Invariants
- **Move bug classes to compile-time errors:** Encode invariants in the type system (exhaustive `match` over typed enums without silent wildcards, `const` assertions, `#[must_use]` on fallible APIs, domain newtypes, explicit constructors, bounded capacities) instead of silent fallbacks or stringly-typed dispatch.
- **Never paper over safety lints with suppressions:** Add zero new `#[allow(...)]` suppressions for bug-class lints (`catch_all_on_enum`, `foreign_enum_catch_all`, `state_machine_exhaustiveness`, `sentinel_fallback`, `ignored_result`, `unbounded_collection_growth`, `explicit_defaults`, `no_unwrap`, `no_panic`, `unchecked_narrowing`, `raw_arithmetic_overflow`); burn down legacy ones and ratchet CI ban lists.
- **Extract toward hexagonal / FCIS & share pure cores:** Extract pure domain logic, state transitions, wire/data facts, and policies into a framework-free Functional Core behind explicit ports/adapters.
- **Ratchet structural & concurrency bounds downward:** Never raise concurrency, Vein seam, or god-module size ceilings to work around a feature; decompose and tighten ceilings instead.
- **Determinism at the core, effects at the shell:** Keep wall-clock time, randomness, env vars, and I/O at the imperative shell behind explicit ports so pure cores stay deterministic and unit-testable without mocks, sockets, or GPUs.
- **No-New-Python / Rust & Noble (`.nssa`/`.nsrc`) Only Ratchet:** Zero newly added `.py`/`.pyi`/`.ipynb` files anywhere in the repo (enforced in `workflows/pre-commit.ncl` and `cargo xtask python-ratchet` against `python_ratchet.json`); write all new code in Rust (`.rs`), Noble (`.nssa`/`.nsrc`), or Lattice Nickel (`.ncl`), ratcheting legacy Python file count and LOC strictly downward.
