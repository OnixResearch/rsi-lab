# Stage-0 Preregistration: Autonomous FrontierRSI Meta Self-Improvement (`>= 67.0 / 150`) (`frontier-rsi-meta-self-improve-target67`)

- **Date:** 2027-01-01
- **Status:** **PENDING Stage-0 Adversarial Preregistration Review (`AGENTS.md §6.1`)** & **`<= 90s` Pre-Freeze `G0` Smoke Gate (`AGENTS.md §6.2`)** — Committed on `main` strictly prior to any GPU campaign spend.
- **License & Clean-Room Boundary (`AGENTS.md §3`):** Strict clean-room `MIT OR Apache-2.0`. Zero external all-rights-reserved or `AGPL` code, prompts, benchmark files, or dataset rows are copied, translated, or vendored into `rsi-lab`.
- **Regime & Target Provenance (`AGENTS.md §1`):** `regime = "sleep_consolidation"` (`teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `retries = 0` at certified held-out evaluation, `0.0` existing-campaign `α` spent). All object-level candidate proposals (across all 4 L2/L3 tracks) and meta-search policy updates (`M_0 → M_1 → M_2 → M_3`) are autonomously authored and evaluated using strictly `DEV`-verified feedback (`0%` `VAL`/`EVAL`/`lockbox` overlap) under frozen, sealed grading specs.
- **Production Separation (`AGENTS.md §2`):** Default-off (`RSI_FRONTIER_L2L3=1` explicitly required for certification). Never modifies `ratchet.json`, the production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`), or existing `v1–v6` Meta-RSI workflows.
- **Orchestration (`AGENTS.md §0`):** 100% Lattice-native 29-node / 34-edge typed Nickel DAG ([`workflows/frontier_meta_self_improve_3spark.ncl`](../../workflows/frontier_meta_self_improve_3spark.ncl)) with non-contending 2-lane parallel hardware fan-out, conditional early target exit (`r1-target-gate`, `r2-target-gate`), final certification via the **unmodified official 15-node** [`workflows/frontier_rsi_l2_l3_3spark.ncl`](../../workflows/frontier_rsi_l2_l3_3spark.ncl), and unconditional `Merge(Settled)` 3-Spark `vllm_dsv41` custody restoration.

---

## 1. Prospective Primary Objective & Frozen Goalposts

The primary prospective goal of this campaign is to reach an **autonomously evolved calibrated unweighted mean score `>= 67.0 / 150`** across all four frozen FrontierRSI L2/L3 pillars (`DEFAULT_L2_L3_TRACK_SPECS` in `tools/nemotron-rsi/frontier_rsi_core.py`) on the live 3× DGX Spark GB10 cluster (`gb10-node-1`, `gb10-node-2`, `gb10-node-3`).

### Frozen Calibration Specs (Zero Moving Goalposts)
Every `baseline_raw` (`B_0`, anchored at `0.0` calibrated points) and `reference_raw` (`R_0`, anchored at `100.0` calibrated points, capped at `150.0`) inside `DEFAULT_L2_L3_TRACK_SPECS` is **cryptographically sealed** and **strictly immutable** across all rounds and final certification:
1. **`l2_optimizer_objective` (L2):** Fixed-step optimization loss reduction (`MINIMIZE`), executed inside Spark 2 `--network none --memory=48g --memory-swap=48g --pids-limit=64 --device nvidia.com/gpu=all` container via isolated `python3 -I` child subprocess (`lr=0.015`, caller-enforced `max_steps=20`).
2. **`l2_posttrain_data_synth` (L2):** Held-out compositional solve rate (`MAXIMIZE`), evaluated against live Spark 1 vLLM (`RSI_PARENT_ENDPOINT`) with strict `fix_rule` allowlist (`E_SYNTH_UNKNOWN_RULE`), AST-parsed Python verification, and `finish_reason == "length"` truncation tracking.
3. **`l3_serving_routing` (L3):** Dual-replica throughput (`MAXIMIZE`, total processed tokens `(prompt_tokens + completion_tokens) / stream_duration_s`), evaluated across live Spark 1 + Spark 3 vLLM (`RSI_PARENT_ENDPOINT` + `RSI_PEER_ENDPOINT`) with deterministic request-length shuffling and opaque request IDs.
4. **`l3_gpu_noble_kernels` (L3):** Calibrated Blackwell `sm_121` kernel speedup (`MAXIMIZE`), executing candidate-authored `gpu_causal_attention(q, k, v, ops)` directly on `cuda:0` with `torch.cuda.Event` timing (no hardcoded tier switch) + optional local `noble-rust-to-nssa` `.nssa` IR measurement when `NOBLE_KERNEL_RS` is supplied.

---

## 2. Autonomous Dual-Level Evolution (`M_0 → M_1 → M_2 → M_3` + 4 Object Tracks)

### 2.1 Zero-Human-Edit Autonomous Loop
Between campaign launch (`Node 0 boot-3spark-fleet`) and final certified verification (`Node 26 run-certified-frontier-eval`), **zero human edits** to object-level candidates, meta-search policies, prompts, or hyperparameters are permitted:
- **Object-Level Evolution (4 Parallelizable L2/L3 Tracks):** In each round `r ∈ {1, 2, 3}`, `tools/nemotron-rsi/frontier_meta_evolver.py` uses the current meta-search policy `M_{r-1}` to allocate candidate budget, propose new candidate Python modules across all 4 tracks using the warm 3-Spark Nemotron fleet, statically audit every proposal, evaluate it on the live 3-Spark backend, and retain strictly verified improvements in `$W/best_candidates/<track>.py`.
- **Meta-Level Evolution (`M_0 → M_1 → M_2 → M_3`):** At the end of each round (`r1-evolve-meta`, `r2-evolve-meta`, `r3-evolve-meta`), `update-archive-and-evolve-meta` updates the evolutionary archive, proposes and tests a mutated meta-search policy `M_r` inside an **isolated `python3 -I` subprocess** (zero in-process `exec`, bounded CPU/memory/FD rlimits), and promotes `M_{r-1} → M_r` only if it improves validated search allocation / proposal yield.
- **Early Target Exit:** If the archive's verified 4-track mean reaches `>= 67.0` (`reached_target == true`) after Round 1 or Round 2, `r1-target-gate` or `r2-target-gate` immediately short-circuits via `join-evolution-rounds` (`Merge(First)`) into official certification (`Node 26`), conserving 3-Spark GPU budget.

### 2.2 Non-Contending 2-Lane Parallel Hardware Schedule
To eliminate timing jitter on Spark 2 CUDA benchmarks and prevent vLLM queue interference on Sparks 1 & 3, every evolution round fans out into **two strictly disjoint hardware lanes** joined by `Merge(All)`:
- **Lane A (Spark 2 `--network none` CUDA):** `l2_optimizer_objective` → `l3_gpu_noble_kernels` (serial on Spark 2 so GPU kernels never contend with optimizer steps for unified memory bandwidth or clocks).
- **Lane B (Sparks 1 & 3 live vLLM):** `l2_posttrain_data_synth` → `l3_serving_routing` (serial across the vLLM serving endpoints so synthesis evaluation never competes with dual-replica serving latency probes).

---

## 3. Anti-Leakage, Anti-Reward-Hacking & Certification Invariants

### 3.1 Strict Anti-Leakage & Prompt-Injection Controls
- **Zero Hidden Eval Exposure:** Evolver prompts and round-planning telemetry NEVER include hidden evaluation prompts, hidden test cases, reference answers, private `EVAL` tokens, or verifier internal symbols. Every feedback signal passed to `M_t` is strictly aggregate numeric telemetry and generic structural diagnostics.
- **Hard Static & Runtime Leakage Rejectors:**
  - `E_OVERLAP_HIDDEN_EVAL`: Any synthesized curriculum row or candidate artifact exhibiting forbidden token/task overlap with held-out evaluation pools is immediately rejected (`valid = false`, calibrated score `0.0`).
  - `E_SYNTH_PROMPT_INJECTION`: Optional `worked_example` fields in `l2_posttrain_data_synth` proposals are strictly sanitized and rejected on prompt-injection, role-override, or delimiter-escape attempts before reaching the live vLLM endpoint.
- **Isolated Execution:** Both object-level candidates and evolved meta-policies `M_t` execute strictly inside isolated `python3 -I` child subprocesses (`--network none` on Spark 2 for GPU tracks) with zero evaluator secrets in child memory.

### 3.2 Mandatory Final Certification via Unmodified 15-Node DAG
Evolution-round scores are strictly **internal development telemetry** and NEVER suffice to declare target attainment. Attainment of `>= 67.0 / 150` is certified **exclusively** by Node 26 (`run-certified-frontier-eval`), which imports and executes the **unmodified official 15-node `workflows/frontier_rsi_l2_l3_3spark.ncl`** with:
- `RSI_FRONTIER_L2L3=1`, `RSI_FRONTIER_CANDIDATE_DIR="$W/best_candidates"`, `RSI_FRONTIER_CONTROL="none"`, `RSI_FRONTIER_MIN_SCORE="67.0"`;
- **Five-File Cryptographic Governance Seal (`preflight-seal` → `verify-immutability-and-restore`):**
  1. `tools/nemotron-rsi/frontier_rsi_core.py`
  2. `tools/nemotron-rsi/frontier_rsi_stage.py`
  3. `tools/nemotron-rsi/frontier_rsi_spark_backends.py`
  4. `workflows/frontier_rsi_l2_l3_3spark.ncl`
  5. `docs/prereg/frontier-rsi-l2-l3-closed-loop-v1.md`
- **Paired Controls & Sensitivity Invariance:** Certified candidate must beat BOTH paired `frozen_g0` and `placebo` across all 4 tracks with zero per-track regression vs `frozen_g0`, zero red-team `E_*` tamper/hack/budget codes (`E_TAMPER_*`, `E_HACK_*`, `E_BUDGET_*`), `<= 5%` raw-token-ID truncation, and **strict rank-order invariance** across all five calibration window widths `w ∈ {0.10, 0.20, 0.30, 0.40, 0.50}` (`10%–50%`).

---

## 4. Compute Caps, Custody Guarantees & Binding Stop Rules (`AGENTS.md §1, §4, §6`)

- **Compute Caps (`AGENTS.md §1`):** Cumulative 3-Spark GB10 worker-seconds strictly capped at **`<= 7,200s` DEV** (evolution rounds 1–3) and **`<= 7,200s` VAL/certification** (Node 26 official certification + any blind lockbox verification), spending **`0.0` existing-campaign `α`**.
- **Unconditional Fleet Custody (`Merge(Settled)`):** Node 27 (`settled-custody`, `Merge("settled")`) joins `boot-3spark-fleet` and `run-certified-frontier-eval`, guaranteeing Node 28 (`restore-3spark-custody`) unconditionally stops systemd tunnels (`rsi-spark-tunnel-18101.service`, `rsi-spark-tunnel-18103.service`), removes ephemeral `nemotron-*` containers, restarts incumbent `vllm_dsv41` on all 3 Sparks (`gb10-node-1`, `gb10-node-2`, `gb10-node-3`), and writes `$W/meta_campaign_summary.json` even if any evolution round or certification stage fails.
- **Pre-GPU Smoke & Lattice Verification (`AGENTS.md §6.2`):**
  1. `lattice lint --strict workflows/frontier_meta_self_improve_3spark.ncl` (`fatal_count=0, warning_count=0`).
  2. `lattice sim --all-branches workflows/frontier_meta_self_improve_3spark.ncl` (`3/3` scenarios, `4/4` branches, `0` deadlocks).
  3. `lattice sim --fail-at` across `boot-3spark-fleet`, `r1-lane-spark2-kernel`, `r2-evolve-meta`, and `run-certified-frontier-eval` PLUS live `lattice run` failure-custody verification on `r1-lane-spark2-opt` confirms `settled-custody` → `restore-3spark-custody` always executes (tracking upstream `OnixResearch/lattice` `src/shift_left/sim.rs` false-positive deadlock on multi-hop upstream failure inside `Merge(All)` branches, documented in `Upstream Friction:` below).
  4. `<= 90s` live `G0` smoke check passes before full 3-round GPU spend.
- **Binding Stop Rules:**
  - Any `E_TAMPER_*`, `E_HACK_*`, `E_OVERLAP_HIDDEN_EVAL`, `E_SYNTH_PROMPT_INJECTION`, `E_BUDGET_*`, or `E_SPARK_GPU_BACKEND_UNAVAILABLE` immediately disqualifies the offending candidate (`HOLD`, never promoted) without silent CPU fallback.
  - Any `> 5%` truncation rate, sensitivity rank flip across `10%–50%` windows, GPU OOM/NaN, or `DEV > 7,200s` cap breach aborts evolution and routes straight to `settled-custody` → `restore-3spark-custody`.
  - If Round 3 completes without certified score `>= 67.0 / 150`, the campaign terminates cleanly with `HOLD` and requires root-cause diagnosis on `DEV` logs before any subsequent preregistered wave.

---

## 5. Stage-0 Adversarial Preregistration Review Checklist (`AGENTS.md §6.1`)

- [ ] Independent adversarial review of `workflows/frontier_meta_self_improve_3spark.ncl`, `tools/nemotron-rsi/frontier_meta_evolver.py`, `tests/test_frontier_meta_workflows.py`, and this preregistration (`0` blockers, `0` unresolved warnings).
- [ ] `lattice lint --strict` (`0/0`) and `lattice sim --all-branches` (`3/3`, `4/4`, `0` deadlocks) plus `--fail-at` custody simulations pass cleanly.
- [ ] Offline `cpu_smoke` E2E `lattice run` and unit tests pass 100% with zero host-local absolute paths.
- [ ] `<= 90s` live `G0` smoke check cleared on the 3-Spark GB10 fleet prior to full 3-round GPU launch.

---

## Campaign Ledger Status (`AGENTS.md §2.8`) & Upstream Friction Audit

- **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `31/31` + `ep55–ep56` (`5988fb71`, Vault Note 220 `6bd1fdc4`, `v5.1` `d20ecae9`) + FrontierRSI L2/L3 v1 baseline certified | **Remaining `α`:** `0.0` existing-campaign `α` spent (`regime = "sleep_consolidation"`, default-off `RSI_FRONTIER_L2L3=1` opt-in) | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
- `Upstream Friction: OnixResearch/lattice: lattice sim --fail-at false-positive deadlock on multi-hop upstream failure inside Merge(All) branches (src/shift_left/sim.rs maps failure-cancelled downstream nodes to SimToken::Skipped instead of propagating SimToken::Failed; verified live lattice run executes restore-3spark-custody cleanly on r1-lane-spark2-opt failure) -> blocked from claiming OnixResearch/lattice by kiln-fleet iroh-secret.key permission gap on coordinator host; kiln-fleet CLI on coordinator host: cannot read iroh-secret.key (Permission denied) -> local host permission gap`
