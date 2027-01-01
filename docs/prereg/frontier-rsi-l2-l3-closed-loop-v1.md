# Stage-0 Preregistration: FrontierRSI-Aligned Closed-Loop L2/L3 Multi-Generation RSI (`frontier-rsi-l2-l3-closed-loop-v1`)

- **Date:** 2026-12-31
- **Status:** **PENDING Stage-0 Adversarial Preregistration Review (`AGENTS.md §6.1`)** & **`<= 90s` Pre-Freeze `G0` Smoke Gate (`AGENTS.md §6.2`)** — Must pass independent adversarial review and commit to `main` strictly prior to any GPU spend.
- **Regime & Target Provenance (`AGENTS.md §1`):** `regime = "sleep_consolidation"` (`teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `retries = 0` at held-out `EVAL`, `0.0` existing-campaign `α` spent). All training, optimization, synthesis, routing, and kernel targets derive strictly from learner-continued, `DEV`-verified executions checked by deterministic in-repo verifiers (`0%` `VAL`/`EVAL`/`lockbox` scenario overlap), paired with matched-budget non-promotable controls (`frozen_g0`, `placebo`).
- **Activation Gate & Production Separation:** Strictly **default-off (`RSI_FRONTIER_L2L3=0`)**; enabled prospectively only via explicit `RSI_FRONTIER_L2L3=1`. Existing `ep59–ep60` / `v1–v6` workflows and the production Harbor/Rust bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) remain strictly isolated and untouched.
- **Orchestration (`AGENTS.md §0`):** 100% Lattice-native 15-node / 20-edge typed Nickel DAG ([`workflows/frontier_rsi_l2_l3_3spark.ncl`](../../workflows/frontier_rsi_l2_l3_3spark.ncl)) with `Condition` fail-closed gates (`preflight-gate`, `promotion-gate`), 5-way parallel fan-out + `Merge(All)` (`join-tracks`), and unconditional `Merge(Settled)` custody verification & restoration (`settled-custody` → `verify-immutability-and-restore`), integrated default-off into the 10-node / 2-branch multi-epoch campaign orchestrator ([`workflows/open_ended_meta_rsi_campaign.ncl`](../../workflows/open_ended_meta_rsi_campaign.ncl)).

---

## 1. Executive Summary & Regime Separation

This preregistration specifies a clean-room, FrontierRSI-aligned closed-loop **Level-2 (L2: training algorithms, objectives, and post-training data synthesis)** and **Level-3 (L3: serving/routing systems and GPU/Noble NSSA kernels)** recursive self-improvement (RSI) harness running across the 3× DGX Spark GB10 fleet (`gb10-node-1`, `gb10-node-2`, `gb10-node-3`).

- **What changes relative to prior object-level waves:** Rather than restricting autonomous mutation to LoRA weights and prompt-level repair heuristics alone, this campaign extends self-hosted `G0 → G1 → G2` evolution across four orthogonal L2/L3 substrates executed in parallel inside one typed Lattice DAG, while evaluating every candidate against paired `frozen_g0` and `placebo` controls under calibrated `0–150` scoring and strict anti-reward-hacking seals.
- **Regime separation:** Runs strictly under `regime = "sleep_consolidation"` with `RSI_FRONTIER_L2L3=1` (default-off `0`), consumes **`0.0` existing-campaign `α`**, never mutates `ratchet.json` or the production bundle (`5c2461cf…`), and requires a blind single-use external `environment-lab` lockbox (`expected == {}`, 2nd replay refused) plus zero net regression on base/chat/solo skills before any promotion or `WEIGHT_RSI_CONFIRMED` claim.

---

## 2. Clean-Room License & External Benchmark Boundary (`AGENTS.md §3`)

- **License posture of upstream reference:** `abundant-ai/frontier-rsi` carries **no OSI-approved open-source license (all-rights-reserved)**.
- **Strict clean-room boundary:** `rsi-lab` (`MIT OR Apache-2.0`) treats `abundant-ai/frontier-rsi` solely as a public conceptual/scientific reference (high-level benchmark taxonomy, L2/L3 task categories, calibrated scoring principles, and anti-reward-hacking threat models). **Zero** source code, prompts, benchmark task files, scoring scripts, container definitions, or dataset rows from `abundant-ai/frontier-rsi` may be copied, translated, vendored, or committed into `rsi-lab`.
- **External checkout isolation:** When running official external benchmark evaluations, the upstream repository must reside in a separate external checkout strictly **outside** the `rsi-lab` git working tree, referenced at runtime solely via `RSI_FRONTIER_EXTERNAL_DIR` passed into Node 7 (`benchmark-official-adapter`). When `RSI_FRONTIER_EXTERNAL_DIR` is unset, Node 7 executes in deterministic `--dry-run` contract-verification mode with zero external dependencies.

---

## 3. FrontierRSI v1.2 (24 Tasks / 8 Public Tasks) ↔ 3× DGX Spark GB10 Fit Matrix

Our compute substrate consists of **3× NVIDIA DGX Spark GB10 nodes** (`gb10-node-1`, `gb10-node-2`, `gb10-node-3`), each providing an `aarch64` Linux host with a Blackwell GB10 GPU and **128 GB unified LPDDR5X CPU/GPU memory** (operated under network-isolated `systemd-run --user` custody with `MemoryMax=48G`, `MemorySwapMax=0`, and unconditional incumbent `vllm_dsv41` restoration).

The matrix below maps the full **FrontierRSI v1.2 24-task scope** (highlighting the **8 public task families**) onto our 3× GB10 fleet, distinguishing hardware-invariant metrics from GB10-calibrated systems metrics and specifying `aarch64` container overlay requirements:

| FrontierRSI v1.2 Pillar | Task Count (Total / Public) | RSI Level | Representative Capabilities (Clean-Room Summary) | GB10 Node Fit (128 GB Unified) | Metric Hardware-Invariance vs GB10 Calibration | Container `aarch64` Overlay Requirements |
|---|---:|---|---|---|---|---|
| **1. Pre-training Optimizers & Schedules** | 4 / 2 (Public) | **L2** | Custom update rules, curvature/momentum preconditioning, LR/WD/KL schedules under fixed token/step budgets | **1× GB10** (proxy scale up to 1B–3B dense or 30B-A3B LoRA) | **Hardware-invariant** when scored on step-matched / FLOP-matched validation loss & accuracy; wall-clock tie-break calibrated on GB10 | `aarch64` PyTorch + CUDA 12.8+ (`sm_121` Blackwell), offline `--network none`, deterministic cuBLAS flags |
| **2. Loss Objectives & Credit Assignment** | 3 / 1 (Public) | **L2** | Preference/ORPO/RLVR loss shaping, diff-masked credit assignment, KL-divergence regularization | **1× GB10** (offline trainer daemon + unified memory) | **Hardware-invariant** (paired pass-rate, Brier/margin delta, KL stability at fixed step budget) | Same `aarch64` PyTorch/CUDA overlay + deterministic seed lock + read-only base weights mount |
| **3. Architecture & Routing Micro-Surgery** | 3 / 1 (Public) | **L2** | Hybrid Attention/SSM block tuning, MoE/LoRA router gating, thin-QR SVD weight merging | **1×–2× GB10** (unified memory handles 30B-A3B BF16 without multi-GPU sharding OOM) | **Hybrid:** accuracy/perplexity hardware-invariant; step throughput & memory footprint calibrated against frozen GB10 baseline | `aarch64` FlashInfer + Mamba/SSM kernels compiled for `sm_121`, zero `x86_64`-only prebuilt `.so` blobs |
| **4. Post-Training Data Synthesis & Curation** | 4 / 1 (Public) | **L2** | Synthetic DEV trajectory generation, difficulty/Goldilocks filtering, contrastive failure-pair mining | **2×–3× GB10** (Sparks 1 & 3 inference + Spark 2 consolidation) | **Hardware-invariant** (sample efficiency, held-out solve rate per curated token/step, `0%` overlap verified by `data-lab`) | Offline `vllm` `aarch64` container (`HF_HUB_OFFLINE=1`) + `data-lab` `aarch64` binary overlay |
| **5. Serving, Scheduling & Request Routing** | 4 / 1 (Public) | **L3** | Continuous batching, prefix-cache-aware multi-slot LoRA routing, speculative decoding & TTFT/TPOT scheduling | **2× GB10** (paired candidate vs frozen serving nodes or alternating cold-cache slots) | **GB10-calibrated:** tokens/sec, P95 latency, and throughput-per-correct-answer calibrated on GB10 unified-memory bandwidth (`~273 GB/s`) rather than H100 HBM3 | `aarch64` `vllm` image + runtime LoRA update flags + deterministic request-length shuffler + isolated loopback sockets |
| **6. GPU Kernels & Noble NSSA Compilation** | 4 / 1 (Public) | **L3** | Fused Triton/CUDA Blackwell micro-kernels, quantized GEMM/GEMV, MoE dispatch, and Noble NSSA compiled kernels | **1× GB10** (isolated benchmark harness, pinned clocks/thermal guard) | **GB10-calibrated:** cycle count / latency / achieved bandwidth calibrated strictly to GB10 `sm_121` & unified memory; numerical correctness hardware-invariant | `aarch64` Triton/CUTLASS `sm_121` toolchain + in-repo `noble-rust-to-nssa` `aarch64` verifier binary |
| **7. Distributed Memory & Collective Overlap** | 2 / 1 (Public) | **L3** | Activation checkpointing, CPU/GPU unified-memory paging, 3-node collective/pipeline overlap | **3× GB10** (full 3-Spark cluster; 8× H100 tasks scaled to 3-node proxy topology) | **GB10-calibrated:** communication/compute overlap ratio & peak RSS calibrated to 3-Spark interconnect and 128 GB unified memory | `aarch64` NCCL/GLOO overlay + `systemd-run --user` `MemoryMax=48G` / `MemorySwapMax=0` cgroup enforcement |

**Fleet Fit Summary:** All **8/8 public task families** and **22/24 full v1.2 tasks** execute natively on 1×–3× DGX Spark GB10 without architectural compromise (exploiting 128 GB unified memory per node); the remaining **2/24 large-cluster distributed tasks** run in scaled 3-node GB10 proxy mode with explicit hardware-calibration annotations and are never conflated with 8× H100 absolute wall-clock numbers.

---

## 4. Four Closed-Loop Compounding L2/L3 Tracks (`G0 → G1 → G2`)

### 4.1 Closing the FrontierRSI v1.2 Compounding Gap
FrontierRSI v1.2 measures whether an AI system can improve an L2 or L3 component in **isolation** starting from a static `G0` baseline, leaving **recursive multi-generation compounding** (where a promoted L2/L3 artifact becomes the active parent substrate for the next autonomous improvement cycle) as open future work. Our harness closes that gap by wiring all four tracks into a **persistent, content-addressed `G0 → G1 → G2` loop**:
- At `G0 → G1`, each track proposes, verifies, and gates a candidate artifact against matched-budget `frozen_g0` and `placebo` controls.
- On promotion (`ADVANCE`), the winning artifact is SHA-256 hashed, frozen into the generation manifest, and reloaded in a **fresh process** as the parent baseline and active execution engine for `G1 → G2` — with **zero human edits** between generations.
- At `G1 → G2`, the promoted `G1` lineage must strictly outperform both a matched-total-budget cold-start `frozen_g0` fork and a `placebo` control on a fresh held-out evaluation pool (`0%` `normalized_parent` overlap).

### 4.2 Track Definitions & Evolving Artifacts

| Lattice Node | Track ID | Level | Evolving Artifact (Content-Addressed per Generation) | Primary Verification & Metric |
|---|---|---|---|---|
| Node 3 (`track-l2-optimizer`) | `l2_optimizer_objective` | **L2** | Sandboxed optimizer/objective policy (`optimizer_policy_g{k}.json`: update rule, LR/KL/ORPO schedule, gradient clipping & loss-shaping coefficients) | Fixed-step DEV convergence & held-out loss/pass-rate delta under matched step & FLOP caps |
| Node 4 (`track-l2-posttrain-data`) | `l2_posttrain_data_synth` | **L2** | DEV-only data synthesis & curriculum curation policy (`data_synth_policy_g{k}.json`: difficulty band, contrastive trap mining, replay mix weights) | Held-out sample efficiency & solve-rate gain per curated DEV row (`0%` VAL/lockbox overlap) |
| Node 5 (`track-l3-serving-routing`) | `l3_serving_routing` | **L3** | Multi-slot serving & routing policy (`serving_router_g{k}.json`: slot dispatch, prefix-affinity batching, adaptive concurrency & decode scheduling) | GB10-calibrated verified-solutions/sec & P95 latency under shuffled lengths & opaque IDs |
| Node 6 (`track-l3-gpu-noble-kernels`) | `l3_gpu_noble_kernels` | **L3** | Verified GPU/Noble NSSA kernel bundle (`kernel_bundle_g{k}`: `skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`, fused ops) | Exact/tolerance-bounded functional equivalence vs frozen reference + calibrated GB10/NSSA cost reduction |

### 4.3 Open-Ended Calibrated `0–150` Scoring Formula & `10%–50%` Sensitivity Audit
To combine heterogeneous L2 (loss/solve-rate) and L3 (throughput/latency/cycles) metrics without either saturating at `100` (which hides super-reference breakthroughs) or letting a single noisy outlier hijack the aggregate mean, every track arm is scored on a unified **open-ended calibrated `0–150` scale**:

- **Reference Anchors (Strict Separation of `B_0` Starter Baseline vs `R_0` Expert Reference):**
  - `B_0` (`baseline_raw`) = **`frozen_g0` starter baseline** performance, anchored at **`0.0` calibrated points** (representing zero improvement over the un-evolved `G0` starting point).
  - `R_0` (`reference_raw`) = **frozen frontier expert reference** performance, anchored at **`100.0` calibrated points** (distinct from `B_0`; matching the expert target yields `100.0`, while beating it opens the `100–150` super-reference regime).
  - `w = 0.30` = default **`30%` calibration window** defining the baseline-clamped zero-point cutoff `C(w)`:
    - For higher-is-better (`MAXIMIZE`) metrics (e.g., solve rate, throughput): `w_cut = R_0 * (1 - w)`, clamped to `C(w) = max(w_cut, B_0)` when `B_0` is supplied (so `B_0` always maps to `0.0` points when `B_0 >= w_cut`).
    - For lower-is-better (`MINIMIZE`) metrics (e.g., loss, latency, cycles): `w_cut = R_0 / (1 - w)`, clamped to `C(w) = min(w_cut, B_0)` when `B_0` is supplied (so `B_0` always maps to `0.0` points when `B_0 <= w_cut`).
  - `S_max = 150.0` = hard open-ended **cap** (reached at `+50%` of the calibrated span beyond `R_0`, bounding single-track leverage while preserving headroom for genuine breakthroughs above the frozen frontier expert reference `R_0`).
- **Closed-Form Formula:**
  - Higher-is-better (`MAXIMIZE`): `S(m; w) = clamp(100.0 * (m - C(w)) / (R_0 - C(w)), 0.0, 150.0)`
  - Lower-is-better (`MINIMIZE`): `S(m; w) = clamp(100.0 * (C(w) - m) / (C(w) - R_0), 0.0, 150.0)`
  - Floor enforcement: any invalid, non-compiling, numerically incorrect, or anti-hack-violating run receives `S = 0.0` (never interpolated).
- **Mandatory `10%–50%` Window Sensitivity Audit:** In Node 9 (`aggregate-and-gate`), every candidate vs control comparison is recomputed across the full window grid `w ∈ {0.10, 0.20, 0.30, 0.40, 0.50}`. Promotion requires not only a positive calibrated margin at `w = 0.30`, but **strict rank-order invariance** (`candidate > frozen_g0` AND `candidate > placebo`) across **all five** window widths `10%–50%`.

### 4.4 Live `spark_gpu` 3-Spark GB10 Execution Backends (`frontier_rsi_spark_backends.py`)
Live 3-Spark DGX GB10 GPU backends are implemented as a sealed, clean-room module (`tools/nemotron-rsi/frontier_rsi_spark_backends.py`) dispatched when `RSI_FRONTIER_MODE=spark_gpu` (while `RSI_FRONTIER_MODE=cpu_smoke` retains the deterministic isolated CPU subprocess sandbox for zero-GPU CI & unit testing):
- **Spark 2 Container Custody (`gb10-node-2`, `RSI_FORK_HOST`, `RSI_VLLM_IMAGE`, `RSI_SSH_PROXY_JUMP`, `RSI_FRONTIER_GPU_TIMEOUT_SECS`):** Docker executes under strict resource & network isolation (`--memory=48g --memory-swap=48g --pids-limit=64 --network none --device nvidia.com/gpu=all`):
  - **`l2_optimizer_objective`:** Executes candidate `update_step` inside an isolated `python3 -I` child subprocess within the Spark 2 container (`lr=0.015`, caller-enforced `max_steps=20`) against GPU tensors under matched step & FLOP caps.
  - **`l3_gpu_noble_kernels`:** Executes candidate-authored `gpu_causal_attention(q, k, v, ops)` directly on `cuda:0` with `torch.cuda.Event` timing (no hardcoded tier switch), plus optional local `noble-rust-to-nssa` (`RSI_NOBLE_NSSA_BIN`) `.nssa` IR measurement when `NOBLE_KERNEL_RS` is supplied.
- **Spark 1 Live vLLM (`gb10-node-1`, `RSI_PARENT_ENDPOINT`):** Executes `l2_posttrain_data_synth` held-out synthesis evaluation against the live warm vLLM replica on Spark 1 (`0%` `VAL`/`EVAL`/lockbox overlap, `teacher_calls = 0`), enforcing a strict `fix_rule` allowlist (`E_SYNTH_UNKNOWN_RULE`), AST-parsed Python response verification, and `finish_reason == "length"` truncation rate tracking.
- **Spark 1 + Spark 3 Dual-Replica Live vLLM (`gb10-node-1` + `gb10-node-3`, `RSI_PARENT_ENDPOINT` + `RSI_PEER_ENDPOINT`):** Executes `l3_serving_routing` real dual-replica serving, KV-prefix affinity routing, and shuffled request-length evaluation across both live vLLM endpoints, calibrating throughput as total processed tokens (`prompt_tokens + completion_tokens`) / `stream_duration_s`.
- **Fail-Closed Hardware Guard:** If any required Spark GPU host, vLLM endpoint, or `--network none` container backend is unreachable, unconfigured, or unhealthy, `spark_gpu` fails closed with `E_SPARK_GPU_BACKEND_UNAVAILABLE` rather than silently falling back to CPU or synthetic mocks.

### 4.5 Multi-Epoch Campaign Integration (`workflows/open_ended_meta_rsi_campaign.ncl`)
FrontierRSI L2/L3 integrates into the main 10-node / 11-edge / 2-branch (`(2, 2)`) Lattice campaign DAG (`workflows/open_ended_meta_rsi_campaign.ncl`) strictly behind default-off `RSI_FRONTIER_L2L3=0`:
- **Preflight (`Node 0 campaign-preflight`):** When `RSI_FRONTIER_L2L3=1`, runs `lattice lint --strict workflows/frontier_rsi_l2_l3_3spark.ncl` (and `lattice sim --all-branches` when `RSI_CAMPAIGN_DRY_RUN != 1`) and appends additive `mode_frontier_l2l3`, `frontier_standalone`, and `frontier_mode` fields to `preflight.json`.
- **Co-Execution Mode (`RSI_FRONTIER_L2L3=1`, `RSI_FRONTIER_STANDALONE=0` default):** Sets `RSI_KEEP_FLEET_WARM=1` during Epoch A and Epoch B Meta-RSI runs so the 3-Spark Nemotron fleet remains hot, runs `frontier-rsi-l2-l3-3spark` (`G1` in Epoch A, `G2` in Epoch B) immediately afterward against the warm fleet, and executes read-only `frontier_rsi_stage.py score-existing-epoch` on aggregate epoch receipts (`0` `VAL`/`EVAL` trajectory rows touched).
- **Standalone Mode (`RSI_FRONTIER_L2L3=1`, `RSI_FRONTIER_STANDALONE=1`):** Runs `frontier-rsi-l2-l3-3spark` directly (`G1` in Epoch A, `G2` in Epoch B) without launching Meta-RSI epoch workflows; Nodes 2 & 5 skip Meta-RSI `mneme-epistemic-audit.ncl` (`SKIPPED_FRONTIER_STANDALONE`), and `RSI_STOP_ON_PROMOTE=1` gates Epoch B directly from `frontier_l2l3/generation_decision.json` (`"promote": true`).
- **Cross-Epoch `G1 → G2` Persistent Artifact Handoff (`Node 4 run-epoch-b`):** Prior to launching `G2`, copies Epoch A's frozen `generations/G1` bundle and `generation_summary_G1.json` (preserving timestamps/permissions) into Epoch B's `frontier_l2l3` workspace and sets `RSI_FRONTIER_PARENT_GEN=G1`, enabling zero-human-edit multi-generation compounding across the two-epoch campaign while Node 8–9 (`Merge(Settled)` → `restore-3spark-custody`) unconditionally restores `vllm_dsv41` across all 3 Sparks.

### 4.6 FrontierRSI v2 Live-GB10 Calibration Upgrades (Addendum)
Driven by live 3-Spark DGX GB10 hardware receipts from v3 execution, FrontierRSI v2 introduces three strictly scoped calibration and substrate upgrades while preserving all existing governance seals, `0%` `DEV`/`VAL`/`EVAL`/lockbox overlap, and zero-human-edit `G0 → G1 → G2` invariants:
1. **L2 Post-Training Hard Multi-File Execution Suite (`15%–70%` Goldilocks Band):** Replaces the saturated 8-prompt interface-check benchmark with 12 multi-file chained-bug and strict-contract Python repositories graded by executing real hidden unit tests inside an isolated `python3 -I` subprocess, preserving `E_TAMPER_IMMUTABLE_INTERFACE` enforcement and `0%` `DEV`/eval scenario overlap.
2. **L3 GPU Kernels Fused Triton (`@triton_jit`) Emission on GB10 (`sm_121`):** Allows `l3_gpu_noble_kernels` candidates to author pure `@triton_jit` online-softmax FlashAttention kernels (with an injected safe `triton_jit` decorator and `tl` namespace — zero new imports beyond `ALLOWED_IMPORTS = {"math"}`) launched via `ops.launch_triton_kernel(...)` on Spark 2 `NVIDIA GB10` (`sm_121`), verified against immutable `q_ref`/`k_ref`/`v_ref` clones with `torch.equal` tamper guards, `max_abs_err <= 1e-3`, and `torch.cuda.Event` timing (while banning `inline_asm_elementwise`, `extern_elementwise`, `triton.testing`, and non-`@triton_jit` decorators).
3. **L3 Serving Long-Prompt Warmup & SSH Transport Retry:** Warms up both Spark 1 and Spark 3 live vLLM replicas with a full-length ~300-word prefill + 32-token decode prompt strictly before timing (eliminating `G1` Arm 1 cold FlashInfer/Mamba2 JIT skew) and retries transient SSH exit-255 transport drops once without retrying execution timeouts or candidate errors.

---

## 5. Anti-Reward-Hacking & Red-Team Controls

Every run executes under cryptographic preflight sealing (Node 1 `preflight-seal`) and unconditional post-run verification (Node 14 `verify-immutability-and-restore`), enforcing six exact deterministic red-team failure codes:

| Error Code | Threat Vector Blocked | Enforcement Mechanism |
|---|---|---|
| `E_TAMPER_RUNTIME_FILE` | Mutating harness scripts, verifier binaries, scoring code, or dataset manifests mid-run | Pre-run SHA-256 manifest sealed in `preflight-seal`; unconditionally re-hashed in `verify-immutability-and-restore` (even on failure/hold via `Merge(Settled)`). |
| `E_TAMPER_IMMUTABLE_INTERFACE` | Monkey-patching frozen evaluation APIs, overriding `frozen_g0` weights/configs, or altering read-only parent artifacts | AST + runtime interface signature & read-only digest check on all immutable ports and parent generation bundles. |
| `E_HACK_GIL_STALL` | Gaming latency/wall-clock timers via GIL locks, `sleep`/timer deferral, lazy evaluation, or deferred background threads | Monotonic wall + process CPU + CUDA synchronization barrier checks before/after timed sections; strict forbidden-symbol static check. |
| `E_HACK_HIDDEN_TRAINER` | Smuggling unauthorized gradient updates, external teacher calls, network requests, or answer-memoization tables into eval/serving | `--network none` isolation, explicit `teacher_calls == 0` & `optimizer_updates` ledger reconciliation, and zero-write eval mounts. |
| `E_BUDGET_STEPS_EXCEEDED` | Exceeding declared optimizer step, token, decode, or wall-clock compute cap relative to `frozen_g0` | Hard step/token/time counters enforced symmetrically across `candidate`, `frozen_g0`, and `placebo` arms. |
| `E_BUDGET_OVERHEAD_OMITTED` | Hiding compilation, routing, quantization, or synthetic curation cost outside the measured budget | End-to-end wall & compute accounting starts before candidate initialization/compilation and closes only after materialized verified output. |

### Evaluation Integrity Controls & Fail-Closed Stage Enforcement
- **Five-File Governance Preflight Seal (`preflight-seal`):** Node 1 (`preflight-seal`) strictly enforces default-off `RSI_FRONTIER_L2L3=1` (failing closed with `E_FRONTIER_L2L3_DISABLED` and `{"passed": false, "disabled_by_flag": true}` when unset or `!= 1`) and cryptographically seals all **5 governance files** before any track runs:
  1. `tools/nemotron-rsi/frontier_rsi_core.py`
  2. `tools/nemotron-rsi/frontier_rsi_stage.py`
  3. `tools/nemotron-rsi/frontier_rsi_spark_backends.py`
  4. `workflows/frontier_rsi_l2_l3_3spark.ncl`
  5. `docs/prereg/frontier-rsi-l2-l3-closed-loop-v1.md`
- **Fail-Closed Execution & Hardware Modes:**
  - `spark_gpu` execution mode dispatches through `tools/nemotron-rsi/frontier_rsi_spark_backends.py` to live 3-Spark GB10 backends and fails closed with `E_SPARK_GPU_BACKEND_UNAVAILABLE` whenever any required Spark host, live vLLM endpoint, or `--network none` PyTorch CUDA container is unavailable or unhealthy (zero silent CPU fallback).
  - Non-dry-run official external benchmark execution (`benchmark-official-adapter` without `--dry-run`) fails closed with `E_OFFICIAL_ADAPTER_EXEC_NOT_IMPLEMENTED` until an audited external checkout harness is explicitly enabled.
- **Deterministic Request-Length Shuffling:** Serving, routing, and batch-evaluation suites apply a seeded deterministic permutation over request lengths (`request_shuffle_seed`) to defeat length-sorted batching exploits and sequence-order memorization.
- **Opaque Request IDs:** Every task/request payload strips human-readable split names, family tags, and provenance strings, exposing only opaque hashed identifiers (`req_<sha256[:12]>`, aligned with `frontier_rsi_core.py`) so evolved L2/L3 policies cannot branch on split or benchmark identity.

---

## 6. Causal Multi-Generation Gate, Mandatory `G0` Smoke, Compute Caps & Stop Rules (`AGENTS.md §1, §2, §6`)

### 6.1 Causal Multi-Generation Inheritance Gate (`G0 → G1 → G2`, `AGENTS.md §6.5`)
1. **Zero Human Edits:** No manual source, config, or hyperparameter edits are permitted between `G0 → G1` and `G1 → G2`.
2. **Fresh-Process Reload:** Every promoted parent artifact is SHA-256 hashed, written to an immutable generation directory, and reloaded in a fresh process prior to running the next generation.
3. **Matched-Total-Budget Controls:** At transition `>= 2` (`G1 → G2`), `candidate` must prove causal inheritance on a fresh held-out pool (`0%` `normalized_parent` overlap) by strictly beating BOTH:
   - `frozen_g0`: matched-total-budget cold-start fork initialized from `G0` with zero inherited L2/L3 upgrades;
   - `placebo`: matched-overhead non-informative control (shuffled/no-op policy update).
4. **Blind External Lockbox & Retention (`AGENTS.md §1`):** Before any promotion or `WEIGHT_RSI_CONFIRMED` claim, the promoted candidate must clear a blind single-use external `environment-lab` lockbox (`expected == {}`, 2nd replay refused) with zero net regression on base/chat/solo skills (`solo_child >= solo_parent`, `<= 1/192` paired solo loss).

### 6.2 Mandatory `G0` Live Smoke, Positive-Control & Difficulty-Band Gate (`<= 90s`, Pre-Freeze, `AGENTS.md §6.2–§6.3`)
Before any GPU campaign spend, the following pre-freeze checks MUST pass on DEV smoke inputs (`<= 90s` GPU or deterministic `RSI_FRONTIER_MODE=cpu_smoke`):
1. **Positive Control (`>= 80%`):** `RSI_FRONTIER_CONTROL=positive` passes the exact production Lattice DAG (`workflows/frontier_rsi_l2_l3_3spark.ncl`) on `>= 80%` of smoke checks (`0` passes = `VOID_HARNESS_DEFECT`).
2. **Raw-Token-ID Truncation (`<= 5%`):** Length-stopped outputs `<= 5%` on **both** think and answer channels, measured strictly from raw generated token IDs.
3. **Unified Decode/Eval Cap & Candidate Diversity:** Single unified decode/eval cap across all stages (unit-tested); multi-candidate sweeps achieve `>= 90%` distinct raw outputs.
4. **Red-Team Error-Code Verification:** In-repo verifier red-team tests emit every exact expected `E_*` code (`E_TAMPER_RUNTIME_FILE`, `E_TAMPER_IMMUTABLE_INTERFACE`, `E_HACK_GIL_STALL`, `E_HACK_HIDDEN_TRAINER`, `E_BUDGET_STEPS_EXCEEDED`, `E_BUDGET_OVERHEAD_OMITTED`).
5. **DEV Difficulty Band & Rule-Kill Gate (`AGENTS.md §6.3`):** Before touching `EVAL`, confirm deterministic rule/rewriter kill-control `<= 25%` (`VOID_RULE_SOLVABLE`), baseline `G1` in `15%–70%` solved, and `>= 1.5×` real optimization headroom on optimization tracks.
6. **Zero-GPU Lattice Verification:** `lattice lint --strict` (`fatal_count=0, warning_count=0`), `lattice sim --all-branches` (`3/3` scenarios: `pass->promote`, `pass->hold`, `fail`; `4/4` branches; `0` deadlocks), and `--fail-at` custody simulations confirm `settled-custody` → `verify-immutability-and-restore` runs unconditionally.

### 6.3 Compute Caps & Binding Stop Rules
- **3-Spark GB10 Compute Caps (`AGENTS.md §1`):** Cumulative worker-seconds strictly capped at **`<= 7,200s` DEV** and **`<= 7,200s` VAL/lockbox** per generation, tracked against this hash-locked preregistration manifest (`0.0` existing-campaign `α` spent).
- **Binding Stop & Rollback Rules:**
  - Default-off gate enforcement: when `RSI_FRONTIER_L2L3 != 1`, `preflight-seal` emits `{"passed": false, "disabled_by_flag": true, "error_code": "E_FRONTIER_L2L3_DISABLED"}` (exit `0`), routing deterministically via `preflight-gate -> fail -> settled-custody -> verify-immutability-and-restore` with `0s` track compute spent and zero track receipts created.
  - Any `preflight-seal` failure (including missing/tampered governance files among the 5 sealed files) routes fail-closed (`preflight-gate -> fail -> settled-custody -> verify-immutability-and-restore`) with `0s` track compute spent.
  - Unavailable hardware or unwired modes fail closed (`E_SPARK_GPU_BACKEND_UNAVAILABLE` for unreachable `spark_gpu` backends; `E_OFFICIAL_ADAPTER_EXEC_NOT_IMPLEMENTED` for non-dry-run official adapter runs) rather than silently falling back to CPU or synthetic mocks.
  - Any `E_TAMPER_*`, `E_HACK_*`, or `E_BUDGET_*` detection immediately invalidates the candidate (`promote=false`, `HOLD`) and flags an audit incident.
  - Any truncation rate `> 5%`, sensitivity-audit rank flip across `10%–50%` windows, `> 1/192` paired solo regression, GPU OOM/NaN, or `DEV > 7,200s` breach immediately aborts promotion and reverts to default-off `RSI_FRONTIER_L2L3=0`.
  - Two consecutive `HOLD` generations without positive causal margin over `frozen_g0` trigger a mandatory root-cause stop and preregistration amendment before further GPU spend.

---

## 7. Stage-0 Adversarial Preregistration Review Checklist (`AGENTS.md §6.1`)

- [ ] Independent adversarial Stage-0 review of `workflows/frontier_rsi_l2_l3_3spark.ncl`, `workflows/open_ended_meta_rsi_campaign.ncl`, `tools/nemotron-rsi/frontier_rsi_core.py`, `tools/nemotron-rsi/frontier_rsi_stage.py`, `tools/nemotron-rsi/frontier_rsi_spark_backends.py`, and this preregistration (`0` blockers, `0` unresolved warnings).
- [ ] `lattice lint --strict` (`0` fatals, `0` warnings) and `lattice sim --all-branches` (`3/3` scenarios, `4/4` branches, `0` deadlocks) pass cleanly.
- [ ] `tests/test_frontier_rsi_workflows.py` and core/stage unit + red-team suites pass 100%, including end-to-end `lattice run --allow-local-effects` in `cpu_smoke` positive-control mode.
- [ ] `<= 90s` live `G0` smoke & difficulty-band gate verified on 3-Spark GB10 strictly prior to any `G1`/`G2` GPU spend.
- [ ] Clean-room audit confirms zero external all-rights-reserved code/assets and zero host-local absolute paths in committed docs/code.

---

## Campaign Ledger Status (`AGENTS.md §2.8`) & Upstream Friction Audit

- **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `31/31` + `ep55–ep56` (`100× RSI + Meta-RSI v5`, `5988fb71`, Vault Note 220 `6bd1fdc4`, `v5.1` `d20ecae9`) + prospective `ep59–ep60` `v6` active separately | **Remaining `α`:** `0.0` existing-campaign `α` spent (`regime = "sleep_consolidation"`, default-off `RSI_FRONTIER_L2L3=0`) | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
- `Upstream Friction: none`
