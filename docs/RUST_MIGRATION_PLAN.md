# Pure-Rust Migration Blueprint for `rsi-lab`

> **Goal**: Eliminate Python (`python/**/*.py`, `pyproject.toml`, `uv.lock`, `.venv`, PyTorch/Triton/FLA) end-to-end from `rsi-lab` across three verifiable stages, preserving bit-for-bit custody/provenance and exact mathematical/behavioral parity at every cutover boundary.
>
> **Status**: **Stage 1, Stage 2 & Stage 3 Completed** on branch `feat/pure-rust-rsi-lab`. Real safetensors GPU weight loading in `CudaResidentBackend` passed live `NVIDIA GB10` (`sm_121`) parity on `gb10-node-2`, all frozen configs/ledgers/event logs relocated byte-identically from `python/configs/` -> `configs/`, and `python/` has been deleted completely (`0` tracked files under `python/`).

---

## 1. Existing Rust Workspace Capabilities (Baseline Inventory)

Before Stage 1 (`HEAD = 270a589a`), the workspace contained **7 Rust crates** (`112` `.rs` files, `83,642` LOC) that already cover the core runtime, CUDA/CPU inference, protocol, and early weight-compiler primitives:

| Crate | `.rs` Files | LOC | Core Existing Capabilities |
| :--- | ---: | ---: | :--- |
| `crates/swarm-core` | 60 | 51,632 | Full multi-agent actor runtime (`Agent`, `Driver`, `Environment`, `Node`), `DecisionPolicy` parity defaults (`#116`), `Scenario` + canonical `blake3` hashing, `SharedDb` (SQLite), `SourceMemory`, `Contradiction`, `Growth`, `Eval`, `Persist`, `iroh`/`irpc` transport, 25 integration test suites. |
| `crates/swarm-model` | 19 | 11,705 | Inference backend abstraction (`NativeG1jClefBackend`, `G1jCpu`, `Rwkv7Accelerator`, `RwkvTokenizer`, `WeightFile`, `ShardedBackend`, `DeterministicTestBackend`), `ActionEmbeddingCache`, `stream_text`, MessagePack UDS adapter protocol (`adapter/`). |
| `crates/rsi-tools` | 18 | 8,025 | Dependency-free `safetensors` v1 reader/writer, `ProjectionHead` f32/f64 forward + checkpoint verification, custody parallel tree digests (`rayon`), Student-t95 ablation, Option A gate, Plan IR (`#135`), GDN probe, f64 FISTA box-dual QP (`qp.rs`), analytical VJP + Jacobi SVD (`vjp.rs`), trace audit/diff, world hash/pool filter, round orchestrator. |
| `crates/swarm-cuda` | 8 | 7,729 | Zero-dependency runtime `libcuda.so.1` FFI + `nvcc` PTX/cubin compiler + `libcublas.so` handle (`CublasHandle`). Resident GPU models: `ResidentRwkv7Model` (RWKV-7 `wkv7`), `ResidentQwen3Model` (Qwen3-8B RMSNorm/SwiGLU/RoPE/pooling), `ResidentProjectionHead`, `ResidentGdnState`, plus full CPU reference parity (`cpu_ref.rs`) and `swarm-cuda-bench` / `swarm-cuda-ckpt-parity` binaries. |
| `crates/swarm-cli` | 2 | 2,296 | `swarm` CLI entry point and benchmark driver. |
| `crates/swarm-server` | 4 | 1,775 | Native UDS inference server (`SwarmServerEngine`, `AgentSlot`, `SnapshotSlot`, `MemoryKind`, MessagePack framing) replacing `python/src/rwkv_clm_adapter/server.py`. |
| `crates/xtask` | 1 | 480 | Workspace automation (`check`, `fmt`, `build-release`, `ratchet`, `parity`, `cuda-bench`, `ckpt-parity`, `pytest`). |

### Stage 1 New Rust Crates Added

| Crate | Purpose | Replaces |
| :--- | :--- | :--- |
| `crates/rsi-governance` | Exact campaign stats (`< 1e-12` vs Python), bit-for-bit hash-chained event ledger + enforced `STOP`/`CLOSED` guard, non-mutating `CandidateBundle` (`1 <= rank <= 64`, immutable source), parallel custody/registry verify, and `ratchet check --quick`. | `editgate/{campaign_stats,campaign_events}.py`, `bundle.py:read_bundle`, `train/coop/bundles.py`, `scripts/{ratchet,registry}.py` |
| `crates/rsi-sim` | Deterministic coordination simulator (`nontrivial_local_vs_remote`, `harbor_shape`, `rust_parity_defer = true`), pool filtering, `rules_choice`, `always_prefer_request_choice`, and pure-binary `evaluate_binary_self_rollout_candidates` / `evaluate_binary_mc_candidates` (`0` `rules_choice`, `0` `plan_exec.py`). | `sim/{scenarios,world,parity,binary_verifier,generate,texts}.py`, `rules.py`, `train/stage_d/pool.py` |
| `crates/rsi-compiler` | Closed-form `f64` Cholesky ridge solver (`compile_role_residual_head`), exact rank-1 `defer - wait` orthogonalization (`orth_dw_k=1`), additive-rank lossless SVD (`W1 + trunc(dW2, delta_rank)` -> `ResidualHead(rank=12)`), `anchor_target ∈ {"zero", "v_chosen_minus_z0"}`, 3-pass IRLS, `solo_drift == 0.0`, `.safetensors` + `context_residual.json` emission, and default-off opt-in FP32 erase-before-write delta-rule associative residual (`#163`). | `editgate/residual_compiler.py`, `context_residual.py` |

---

## 2. Complete Python Codebase Inventory (`664` `.py` Files + `232` Frozen Configs)

`python/` contains **`664` `.py` files** in total (`658` source/script/test `.py` files plus `6` Python proposal templates under `python/configs/optpilot/proposals/`), organized as:

| Directory | `.py` Files | Classification | Target Disposition |
| :--- | ---: | :--- | :--- |
| `python/src/rwkv_clm_adapter/editgate/` | 20 | **3 Active Core** (`campaign_stats.py`, `campaign_events.py`, `residual_compiler.py`) + **17 Legacy** (`apex_inp.py`, `comm_latent_apex.py`, `compiler.py`, `contracts.py`, `engine.py`, `flip_pack.py`, `fortress_inp.py`, `heuristic.py`, `hidden_apex.py`, `__init__.py`, `liberated_pack.py`, `program.py`, `protected_program.py`, `retention.py`, `ridge_distill.py`, `rwkv_backend.py`, `vault_inp.py`) | Core ported in **Stage 1** (`rsi-governance`, `rsi-compiler`); legacy deleted at **Stage 3**. |
| `python/src/rwkv_clm_adapter/sim/` | 15 | **6 Active Core** (`scenarios.py`, `world.py`, `parity.py`, `binary_verifier.py`, `generate.py`, `texts.py`) + **9 Legacy/Auxiliary** (`ddpm.py`, `disturbance.py`, `__init__.py`, `intervene.py`, `labels.py`, `plan.py`, `plan_exec.py`, `policy.py`, `runtime.py`) | Core ported in **Stage 1** (`rsi-sim`); legacy deleted at **Stage 3**. |
| `python/src/rwkv_clm_adapter/` (top-level) | 81 | **6 Active Core** (`bundle.py`, `context_residual.py`, `rules.py`, `action_cache.py`, `projection.py`, `protocol.py`) + **75 Legacy/Superseded** (adapter server, LoRA/GRPO/DAgger pilots, symbolic/proposer/diffusion/MARL evals, Triton pins) | `bundle.py`/`context_residual.py`/`rules.py` ported in **Stage 1**; `action_cache.py`/`projection.py`/`protocol.py` absorbed by `swarm-cuda`/`swarm-model`/`rsi-runner` in **Stage 2**; remainder deleted at **Stage 3**. |
| `python/src/rwkv_clm_adapter/train/` (+ 7 subdirs) | 68 | **3 Active Core** (`train/coop/bundles.py`, `train/candidate_bundle.py`, `train/stage_d/pool.py`) + **65 Legacy Trainers** (`dagger/`, `selflearn/`, `sleep/`, `convert/`, `coord/`, `coop/`, `stage_d/`, `trainer.py`, `backbone.py`, `diffusion_teacher.py`, `recursive_*.py`) | Core ported in **Stage 1** (`rsi-governance`, `rsi-sim`); legacy trainers deleted at **Stage 3**. |
| `python/src/rwkv_clm_adapter/{clustering,inbox,memory,mining,optpilot,planning,real,symbolic,teach}/` | 59 | **Legacy / Superseded** (`4+6+10+2+10+4+6+7+10`: LoRA/GDN Python wrappers, OptPilot search, SWI-Prolog planning bridge, teacher collection, symbolic benchmarks, MiMo/Noble corpora helpers) | Superseded by `swarm-cuda`/`swarm-core`/`rsi-tools`; deleted at **Stage 3**. |
| `python/scripts/` | 172 | **10 Active Core** (`ratchet.py`, `registry.py`, `weight_compiler_round11.py`, `spark_fleet_replication.py`, `spark_fleet_candidates.py`, `paired_rules_val.py`, `run_envlab_lockbox.py`, `sealed_runtime_eval.py`, `repro.py`, `trace_ordering.py`) + **162 Legacy/One-Off** (`weight_compiler_round{,2,3,4,5,6,8}.py`, `weight_compiler_probe.py`, `coop_dagger_v5..v8*.py`, `astra_*`, `issue{24,34,43,45,46,49,56}_*.py`, `gpu_*`, `check_gdn_*`, diagnostics) | `ratchet.py`/`registry.py` ported in **Stage 1**; round controller, fleet VAL, lockbox, sealed eval, repro, trace_ordering ported in **Stage 2** (`rsi-runner`/`rsi-tools`); legacy scripts deleted at **Stage 3**. |
| `python/tests/` (incl. `tests/optpilot_programs/`) | 243 | **Legacy Python Test Suite** (`235` in `python/tests/` + `8` in `python/tests/optpilot_programs/`) | Replaced by native Rust unit, integration, and GPU parity tests; deleted at **Stage 3**. |
| `python/configs/optpilot/proposals/` | 6 | **Legacy OptPilot Proposal Templates** (`.py`) | Deleted at **Stage 3**. |
| **Total `.py` files** | **664** | **28 Active Core** (`658` non-proposal + `6` proposal `.py`) + **636 Legacy/Tests** | Zero `.py` files remaining after **Stage 3**. |

### Frozen JSON/JSONL Configs & Ledgers to Preserve (`python/configs/` -> `configs/`)

`python/configs/` held **`232` frozen data/config artifacts** at `HEAD = 270a589a` (plus Wave G R3b's `3` new frozen configs at `HEAD = bbf3c631`, `235` total) recording immutable experiment plans, campaign ledgers, hash-chained event logs, and lockbox reservations. **None of these are deleted.** At Stage 3 cutover, all `235` frozen files were moved verbatim via `git mv` into `configs/` with byte-identical SHA-256 hashes verified in Stage 3 below.

Key active campaign artifacts and their pinned SHA-256 prefixes (verified at `HEAD = 270a589a`):

| Artifact Path | SHA-256 Prefix | Role |
| :--- | :--- | :--- |
| `python/configs/beyond_rules_campaign_ledger.json` | `6dcac2697428b2c5` | Active Gen-2 Beyond-Rules campaign ledger |
| `python/configs/beyond_rules_campaign_events.jsonl` | `96b25cd78b6088d3` | Hash-chained event log (verified bit-for-bit by `rsi-governance`) |
| `python/configs/beyond_rules_lockbox_reservation.json` | `94c2df3ffb7e845b` | Single-use lockbox reservation |
| `python/configs/beyond_rules_aa_control_root.json` | `e4754e4be3db6cae` | A/A control root spec |
| `python/configs/weight_compiler_beyond_rules_r1.json` | `1b839146a2bb562a` | R1 TRAIN spec |
| `python/configs/weight_compiler_beyond_rules_r1_val.json` | `edb9ec1ea7a834f7` | R1 VAL spec |
| `python/configs/weight_compiler_beyond_rules_r2.json` | `7b1e6ac89ccc1cf8` | R2 TRAIN spec |
| `python/configs/weight_compiler_beyond_rules_r2b.json` | `606c73a2ff6e8d4d` | R2b TRAIN spec |
| `python/configs/weight_compiler_beyond_rules_r2b_val.json` | `453eedc5ab793340` | R2b VAL spec |
| `python/configs/weight_compiler_beyond_rules_r3.json` | `abcd7550a8a436bc` | R3 TRAIN spec |
| `python/configs/weight_compiler_beyond_rules_r3b.json` | `d6eb5472a4dc74ba` | R3b Pre-Run Freeze spec |
| `python/configs/served_parent_campaign_ledger.json` | `54df9666c49c0434` | Closed served-parent campaign ledger |
| `python/configs/served_parent_campaign_events.jsonl` | `65fd31b6dd759a48` | Closed hash-chained event log (verified bit-for-bit by `rsi-governance`) |
| `python/configs/served_campaign_lockbox_reservation.json` | `f6f4c2dcfa6623e3` | Served-parent lockbox reservation |
| `python/configs/served_lockbox_root_vs_child1.json` | `bce355837ab821b5` | Root vs child_1 lockbox spec |
| `python/configs/wave_b_live_rust_protocol.json` | `b8d04ea7ca304eb4` | Wave B Live-Rust protocol |
| `python/configs/wave_c_det_rust_protocol.json` | `ab4c294393d11294` | Wave C Deterministic-Rust protocol |

---

## 3. Exact 3-Stage Migration Plan

### Stage 1 — Inventory + Pure-Rust Governance, Simulator & Residual Compiler *(Completed in this PR)*

- **Subsystem 1 (`crates/rsi-governance` + `crates/rsi-tools` CLI)**:
  - `stats.rs`: Exact paired McNemar, arbitrary-precision integer convolution (`stratified_exact_paired_test`, unweighted & weighted), CMH (`cmh_stratified_paired_test`), Holm-Bonferroni, Lan-DeMets `AlphaSpendingBudget`, LORD++ `LordFdrController`, `CampaignLedger`, Armitage-McPherson-Rowe `obrien_fleming_boundaries`, exact paired binomial `plan_val_power`, and `TrainValTracker`. Verified `< 1e-12` against `editgate/campaign_stats.py`.
  - `events.rs`: Hash-chained `CampaignEventRecorder`, `verify_event_chain`, and enforced `STOP`/`CLOSED` preflight guard (`assert_campaign_open`), with exact CPython-compatible canonical JSON serialization (`serde_json/float_roundtrip` + `\uXXXX` ASCII escaping). Verified bit-for-bit on committed `beyond_rules_campaign_events.jsonl` and `served_parent_campaign_events.jsonl`.
  - `bundle.rs`: Non-mutating `CandidateBundle` (`read_bundle`, `derive_candidate`, `verify_candidate`), enforcing `1 <= rank <= 64`, `dim == 512`, path traversal refusal, atomic staging, and unconditional protection of `runs/coord/r2/best/bundle`.
  - `custody.rs` & `ratchet.rs`: Parallel `tree_digest` (`rayon`), `registry_status` (including `stale`), `registry_verify_local`, and `ratchet check --quick` (reading `ratchet.json["baseline"]`, git state, registry counts, bundle equal hashes, GitHub-slugged markdown anchor check, and `loop_log_behind`).
  - Wired into `rsi-tools` (`ratchet check --quick`, `registry verify`, `registry status`, `campaign-events`, `candidate-bundle`, `campaign-stats`).
- **Subsystem 2 (`crates/rsi-sim`)**:
  - Complete deterministic port of `sim/{scenarios,world,parity,binary_verifier,generate,texts}.py`, `rules.py`, and `train/stage_d/pool.py`, including `nontrivial_local_vs_remote`, `harbor_shape`, `rust_parity_defer = true`, `rules_choice`, `always_prefer_request_choice`, and pure-binary `evaluate_binary_self_rollout_candidates` / `evaluate_binary_mc_candidates` (`0` `rules_choice`, `0` `plan_exec.py`).
  - Exact parity verified against Python: `nontrivial_local_vs_remote` (`rules.py = 50.0%`, `always_prefer_request = 50.0%`, `rules_solo = 100.0%`), `harbor_shape` (`rules.py = 100.0%`).
- **Subsystem 3 (`crates/rsi-compiler`)**:
  - Complete closed-form port of `editgate/residual_compiler.py` (`compile_role_residual_head`): pure-Rust `f64` Cholesky ridge solver, exact rank-1 `defer - wait` orthogonalization (`orth_dw_k=1`), additive-rank lossless SVD (`W1 + trunc(dW2, delta_rank)` -> `ResidualHead(rank=12)`), `anchor_target ∈ {"zero", "v_chosen_minus_z0"}`, 3-pass IRLS, `solo_drift == 0.0`, dependency-free `.safetensors` + `context_residual.json` emission.
  - Default-off opt-in FP32 erase-before-write delta-rule associative residual (`#163`: `S <- gamma*S + u*(v - u^T(gamma*S))^T`, `commit = false` frozen snapshot reads).
  - Cross-tested against Python's `compile_role_residual_head` on synthetic and real saved parent/TRAIN fixtures (`max_abs_diff < 1e-5` on weights, `0` action flips).
- **Stage 1 Gate**: `python/` untouched; `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and cross-language parity checks all green.

---

### Stage 2 — Native Rust GPU Embedding/Scoring Runner & Fleet Controller *(Completed on `feat/pure-rust-rsi-lab`)*

Added `crates/rsi-runner` (library + `rsi-run` binary) with **ZERO new external crates** in `Cargo.lock`, composing `swarm-model` + optional `swarm-cuda` (`--features cuda`) + `swarm-server` + `swarm-core` + `rsi-sim` + `rsi-compiler` + `rsi-governance`:

- [x] **Native Embedding & Scoring Engine (`crates/rsi-runner/src/backend.rs`, `scorer.rs`)**:
  - `ScoringBackend` trait with `NativeRustBackend` (`swarm-model` + `ProjectionHead`), `CachedFixtureBackend` (loading `embedding.json`, `input-features.safetensors`, `projection.safetensors`, `actions.sqlite` for deterministic offline replay), and optional `#[cfg(feature = "cuda")] CudaResidentBackend` (`swarm_cuda::{ResidentRwkv7Model, ResidentQwen3Model, ResidentProjectionHead, ResidentGdnState}`).
  - `SqliteActionCache` (`rusqlite`) with LRU + `#150` fail-closed `served_head_verifications` provenance checks and `swarm_model::ActionEmbeddingCache` integration.
  - `PolicyScorer` + `RolloutScoringAdapter` (`rsi_sim::SelfRolloutEngine`) supporting both standard `ResidualHead` (`1 <= rank <= 64`, additive-rank `rank = 12`, structural `solo_drift == 0.0`) and default-off opt-in `#163` FP32 delta-rule associative residual (`enabled = false` by default, `commit = false` frozen snapshot reads).
- [x] **Native Round Controller (`crates/rsi-runner/src/round.rs` — replaces `weight_compiler_round11.py`)**:
  - `rsi-run` subcommands: `preflight` (hard refusal on `STOP`/`CLOSED`), `prepare`, `embed`, `capture` (pure-binary `binary_self_rollout` + batched branch worlds / `binary_mc`, `rules_choice_calls == 0`, `plan_exec_weights_used == 0`, `teacher_calls == 0`, `optimizer_updates == 0`), `compile`, `eval-candidate` (`eval-slot`), `select`, `closeout-exceeded` (`dev_worker_seconds <= 1800s`, `0` alpha spent / `UnobservedClosed`), `val` (`val_worker_seconds <= 3600s`, alternating AB/BA, aggregate-only `outcome.json`/`binding.json`, ZERO VAL trajectory reads), and `custody` (`CandidateBundle` derivation/verification protecting `runs/coord/r2/best/bundle`).
- [x] **3-Spark Fleet Dispatch (`crates/rsi-runner/src/fleet.rs` — replaces `spark_fleet_replication.py` & `spark_fleet_candidates.py`)**:
  - Deterministic shard partitioning across `gb10-node-2`, `gb10-node-1`, `gb10-node-3`, SSH command builder wrapping remote execution in `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0` + network isolation, prelaunch GPU PID / incumbent checks, custody verification, and aggregate-only VAL shard merger via `rsi_governance::stats::{stratified_exact_paired_test, cmh_stratified_paired_test, holm_bonferroni}` with strict `0/N` solo regression gate.
- [x] **Native Evaluators & Governance Drivers**:
  - `crates/rsi-runner/src/paired_rules.rs` (replaces `paired_rules_val.py`): paired eval vs `rules_choice` & `always_prefer_request` (`p1`, `p2`, Holm-Bonferroni, O'Brien-Fleming, `rules_vs_rules` zero-discordant control).
  - `crates/rsi-runner/src/envlab_lockbox.rs` (replaces `run_envlab_lockbox.py`): strict stripped-task (`expected: {}`) firewall, `environment-lab` CLI wrappers, anti-forgery receipt checks, aggregate-only ingestion, double-consumption refusal.
  - `crates/rsi-runner/src/sealed_runtime.rs` (replaces `sealed_runtime_eval.py`): live-Rust deterministic A/A (`0/N` flips) & latency probe against `SwarmServerEngine` (`rwkv7` & `gdn`) plus single-use sealed eval plan/report verification.
  - `crates/rsi-runner/src/repro.rs` & `crates/rsi-runner/src/trace_ordering.rs` (replaces `repro.py` & `trace_ordering.py`): runtime profile & receipt audit, trace ordering checker wired directly into `rsi_governance::ratchet::measure_ordering_violations`, and `trace-lab` `validate-swarm-core-timing` timing exporter.
  - Updated `crates/xtask` `ratchet` subcommand (`--quick` default) to invoke `rsi-tools ratchet check --quick` directly and `build-release` to include `rsi-runner`.
- [x] **Stage 2 Gate**: `python/` untouched; `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --offline -- -D warnings`, `cargo check -p rsi-runner --features cuda --all-targets --offline`, `cargo test --workspace --offline -- --test-threads 4`, `rsi-tools ratchet check --quick --offline` (`RESULT: OK`), and cross-language Python parity tests all green.

---

### Stage 3 — Real Safetensors GPU Parity & Complete Python Cutover *(Completed on `feat/pure-rust-rsi-lab`)*

1. **Real Safetensors Weight Loading (`swarm-cuda` + `CudaResidentBackend`)**:
   - Added runtime `libnvrtc.so` PTX compilation fallback in `crates/swarm-cuda/src/driver.rs` (alongside `nvcc` cubin compilation and `/run/opengl-driver/lib` discovery) so DGX Spark (`aarch64`, `sm_121`) runs native Rust CUDA kernels without requiring `nvcc`.
   - Added streaming BF16/F32 safetensors loaders `Rwkv7Model::load_safetensors_dir`, `Qwen3Model::load_safetensors_dir`, `ProjectionHead::load_safetensors_file`, and `ResidentProjectionHead::forward_unit` in `crates/swarm-cuda`.
   - Replaced synthetic placeholders in `CudaResidentBackend` (`crates/rsi-runner/src/backend.rs`) with production `from_bundle` / `from_dir` real safetensors weight loading (synthetic constructor restricted strictly to `#[cfg(test)]`).
2. **Live `gb10-node-2` NVIDIA GB10 GPU Parity Receipt (TRAIN-only, ZERO VAL reads)**:
   - Executed inside `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0` (unit `run-p3981023-i8174768.scope`) on `gb10-node-2` (`aarch64`, `NVIDIA GB10`, Compute Capability `12.1`, `backend_name = "swarm-cuda-gpu"`, `is_cuda = true`), comparing `rsi-run gpu-parity --require-cuda` against PyTorch CUDA (`NVIDIA GB10`) on `64` TRAIN decisions (`11` TRAIN episodes: `48` `multi_root` + `16` `solo`, `split == "train"`):
     - Loaded real `served_bundle/policy/projection.safetensors`, `served_bundle/action_head.safetensors`, `candidate-0/context_residual.safetensors` (`binary_child_2`, `residual_sha256 = 5584fa80403a64cdc251a7d04a8959f17e3d778c7021d220afabb5ef116215e5`, `rank = 12`), `RWKV7-G1j-1.5B-20260831/model.safetensors`, and `Qwen3-8B/model-00001-of-00005.safetensors`.
     - `max_abs_diff_z0 = 2.9802e-7`
     - `max_abs_diff_z_final = 1.9670e-6`
     - `max_abs_diff_logits = 8.4877e-5`
     - `action_head_max_abs_diff = 6.8545e-7` (`8` real GPU samples)
     - `action_flips = 0 / 64` (`action_agreement = 1.0`)
     - `solo_drift_max = 0.0` (`16 / 16` solo decisions bit-exact zero drift)
     - `rwkv7_gpu_vs_cpu_max_abs_diff = 3.7253e-9` (real `RWKV7-G1j-1.5B` layer 0 on GPU vs CPU)
     - `qwen3_gpu_vs_cpu_max_abs_diff = 7.0572e-5` (real `Qwen3-8B` layer 0 on GPU vs CPU)
     - Post-run GPU PIDs on `gb10-node-2`: `0` stray GPU PIDs (`nvidia-smi` clean).
3. **Frozen Config Relocation (`python/configs/` -> `configs/`) & Complete Python Deletion**:
   - Relocated all frozen JSON/JSONL configs, campaign ledgers, hash-chained event logs, and exclusion manifests (`v1..v63`) verbatim via `git mv` into `configs/` with 100% byte-identical SHA-256:
     - `configs/served_parent_campaign_ledger.json`: `54df9666c49c0434ca452ecdeb9cd84316cc40c9ccb16356104f81c39f7c069f`
     - `configs/beyond_rules_campaign_ledger.json`: `36802d09d636c15748048304ada677ca8a32814a1dca60f2a446480c94f04779`
     - `configs/beyond_rules_campaign_events.jsonl`: `7c93c8934de54ade8f371015a027c449851b359d417a659687899a819e1c7b60`
     - `configs/served_parent_campaign_events.jsonl`: `65fd31b6dd759a48cad2501249928c35fa0e33dadcb340a93629528793a24232`
   - Converted cross-language Python tests in `crates/rsi-compiler/tests/parity.rs` and `crates/rsi-runner/tests/stage2_pipeline.rs` into self-contained pure-Rust golden parity tests (`crates/rsi-compiler/tests/fixtures/python_golden_parity.json`, ZERO Python invocation).
   - Deleted `python/` completely (`git ls-files 'python/*' == 0`, `python/` directory removed), removed Python/uv/pytest hooks from `crates/xtask`, and migrated the repository environment to zero-Nix Mantle (`mantle.ncl`, `mantle.devshell.ncl`, `.envrc`). External Harbor adapter / historical run scripts under `tools/harbor/`, `eval/harbor/`, and `runs/` are outside `python/` and untouched.
