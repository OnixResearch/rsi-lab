# Stage-0 Preregistration: Wave 2c 4-Slot Routed Specialists + Pooled `DEV_W1+DEV_W2` Triton (`B1d_routed -> B2c_routed`) on Fresh Unseen `VAL_W5` (`neon-bootstrap-wave2c-4slot-pooled-triton`)

* **Status:** `STAGE-0 PREREGISTERED — PRE-VAL FREEZE COMMIT ON origin/main STRICTLY BEFORE GENERATING VAL_W5 / COLLECTING neon_VAL_W5_v1.jsonl (0s WAVE-2c GPU SPENT)`
* **Date:** 2027-01-02
* **Parent Preregistrations:**
  * [`docs/prereg/neon-bootstrap-nemotron-parity-v1.md`](neon-bootstrap-nemotron-parity-v1.md) (`170cfce5`)
  * [`docs/prereg/neon-bootstrap-routed-specialists-v2.md`](neon-bootstrap-routed-specialists-v2.md) (`0dcdc78c`)
  * [`docs/prereg/neon-bootstrap-wave2-3spark-parallel.md`](neon-bootstrap-wave2-3spark-parallel.md) (`d962398f` — Wave 1d `PROMOTE`)
  * [`docs/prereg/neon-bootstrap-wave2-gen2-b1d-to-b2.md`](neon-bootstrap-wave2-gen2-b1d-to-b2.md) (`234ea934` — Wave 2b all-time high `35/48 = 72.92%`, honest `HOLD`)
* **Primary Orchestration DAGs:**
  * `workflows/neon_bootstrap_nemotron_3spark.ncl` (18-node Lattice Nickel DAG, 4-slot router, pooled Triton, `VAL_W5`, identical-SHA dedup, live `inference-lab` & `data-lab` gates)
  * `workflows/neon-bootstrap-epistemic-closeout.ncl` (automated post-wave Mneme ingest + hash-chained ledger closeout)
* **Clean-Room Boundary:** `MIT OR Apache-2.0` strictly; zero `AGPL-3.0` or external all-rights-reserved code copied or translated.

---

## 1. Motivation & Forensic Diagnosis From Wave 2b (Vault Note 231)

Wave 2b (`wave_2b_routed`, pre-VAL freeze commit `234ea934`, Vault Note 231) established a new all-time raw solve record on strictly unseen `VAL_W4` (`N = 48`, `0%` overlap) with **zero Mneme hygiene bound violations (`bounds_violations = []`)**:
* **`B2b_routed = 35/48 (72.92%)`** vs promoted Gen-1 parent **`B1d_routed = 31/48 (64.58%)`** (`+7W:3L`, exact one-sided McNemar `p = 0.171875`) and vs matched-step deranged-SFT **`placebo_B2b = 27/48 (56.25%)`** (`+11W:3L`, `p = 0.028687`), against a symmetric fixed-sandbox zero-tool **Gemini Neon baseline of `48/48 (100.0%)`**.
* **All Safety, Smoke & Retention Gates Passed:** `g0_smoke = 73.42s <= 90s`, `0/48 (0.0%)` truncation, `HELD_OUT_RETENTION_24 = 15/24` (`0` paired losses), `v58_anchors_16 = 2/16` (`0` net regression), `10/10` adapters SHA-256 verified across Sparks 1 & 3, and `max_non_placebo_mean_kl = 0.0583`.

Wave 2b's forensic audit exposed three exact, non-overlapping bottlenecks blocking **`>= 85%` (`>= 41/48`)** Neon parity and statistical `PROMOTE` (`p < 0.025` vs both parent and placebo):
1. **Identical-Adapter Continuous-Batching Phantom Tie Loss (`12/12 -> 11/12` on `B2b_nssa`):** `B2b_nssa` carried forward `B1d_nssa` bit-identically (`5013f476468b…`), yet suffered a single-task `max_workers=4` continuous-batching BF16 tie loss (`11/12` vs `12/12` on `B1d` and `placebo_B2b`). Deduplicating identical `(adapter_sha256, task_id)` evaluations against `PARENT_ARM`'s verified receipt via `--dedup-from-receipt` + `--hotswap-receipt` eliminates phantom losses on carried-forward slots deterministically.
2. **Python / Systems Cross-Domain Interference in Shared `pyfix_sys` Slot:** Packing Multi-File Python Bug-Fix (`12/12 = 100.0%`, tied Neon) and Systems & Meta-Policy (`9/12 = 75.0%`, `-1` vs `B1d`'s `10/12` and `-2` on `DEV_W2_HOLD`) into a single adapter caused Systems regression while Python saturated. Splitting `pyfix_sys` into two dedicated LoRA slots (**`pyfix`** + **`sysmeta`**) — each warm-started from promoted `B1d_pyfix_sys` — isolates Python at `12/12` while giving Systems clean headroom toward `11–12/12`.
3. **Blackwell Triton Sample Diversity Ceiling (`34` Kernels -> `70` Pooled Kernels):** With `safe_torch.cuda` fixed, Triton jumped `0/12 -> 3/12` (`+3`) on `34` `DEV_W2_TRAIN` kernels. Pooling verified `DEV_W1` + `DEV_W2_TRAIN` Triton kernels (**`70` verified kernels** across all 6 Blackwell archetypes, `0%` overlap with `DEV_W2_HOLD`, `VAL_W5`, and `LOCKBOX_ARENA`) and training `34` warm-started steps targets `7–9/12` live CUDA solves — the exact lever required to reach **`>= 41/48 (>= 85%)`** against a `48/48` zero-tool Gemini Neon baseline.

---

## 2. Explicit Target Provenance & Strict Regime Separation (`AGENTS.md §1`)

Wave 2c runs strictly under **`regime = "teacher_bootstrap_distillation"`** (never unqualified "zero-teacher"):

| Field | Frozen Wave 2c Specification |
|---|---|
| **`wave_tag`** | `"wave_2c_routed"` |
| **`parent_arm -> cand_arm / placebo_arm`** | Promoted Gen-1 **`B1d`** (`B1d_routed`: `B1d_nssa`, `B1d_triton`, `B1d_pyfix_sys`, `B0_v58_blend`, sealed `d2f3b74cfe6a9311…`) `->` **`B2c`** (`B2c_nssa`, `B2c_triton`, `B2c_pyfix`, `B2c_sysmeta`, `B0_v58_blend`) and matched-step **`placebo_B2c`** (`placebo_B2c_nssa`, `placebo_B2c_triton`, `placebo_B2c_pyfix`, `placebo_B2c_sysmeta`, `B0_v58_blend`) |
| **`regime`** | `"teacher_bootstrap_distillation"` |
| **`bootstrap_teacher`** | `"gemini_neon"` — **pooled `DEV_W1 + DEV_W2_TRAIN` verified Triton kernels (`70` rows)** + hybrid `DEV_W2_TRAIN` positive corpus (`89` standalone `B1d_routed` `teacher_calls = 0` self-wins reused bit-identically from Wave 2b `parent_self_wins.jsonl` merged with sealed `neon_DEV_W2_v1.jsonl` repairs; `n_self_wins` & `self_win_fraction` logged in `dev_corpus_receipt_w2.json`) |
| **ORPO Negatives & Eval Provenance** | **`teacher_calls = 0`** on reused bit-identical Wave 2b `B1d_routed` `DEV_W2_TRAIN` rollouts (`b0_dev_rollouts.jsonl`, `136` rows, `41` ORPO hard negatives); **`teacher_calls = 0`** on `DEV_W2_HOLD` and `VAL_W5` evaluation |
| **Replay Mix** | `15%` `OOF_36` chat replay per active routed specialist (`replay_every_n_steps = 4`) + frozen `B0_v58_blend` routing for `v58_dev_noble_replay` and `oof_36_chat_replay` (`0%` `VAL_W5` / `LOCKBOX_ARENA` overlap) |
| **`optimizer_updates`** | `> 0` on active slots (`triton = 34`, `pyfix = 14`, `sysmeta = 14`), `0` on verbatim carry-forward slot (`nssa = 0`), logged per job in `trainer_receipt_w2.json` |
| **`is_rsi_claim_eligible`** | **`false`** (teacher-bootstrap distillation with logged `self_win_fraction`; unqualified zero-teacher RSI claims remain gated on `AGENTS.md §1` E4 + blind `LOCKBOX_ARENA`) |
| **Rollout Continuation & Verifiers** | Single-shot deterministic `temperature = 0.0` (`retries = 0`, `sidecar = null`, `tools = none`) through isolated real verifiers (`python3 -I` unit tests, live Spark 2 GB10 CUDA vs eager & `F.scaled_dot_product_attention` with symmetric `safe_torch.cuda` proxy, native Rust `rsi-tools noble-gate` / `noble check --fastvc` + `noble-lower`) |
| **Campaign & Production Isolation** | **`0.0`** existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` and **`LOCKBOX_ARENA` (`48` tasks) remain 100% untouched** |

---

## 3. Frozen Pool Discipline (`0%` Overlap Across All 10 Pools = `704` Tasks)

Node 1 generates and enforces fail-closed `check-overlap` across all **10 pools (`704` tasks total)** (`DEV_W1`, `DEV_W2`, `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2`, `VAL_W3`, `VAL_W4`, `VAL_W5`, `LOCKBOX_ARENA`) plus FrontierRSI (`0%` scenario, seed, repository, symbol, and normalized-AST overlap):

| Pool ID | Size | Wave 2c Role | Status / Overlap Guarantee |
|---|---:|---|---|
| **`DEV_W2_TRAIN`** | **`136` (`34 × 4`)** | Primary Gen-2 training pool (`pyfix` = `34` Python, `sysmeta` = `34` Systems, `triton` = `34` `DEV_W2` Triton) + 4-slot prompt-only router fitting | Deterministic archetype-stratified split of `DEV_W2` (`seed = 20270101`, `hold_per_domain = 6`, verified by `dev_hold_gate.py` & Rust `rsi-tools parity-gate dev-hold-split`) |
| **`DEV_W1` (Pooled Triton Only)** | **`36` verified Triton** (from `DEV_W1`) | Supplemented strictly into `triton` slot via `RSI_EXTRA_TRITON_SFT_JSONL` + `RSI_EXTRA_DEV_POOL` -> **`70` pooled verified Triton kernels** | Audited end-to-end by `rsi-tools lab-bridge export-data-lab --dev-pool DEV_W2_TRAIN --dev-pool DEV_W1` + `data-lab audit-multigen-lineage` (`0%` overlap vs `DEV_W2_HOLD`, `VAL_W5`, `LOCKBOX_ARENA`) |
| **`DEV_W2_HOLD`** | **`24` (`6 × 4`)** | **Mandatory shift-left fast-fail pre-VAL gate (`RSI_DEV_HOLD_GATE=1`)** before touching `VAL_W5` | Guarantees `6/6` Triton, `4/4` Systems, `6/8` Python, `6/6` `.nssa` archetypes; **`0%` overlap vs `DEV_W1`, `DEV_W2_TRAIN`, `VAL_W5`, `LOCKBOX_ARENA`** |
| `VAL_W0..W4` | `288` | Retired prior Wave 0 / 1 / 1b / 1c / 1d / 2b pools | **NEVER reused for Wave 2c training or promotion** (`0%` overlap vs `VAL_W5` & `LOCKBOX_ARENA`) |
| **`VAL_W5` (Fresh Unseen Validation Pool)** | **`48` (`12 × 4`)** | **Single-use Wave 2c (`B1d_routed -> B2c_routed`) promotion pool** (`seed = 20270505`, zero LLM authorship; generated & Neon-scored strictly AFTER pre-VAL freeze commit on `origin/main`) | **`0%` overlap across all other 9 pools (`656` tasks) & FrontierRSI** (`704` total tasks audited) |
| **`LOCKBOX_ARENA`** | **`48` (`12 × 4`)** | **Blind single-use final `NEMOTRON_PARITY_CONFIRMED` verdict ONLY (`expected == {}`, 2nd replay refused)** | **100% UNTOUCHED during Wave 2c** (opened ONLY in a separate pre-lockbox freeze commit if `B2c_routed` promotes at `>= 85%` Neon parity) |
| `HELD_OUT_RETENTION_24` + `v58_anchors_16` | `24 + 16` | Zero-net-regression retention guard (routed honestly through 4-slot `router_state.json`) | `0%` overlap vs `OOF_36` & all `DEV_*` pools |

---

## 4. Exact 4-Slot Step Math, Compute Budget & Controls

### 4.1 Single Spark 2 Load 4-Specialist Schedule (`RSI_SPLIT_PYFIX_SYS=1`)
All 8 routed `nemotron_moe_full_mamba_shared` adapters (`93` modules across all `52` Nemotron-3.5-Lightning layers, `r = 32`, `lora_alpha = 64.0`, `grad_accum = 2`, `replay_every_n_steps = 4` -> `1.75` pos/step, `max_seq_len = 4096`, `fail_on_truncate = true`, `kl_beta = 0.03` clamped K3 KL anchored to warm-start parent via `kl_anchor_init_adapter = true`, `>= 2`-step LR warmup, warm-start delta-only `scale_0.75` weight surgery, `orpo_beta = 0.10`, `orpo_fast_2pass = true`) execute in a **single 60 GB BF16 model load on Spark 2**:

| Specialist Slot (Candidate + Matched Placebo) | Warm-Start Parent (`kl_anchor_init_adapter=true`) | Verified Positives | Frozen Env Knob | Active Steps (Cand + Placebo) | Realized Pos Draws (`1.75`/step) / Epochs | Est. Runtime |
|---|---|---:|---|---:|---:|---:|
| `B2c_nssa` + `placebo_B2c_nssa` | `B1d_nssa` (`5013f476468b…`, verbatim carry-forward) | `34` `.nssa` | **`RSI_STEPS_NSSA=0`** | `0 + 0` (`carried_forward = true`) | `0.0` (`0.0` ep, `kl = 0.0`) | **`~5s`** |
| `B2c_triton` + `placebo_B2c_triton` | `B1d_triton` | **`70` pooled (`DEV_W1+DEV_W2_TRAIN`)** | **`RSI_STEPS_TRITON=34`** | `34 + 34 = 68` | `59.5` draws (`0.85` ep on `70` kernels) | **`~2,900s`** |
| `B2c_pyfix` + `placebo_B2c_pyfix` | `B1d_pyfix_sys` | `34` Python (`DEV_W2_TRAIN`) | **`RSI_STEPS_PYFIX=14`** | `14 + 14 = 28` | `24.5` draws (`0.72` ep) | **`~950s`** |
| `B2c_sysmeta` + `placebo_B2c_sysmeta` | `B1d_pyfix_sys` | `34` Systems (`DEV_W2_TRAIN`) | **`RSI_STEPS_SYSMETA=14`** | `14 + 14 = 28` | `24.5` draws (`0.72` ep) | **`~950s`** |
| **Fixed Spark 2 Overhead** | Single BF16 load + delta-only `ortho_stack` surgery | — | `RSI_TRAIN_SHARDS=1` | — | — | `~425s` load + `~220s` surgery |
| **Node 6 Total (`<= 6,000s` node timeout)** | — | `172` | — | `124` active steps (`6` active + `2` carry-fwd) | `108.5` draws | **`~5,450s <= 6,000s` (`+550s` margin)** |

### 4.2 Bit-Identical Wave 2b Rollout Reuse & Cumulative GPU Compute Caps
* **Bit-Identical Reuse (`-1,177s` DEV GPU Saved):** Because `parent_arm = B1d_routed`, `DEV_W2_TRAIN` (`136` tasks, `seed = 20270101`, `hold_per_domain = 6`), and the vLLM serving stack are bit-identical to Wave 2b, Node 5 reuses Wave 2b's sealed `b0_dev_rollouts.jsonl` (`136` rows) and `parent_self_wins.jsonl` (`89` rows) via `RSI_B0_DEV_ROLLOUTS_JSONL` and `RSI_SELF_WINS_JSONL` (verified non-empty JSONL fail-closed by Node 5), saving **`~1,177s`** of redundant Spark 1/2 rollout harvest!
* **DEV Cumulative Worker-Seconds (`<= 7,200s` Cap):** Node 3 `g0-live-smoke` (`~80s <= 90s`) + Node 5 corpus/router/`data-lab` verification (`~150s`, with rollout reuse) + Node 6 single-load Spark 2 training (`~5,450s <= 6,000s`) + Node 7 `DEV_W2_HOLD` parallel gate (`~540s`) = **`~6,220s–6,300s <= 7,200s` (`+900s` margin)**.
* **VAL Cumulative Worker-Seconds (`<= 7,200s` Cap):** Nodes 8–10 parallel Sparks 1 & 3 evaluation on `VAL_W5` (`48` tasks) + `HELD_OUT_RETENTION_24` + `v58_anchors_16` across `B1d`, `B2c`, and `placebo_B2c`, with identical-SHA carried-forward dedup skipping redundant `.nssa` inference on both `B2c` and `placebo_B2c` = **`~2,100s <= 7,200s` (`+5,100s` margin)**.

### 4.3 Identical-SHA Carried-Forward Eval Dedup, 4-Slot Router & Multi-Lab Gates
* **Identical-SHA Carried-Forward Eval Dedup (Node 8):** After `PARENT_ARM` (`B1d`) completes `eval-vllm-lane` (`$W/evals/B1d_vllm_lane.json`), Node 8 passes `--dedup-from-receipt "$W/evals/${PARENT_ARM}_vllm_lane.json" --hotswap-receipt "$W/07-hotswap.json"` to BOTH `CAND_ARM` (`B2c`) and `PLACEBO_ARM` (`placebo_B2c`) in both parallel and sequential branches. Any routed `(adapter_sha256, task_id)` whose hot-swapped safetensors SHA-256 equals `PARENT_ARM`'s verified SHA-256 (`B2c_nssa == placebo_B2c_nssa == B1d_nssa == 5013f476468b…`) reuses `PARENT_ARM`'s exact verified result with zero phantom BF16 tie loss.
* **4-Slot Prompt-Only Domain Router & Pure-Rust Verification:** `router_state.json` maps the 6 DEV classes onto the 5 slots `{nssa, triton, pyfix, sysmeta, b0_frozen}` (`multifile_python_bugfix -> pyfix`, `systems_and_meta_policy -> sysmeta`, `latest_noble_nssa_kernels -> nssa`, `triton_blackwell_kernels -> triton`, `v58_dev_noble_replay / oof_36_chat_replay -> b0_frozen`). Pure-Rust `rsi-tools domain-router verify` validates required adapter slots dynamically from `class_to_slot` (backward-compatible with both 3-slot `wave_1d_routed` and 4-slot `wave_2c_routed`), and routes `CAND_ARM` and `PLACEBO_ARM` symmetrically.
* **12-Adapter Dual-Spark Serving (`MAX_LORAS = 16`):** Sparks 1 & 3 boot with `--enable-lora --max-loras 16 --max-cpu-loras 16 --max-lora-rank 32 --mamba-ssm-cache-dtype float32 --no-enable-prefix-caching`, hosting all `12` adapters (`B0_v58_blend` + `3` `B1d_*` + `4` `B2c_*` + `4` `placebo_B2c_*`) with fail-closed `POST /reset_prefix_cache` (`success == true`) and 64-char SHA-256 verification on both Sparks 1 & 3.
* **Live Multi-Lab Gates (Strictly Pre-Train):**
  * **Node 3 (`inference-lab`):** Runs `inference-lab tokenizer` + `inference-lab lifecycle` contracts (requiring both `COMPLETE` markers, recorded as `inference_lab_contracts_ok = true` in `g0_smoke_receipt.json`) alongside pure-Rust `rsi-tools noble-gate smoke` and dual-Spark `r=32` 93-module LoRA probes (`wall_s <= 90s`).
  * **Node 5 (`data-lab` via `rsi-tools lab-bridge export-data-lab`):** Exports all 4 splits with repeatable `--dev-pool` (`--dev-pool "$DEV_POOL_EFF" --dev-pool "$EXTRA_DEV_POOL"` covering both `DEV_W2_TRAIN` and pooled `DEV_W1` Triton rows so `E_UNMATCHED_SFT_ROWS` passes fail-closed), then runs `data-lab audit-multigen-lineage` (auditing pooled `DEV_W1+DEV_W2` training rows against `DEV_W2_HOLD`, `VAL_W5`, and `LOCKBOX_ARENA`) and `data-lab lint-noble-sft` (requiring `COMPLETE` markers) strictly BEFORE Spark 2 loads 60 GB BF16 in Node 6.
* **Post-Wave Epistemic Closeout:** Runs `workflows/neon-bootstrap-epistemic-closeout.ncl` to ingest receipts into live Mneme (`--scope project:rsi-lab`), append and verify hash-chained `mneme_rsi_ledger.jsonl` (`chainValid == true`), and verify `bounds_violations = []`.

### 4.4 Frozen Wave 2c Environment Knobs
`RSI_BOOTSTRAP_WAVE=2`, `RSI_WAVE_TAG=wave_2c_routed`, `RSI_PREV_WAVE_TAG=wave_1d_routed`, `RSI_PARENT_ARM=B1d`, `RSI_CAND_ARM=B2c`, `RSI_PLACEBO_ARM=placebo_B2c`, `RSI_DEV_POOL_ID=DEV_W2`, `RSI_EVAL_POOL_ID=VAL_W5`, `RSI_ROUTED_SPECIALISTS=1`, `RSI_SPLIT_PYFIX_SYS=1`, `RSI_PARENT_ROUTER_STATE=<wave_1d_router_state.json>`, `RSI_PARENT_ADAPTERS_DIR=<remote_work>/neon_bootstrap/wave_1d_routed/adapters`, `RSI_B0_DEV_ROLLOUTS_JSONL=<wave_2b_b0_dev_rollouts.jsonl>`, `RSI_SELF_WINS_JSONL=<wave_2b_parent_self_wins.jsonl>`, `RSI_EXTRA_TRITON_SFT_JSONL=<dev_w1_verified_triton_sft.jsonl>`, `RSI_EXTRA_DEV_POOL=<pools>/DEV_W1.jsonl`, `RSI_STEPS_NSSA=0`, `RSI_STEPS_TRITON=34`, `RSI_STEPS_PYFIX=14`, `RSI_STEPS_SYSMETA=14`, `RSI_REPLAY_EVERY_N_STEPS=4`, `RSI_LAST_SIXTH_LR_SCALE=1.0`, `RSI_ENGRAM_NGRAMS=1`, `RSI_ORPO_LAMBDA=0.10`, `RSI_TRAIN_SHARDS=1`, `RSI_VLLM_MAX_LORAS=16`, `RSI_HOLD_PER_DOMAIN=6`, `RSI_DEV_HOLD_GATE=1`, `RSI_DEV_HOLD_MIN_NET_GAIN=1`, `RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES=6`, `RSI_DEV_HOLD_MAX_TRUNC_RATE=0.07`, `RSI_PARALLEL_SPARK_EVAL=1`, `RSI_USE_RUST_TOOLS=1`, `RSI_USE_INFERENCE_LAB=1`, `RSI_USE_DATA_LAB=1`, `RSI_EXTERNAL_CUSTODY=0`.

---

## 5. Binding Target, Promotion, Stop & Lockbox Rules (`AGENTS.md §2 & §6`)

1. **Pre-Train Smoke Gate (`<= 90s` GPU, Node 3):** `wall_s <= 90s`, positive control `>= 80%`, raw-token truncation `<= 5%`, `rsi-tools noble-gate smoke` `PASS`, `inference-lab` `tokenizer` + `lifecycle` `COMPLETE`, and live `r=32` 93-module LoRA probe `PASS` on both Sparks 1 & 3.
2. **Pre-Train Data Hygiene Gate (Node 5):** `10`-pool (`704`-task) `0%` overlap `PASS`, 4-slot `rsi-tools domain-router verify` `PASS`, `rsi-tools lab-bridge export-data-lab` (`DEV_W2_TRAIN` + `DEV_W1` repeatable `--dev-pool`) `PASS`, `data-lab audit-multigen-lineage` `COMPLETE`, and `data-lab lint-noble-sft` `COMPLETE`.
3. **Shift-Left `DEV_W2_HOLD` Fast-Fail Gate (Node 7, `24` Tasks = `6 × 4`):** Abort before touching `VAL_W5` if `net_gain < 1`, `hard_domain_cand_passed < 6`, or `cand_trunc_rate > 0.07` (`> 1/24`), verified by both `dev_hold_gate.py` and pure-Rust `rsi-tools parity-gate dev-hold-eval`.
4. **Primary Target & Paired Statistical `PROMOTE` Gate on Fresh Unseen `VAL_W5` (`N = 48`, Nodes 12–13):**
   * **Parity Target:** **`>= 85%` (`>= 41/48`)** vs zero-tool Gemini Neon (`48/48` symmetric baseline), AND
   * **Paired Significance vs Promoted Parent `B1d`:** Exact one-sided paired McNemar **`p < 0.025`** (`net_gain > 0`), AND
   * **Paired Significance vs Warm-Started Matched-Step `placebo_B2c`:** Exact one-sided paired McNemar **`p < 0.025`** (`net_gain > 0`), AND
   * **Zero Retention / Anchor Regression:** `HELD_OUT_RETENTION_24` `passed >= parent` (`<= 1/24` paired loss) AND `v58_anchors_16` `passed >= parent`, AND
   * **Raw-Token Truncation Cap:** Pooled **`<= 5%`** (`<= 2/48`) AND per-domain **`<= 1/12`**.
5. **Lockbox Discipline (`LOCKBOX_ARENA`):** **`LOCKBOX_ARENA` stays 100% sealed and untouched during Wave 2c.** It may ONLY be opened in a separate, subsequent pre-lockbox freeze commit if `B2c_routed` promotes on `VAL_W5` at `>= 85%` zero-tool Neon parity (`expected == {}`, 2nd replay refused fail-closed).
6. **Unconditional Custody (Nodes 16–17):** `Merge(Settled)` unconditionally stops SSH tunnels and restores `vllm_dsv41` across all 3 Sparks on promote, hold, smoke-fail, `DEV_HOLD` fast-fail, or any mid-flight error.

---

## 6. Stage-0 Pre-VAL Freeze Checklist

- [x] Pure-Rust `PoolId::ValW5` (`"VAL_W5"`) added & round-trip tested in `crates/rsi-governance/src/parity_arena_gate.rs`
- [x] Pure-Rust 4-slot `DomainSlot` (`Pyfix`, `Sysmeta`, backward-compatible with 3-slot `PyfixSys`) + dynamic `class_to_slot` validation added & unit-tested in `crates/rsi-tools/src/domain_router.rs`
- [x] `workflows/neon_bootstrap_nemotron_3spark.ncl` wired with `VAL_W5`, `RSI_SPLIT_PYFIX_SYS`, `RSI_STEPS_SYSMETA`, `RSI_EXTRA_TRITON_SFT_JSONL`, repeatable `--dev-pool "$EXTRA_DEV_POOL"`, and Node 8 identical-SHA `--dedup-from-receipt` + `--hotswap-receipt`
- [x] `cargo test -p rsi-governance -p rsi-tools`, `cargo clippy -- -D warnings`, `lattice lint --strict`, `lattice sim --all-branches`, and `tests/test_workflow_shell_linter.py` verified clean
- [ ] Stage-0 independent adversarial preregistration review complete & pre-VAL freeze commit pushed to `origin/main` strictly **BEFORE** generating `VAL_W5` / collecting `neon_VAL_W5_v1.jsonl`

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `37/37` + `ep60` `K_0 -> K_1` + `ep62` (`8,118` Mantle CA roots) + Wave 1d (`wave_1d_routed`, `d962398f`, Vault Note 229, CLEAN `PROMOTE`, `29/48 = 60.4%`, `72.5%` of Neon) + Wave 2 (`wave_2_routed`, `DEV_HOLD` fast-fail, `VAL_W4` unburned) + Wave 2b (`wave_2b_routed`, `234ea934`, Vault Note 231, honest `HOLD`, unseen `VAL_W4` all-time high `35/48 = 72.92%`, `0` hygiene violations) + **Wave 2c Stage-0 Preregistration Locked (`wave_2c_routed`, `B1d -> B2c`, 4-slot + `70` pooled Triton, `0s` Wave 2c GPU spent, `VAL_W5` & `LOCKBOX_ARENA` 100% unburned)** | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `1` (`VAL_W4` `HOLD`; production bundle `5c2461cf…` untouched).
* `Upstream Friction: coordinator host OnixOS: kiln-fleet iroh-secret.key is 0600 kiln-fleet:kiln-fleet with empty kiln-fleet group -> awaiting host-admin declarative fix; OnixResearch/mneme: (1) mneme lab ingest CLI flag still named --flake-lock; (2) mneme rsi status returns exit 0 when chainValid == false; (3) concurrent mneme lab frontier hits stale Datalog projection mid-ingest -> blocked on Kiln write access; OnixResearch/data-lab: audit-multigen-lineage enforces LockboxFamily on --lockbox, coarse scope disjointness, and rejects teacher_calls > 0 on active splits -> bridged in lab_bridge.rs, upstream flags blocked; OnixResearch/lattice: lattice sim --fail-at false-positive deadlock -> blocked`
