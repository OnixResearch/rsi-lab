# Stage-0 Preregistration: Gen-2 Stacked Wave 2 Routed Specialists (`B1d_routed -> B2_routed`) on `DEV_W2` + Fresh Unseen `VAL_W4` (`neon-bootstrap-wave2-gen2-b1d-to-b2`)

* **Status:** `STAGE-0 AUDITED & READY — PRE-VAL FREEZE COMMIT ON origin/main STRICTLY BEFORE GENERATING VAL_W4 / COLLECTING neon_VAL_W4_v1.jsonl (0s WAVE-2 GPU SPENT)`
* **Date:** 2027-01-02
* **Parent Preregistrations:**
  * [`docs/prereg/neon-bootstrap-nemotron-parity-v1.md`](neon-bootstrap-nemotron-parity-v1.md) (`170cfce5`)
  * [`docs/prereg/neon-bootstrap-routed-specialists-v2.md`](neon-bootstrap-routed-specialists-v2.md) (`0dcdc78c`)
  * [`docs/prereg/neon-bootstrap-wave2-3spark-parallel.md`](neon-bootstrap-wave2-3spark-parallel.md) (`d962398f` — Wave 1d `PROMOTE`)
* **Primary Orchestration DAG:** `workflows/neon_bootstrap_nemotron_3spark.ncl` (18-node Lattice Nickel DAG, Gen-2 warm-start + `VAL_W4` enabled)
* **Clean-Room Boundary:** `MIT OR Apache-2.0` strictly; zero `AGPL-3.0` or external all-rights-reserved code copied or translated.

---

## 1. Lineage & Promotion Prerequisite Met (`AGENTS.md §6(5)`)

Wave 1d (`wave_1d_routed`, pre-VAL freeze commit `d962398f`, Vault Note 229) achieved a clean, independently audited **`PROMOTE`** on strictly unseen `VAL_W3` (`N = 48`, `0%` overlap across all `608` prior tasks):
* **Promoted Gen-1 Champion (`B1d_routed`):** Sealed in `wave_lineage_receipt.json` (`promoted_arm = "B1d"`, `adapter_sha256 = d2f3b74cfe6a9311…`, `decision = "PROMOTE"`, `failed_gates = []`).
* **Audited `VAL_W3` Scoreboard:** `B1d_routed = 29/48 (60.42%)` vs `B0_v58_blend = 14/48 (29.17%)` (`+16W:1L`, exact one-sided McNemar `p = 0.00013733`) and vs matched-step deranged SFT `placebo_B1d = 14/48 (29.17%)` (`+16W:1L`, `p = 0.00013733`), reaching **`72.5%` of zero-tool Gemini Neon (`40/48 = 83.33%`)** with `0/48 (0.0%)` truncation, `HELD_OUT_RETENTION_24 = 15/24` (`0` paired losses), and `v58_anchors_16 = 2/16` (`0` net regression).
* **Domain Baseline & Clear Gen-2 Upside:**
  * Latest-Noble `.nssa`: **`12/12 (100.0%)`** — already tied zero-tool Gemini Neon; Wave 2 consolidates cleanly without overtraining (`10` steps).
  * Blackwell Triton (live Spark 2 GB10 CUDA): **`2/12 (16.7%)`** (half of Neon's `4/12`) after `1.14` epochs; Wave 2 stacks `+1.17` epochs (`2.31` cumulative epochs) to push Triton higher.
  * Systems & Meta-Policy: **`9/12 (75.0%)`** (`+2` over `B0`).
  * Multi-File Python Bug-Fix: **`6/12 (50.0%)`** after Wave 1d's intentionally short `12`-step (`0.29` epoch, `final_loss = 1.3474`) `pyfix_sys` slot (vs Wave 1c's `14`-step `loss = 0.0575` which scored `11/12 = 91.7%`). Wave 2 gives `pyfix_sys` `18` warm-started steps (`+0.44` epochs -> `0.73` cumulative, `2.5×` Wave 1d) to capture this headroom.
* **Causal Multi-Generation Inheritance (`AGENTS.md §6(5)`):** Wave 2 strictly stacks **`B1d_routed -> B2_routed`** by warm-starting every specialist (`B2_<slot>` AND matched `placebo_B2_<slot>`) from the hashed, promoted Gen-1 weights (`B1d_<slot>`) reloaded in a fresh process with zero human edits between generations.

---

## 2. Explicit Target Provenance & Strict Regime Separation (`AGENTS.md §1`)

Wave 2 runs strictly under **`regime = "teacher_bootstrap_distillation"`** (never unqualified "zero-teacher"):

| Field | Frozen Wave 2 Specification |
|---|---|
| **`regime`** | `"teacher_bootstrap_distillation"` |
| **`parent_arm -> cand_arm`** | Promoted `B1d_routed` (`B1d_nssa`, `B1d_triton`, `B1d_pyfix_sys`, `B0_v58_blend`) `->` `B2_routed` (`B2_nssa`, `B2_triton`, `B2_pyfix_sys`, `B0_v58_blend` frozen fallback) |
| **`bootstrap_teacher`** | `"gemini_neon"` — **hybrid `DEV_W2_TRAIN` positive corpus:** live `B1d_routed` verified `teacher_calls = 0` self-wins (`parent_self_wins.jsonl`, harvested via `parity_arena_gen.py harvest-b0-dev-negatives --router-state $RSI_PARENT_ROUTER_STATE --router-role candidate --self-wins-out`) merged with `neon_DEV_W2_v1.jsonl` repairs on `DEV_W2_TRAIN` (`n_self_wins` & exact `self_win_fraction` logged in `dev_corpus_receipt_w2.json`) |
| **ORPO Negatives & Eval Provenance** | **`teacher_calls = 0`** on live `B1d_routed` `DEV_W2_TRAIN` hard-negative harvest (`b0_dev_rollouts.jsonl`, routed through promoted `B1d`'s `router_state.json`); **`teacher_calls = 0`** on `DEV_W2_HOLD` and `VAL_W4` evaluation |
| **Replay Mix** | `15%` `OOF_36` chat replay per routed specialist (`replay_every_n_steps = 4`) + frozen `B0_v58_blend` routing for `chat_general` / `v58_anchor` (`0%` `VAL_W4` / `LOCKBOX_ARENA` overlap) |
| **`optimizer_updates`** | `> 0` (logged per specialist job in `trainer_receipt_w2.json`) |
| **`is_rsi_claim_eligible`** | **`false`** (hybrid teacher-bootstrap distillation with logged `self_win_fraction`; unqualified zero-teacher RSI claims remain gated on `AGENTS.md §1` E4 + blind `LOCKBOX_ARENA`) |
| **Rollout Continuation & Verifiers** | Single-shot deterministic `temperature = 0.0` (`retries = 0`, `sidecar = null`, `tools = none`) through isolated real verifiers (`python3 -I` unit tests, live Spark 2 GB10 CUDA vs eager & `F.scaled_dot_product_attention`, native Rust `rsi-tools noble-gate` / `noble check --fastvc` + `noble-lower`) |
| **Campaign & Production Isolation** | **`0.0`** existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` and **`LOCKBOX_ARENA` (`48` tasks) remain 100% untouched** |

---

## 3. Frozen Pool Discipline (`0%` Overlap Across All 9 Pools = `656` Tasks)

Node 1 enforces fail-closed `check-overlap` across all **9 pools (`656` tasks total)** (`DEV_W1`, `DEV_W2`, `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2`, `VAL_W3`, `VAL_W4`, `LOCKBOX_ARENA`) plus FrontierRSI (`0%` scenario, seed, repository, symbol, and normalized-AST overlap):

| Pool ID | Size | Wave 2 Role | Status / Overlap Guarantee |
|---|---:|---|---|
| **`DEV_W2_TRAIN`** | **`144` (`36 × 4`)** | `B1d_routed` self-win + ORPO-negative harvest, hybrid Neon repair corpus, Gen-2 warm-start training, and prompt-only router fitting | Deterministic stratified split of `DEV_W2` (`seed = 20270101`, `hold_per_domain = 4`, verified by `dev_hold_gate.py` & Rust `rsi-tools parity-gate dev-hold-split`) |
| **`DEV_W2_HOLD`** | **`16` (`4 × 4`)** | **Mandatory fast-fail pre-VAL gate (`RSI_DEV_HOLD_GATE=1`)** before touching `VAL_W4` | **`0%` overlap vs `DEV_W2_TRAIN`**; never seen by trainer or router |
| `DEV_W1`, `VAL_W0..W3` | `160 + 240` | Retired prior Wave 1 / 1b / 1c / 1d pools | **NEVER reused for Wave 2 training or promotion** (`0%` overlap vs `DEV_W2`, `VAL_W4`, `LOCKBOX_ARENA`) |
| **`VAL_W4` (Fresh Unseen Validation Pool)** | **`48` (`12 × 4`)** | **Single-use Gen-2 Wave 2 (`B1d_routed -> B2_routed`) promotion pool** (new cryptographic pool salt, zero LLM authorship; generated & Neon-scored strictly AFTER pre-VAL freeze commit on `origin/main`) | **`0%` overlap vs all other 8 pools (`608` tasks) & FrontierRSI** |
| **`LOCKBOX_ARENA`** | **`48` (`12 × 4`)** | **Blind single-use final `NEMOTRON_PARITY_CONFIRMED` verdict ONLY (`expected == {}`, 2nd replay refused)** | **100% UNTOUCHED during Wave 2** (opened ONLY in a separate pre-lockbox freeze commit if `B2_routed` promotes at `>= 85%` Neon parity) |
| `HELD_OUT_RETENTION_24` + `v58_anchors_16` | `24 + 16` | Zero-net-regression retention guard (routed honestly through `router_state.json`) | `0%` overlap vs `OOF_36` & all `DEV_*` pools |

---

## 4. Exact Budget-Safe Gen-2 Warm-Start Step Math, Controls & Hyperparameters

### 4.1 Single Spark 2 Load Step Budget (`init_adapter_dir = B1d_<slot>`, `kl_anchor_init_adapter = true`)
All 6 routed `nemotron_moe_full_mamba_shared` specialists (`93` modules across all `52` Nemotron-3.5-Lightning layers, `r = 32`, `lora_alpha = 64.0`, `grad_accum = 2`, `replay_every_n_steps = 4` -> `1.75` pos/step, `max_seq_len = 4096`, `fail_on_truncate = true`, `kl_beta = 0.03` KL-anchored to the warm-start parent `init_adapter_dir = B1d_<slot>` via `kl_anchor_init_adapter = true`, `orpo_beta = 0.10`, `orpo_fast_2pass = true`) train in a **single 60 GB BF16 model load on Spark 2**, wired via `--parent-adapters-dir "$RSI_PARENT_ADAPTERS_DIR" --parent-router-state "$RSI_PARENT_ROUTER_STATE"`:

| Specialist Slot (Candidate + Matched Placebo) | Warm-Start Parent (`kl_anchor_init_adapter=true`) | `DEV_W2_TRAIN` Positives | Frozen Env Knob | Realized Pos Draws (`1.75`/step) | Wave 2 / Cumulative Epochs | Est. Runtime (Cand + Placebo) |
|---|---|---:|---:|---:|---:|---:|
| `B2_nssa` + `placebo_B2_nssa` | `B1d_nssa` (`12/12` on `VAL_W3`) | `36` `.nssa` | **`RSI_STEPS_NSSA=10`** | `17.5` draws | `0.49` ep (`1.63` cum. consolidation) | **`~497s–661s`** |
| `B2_triton` + `placebo_B2_triton` | `B1d_triton` (`1.14` ep in W1d) | `36` Triton | **`RSI_STEPS_TRITON=24`** | `42.0` draws | `1.17` ep (**`2.31` cum. epochs**) | **`~2,121s`** |
| `B2_pyfix_sys` + `placebo_B2_pyfix_sys` | `B1d_pyfix_sys` (`0.29` ep in W1d) | `72` Py+Sys | **`RSI_STEPS_PYFIX=18`** | `31.5` draws | `0.44` ep (`0.73` cum. — `2.5×` W1d) | **`~936s–972s`** |
| **Fixed Spark 2 Overhead** | Single BF16 load + 4-cand `ortho_stack` probe/surgery | — | `RSI_TRAIN_SHARDS=1` | — | — | `437s` load + `382s–491s` surgery |
| **Node 6 Total (`<= 6,000s` node timeout)** | — | `144` | — | `91.0` draws | — | **`~4,373s–4,936s <= 6,000s` (`+1,064s` margin)** |

* **DEV Cumulative Worker-Seconds (`<= 7,200s` Cap):** 4-way concurrent live smoke (`<= 90s`, closing Wave 1d's `127.0s` `P1-1` finding) + Node 5 live `B1d_routed` `DEV_W2_TRAIN` rollout harvest & Spark 2 CUDA verification (`~1,407s–1,537s`, producing both `b0_dev_rollouts.jsonl` ORPO hard negatives and `parent_self_wins.jsonl` verified self-wins) + Node 6 training (`~4,373s–4,936s`) = **`~5,880s–6,573s <= 7,200s`** (even including `DEV_W2_HOLD` `314s` -> **`<= 6,887s <= 7,200s`**).
* **VAL / EVAL Cumulative Worker-Seconds (`<= 7,200s` Cap):** Node 7 `DEV_W2_HOLD` (`16` tasks × 2 arms in parallel, `~314s`) + Nodes 8–10 parallel 3-Spark `VAL_W4` (`48` tasks + `Ret24` + `v58_anchors_16` across `B1d_routed`, `B2_routed`, `placebo_B2`, `~2,307s`) = **`~2,621s <= 7,200s` (`+4,579s` margin)**.

### 4.2 Honest Warm-Started Placebo Control (`100%` Faithful to Code)
Each placebo adapter (`placebo_B2_nssa`, `placebo_B2_triton`, `placebo_B2_pyfix_sys`) is a **matched-step (`10 / 24 / 18`) warm-started (`init_adapter_dir = B1d_<slot>`, `kl_anchor_init_adapter = true`) deranged SFT placebo**:
* Starts from the exact same promoted `B1d_<slot>` weights as `B2_<slot>` so any advantage of `B2_routed` over `placebo_B2` proves genuine Gen-2 learning signal rather than parent inheritance or extra gradient noise.
* `placebo_shuffled = true` with fixed-point-free prompt/target derangement (`verdict_corr = 0.0`, zero prompt assigned its own target), **`orpo_active = false`**, and **`surgery = null`**.
* Both `B2_routed` and `placebo_B2` route through the identical prompt-only `router_state.json` (with `candidate` vs `placebo` slot mapping and shared frozen `B0_v58_blend` fallback).

### 4.3 Exact Frozen Hyperparameters, Serving & Gates
* **Gen-2 Warm-Start & Training Knobs:** `RSI_BOOTSTRAP_WAVE=2`, `RSI_WAVE_TAG=wave_2_routed`, `RSI_PREV_WAVE_TAG=wave_1d_routed`, `RSI_PARENT_ARM=B1d`, `RSI_CAND_ARM=B2`, `RSI_PLACEBO_ARM=placebo_B2`, `RSI_DEV_POOL_ID=DEV_W2`, `RSI_EVAL_POOL_ID=VAL_W4`, `RSI_ROUTED_SPECIALISTS=1`, `RSI_PARENT_ROUTER_STATE=<wave_1d_router_state.json>`, `RSI_PARENT_ADAPTERS_DIR=<remote_work>/neon_bootstrap/wave_1d_routed/adapters`, `RSI_STEPS_NSSA=10`, `RSI_STEPS_TRITON=24`, `RSI_STEPS_PYFIX=18`, `RSI_REPLAY_EVERY_N_STEPS=4`, `RSI_LAST_SIXTH_LR_SCALE=1.0`, `RSI_ENGRAM_NGRAMS=1`, `RSI_ORPO_LAMBDA=0.10`, `RSI_TRAIN_SHARDS=1`, `RSI_EXTERNAL_CUSTODY=0`.
* **Deterministic 10-Adapter Dual-Spark Serving:** `RSI_MAMBA_SSM_CACHE_DTYPE=float32`, `RSI_VLLM_PREFIX_CACHE=0`, `MAX_LORAS=12` (auto-selected when `WAVE > 1` & `ROUTED=1` to host all `10` adapters simultaneously: `B0_v58_blend` + `3` promoted `B1d_*` + `3` `B2_*` + `3` `placebo_B2_*`), fail-closed `POST /reset_prefix_cache` (`success == true`), fail-closed 64-char SHA-256 verification for all `10/10` adapters on both Sparks 1 & 3, and per-Spark exclusive locks (`spark1_vllm` / `spark3_vllm`).
* **Shift-Left `DEV_HOLD` Fast-Fail Gate (`RSI_DEV_HOLD_GATE=1` on `DEV_W2_HOLD`, `16` tasks = `4 × 4`):**
  * Because promoted `B1d_routed` already solves ~`60%` (including `4/8` hard-domain tasks on `DEV_W1_HOLD`), requiring `+3` net gain on a `16`-task holdout would cause high false-rejection risk against a strong Gen-1 parent. We therefore prospectively pin:
    * **`RSI_DEV_HOLD_MIN_NET_GAIN=1`** (`B2_routed` strictly beats `B1d_routed` on `DEV_W2_HOLD`, `net_gain >= 1`),
    * **`RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES=4`** (`>= 4/8` hard-domain passes across `.nssa` + Triton, preserving or improving upon `B1d`'s `4/8` floor),
    * **`RSI_DEV_HOLD_MAX_TRUNC_RATE=0.07`** (`<= 1/16` on `DEV_HOLD`; **strict `<= 0.05` remains enforced on `VAL_W4`**).
  * Verified by both `dev_hold_gate.py evaluate-gate` and pure-Rust `rsi-tools parity-gate dev-hold-eval`; `FAST_FAIL_NO_LEARNING` aborts with **`0` `VAL_W4` tasks burned** and restores 3-Spark custody via `Merge(Settled)`.
* **Parallel Eval, Rust Tooling & CA Memo:** `RSI_PARALLEL_SPARK_EVAL=1` (Node 8 runs `B1d_routed` once on Spark 1 with `RSI_IROH_CA_MEMO=1`, then `B2_routed` on Spark 1 and `placebo_B2` on Spark 3 concurrently), `RSI_USE_RUST_TOOLS=1` (`noble-gate smoke`, `domain-router verify`, `parity-gate dev-hold-split` / `dev-hold-eval`, `ca-memo`).

---

## 5. Binding Stop, Promotion & Lockbox Rules (`AGENTS.md §2 & §6`)

1. **Pre-Train Smoke Gate (`<= 90s` GPU, Node 3):** 4-way concurrent live smoke `wall_s <= 90s`, positive control `>= 80%`, raw-token truncation `<= 5%`, `rsi-tools noble-gate smoke` `PASS`, and live `r=32` 93-module LoRA forward probe `PASS` on both Sparks 1 & 3.
2. **`DEV_HOLD` Fast-Fail Gate (Node 7):** Abort before touching `VAL_W4` if `net_gain < 1`, `hard_domain_cand_passed < 4`, or `cand_trunc_rate > 0.07` (`> 1/16`).
3. **Paired Statistical Promotion Gate on Fresh Unseen `VAL_W4` (`N = 48`, Nodes 12–13):**
   * Exact one-sided paired McNemar **`p < 0.025` vs promoted `B1d_routed`** (`net_gain > 0`), **AND**
   * Exact one-sided paired McNemar **`p < 0.025` vs warm-started matched-step `placebo_B2`** (`net_gain > 0`), **AND**
   * Pooled raw-token truncation **`<= 5%`** (`<= 2/48`) AND per-domain truncation **`<= 1/12`**, **AND**
   * Zero net regression on **`HELD_OUT_RETENTION_24`** (`passed >= parent`, `<= 1/24` paired loss) AND **`v58_anchors_16`** (`passed >= parent`).
4. **Lockbox Discipline (`LOCKBOX_ARENA`):** **`LOCKBOX_ARENA` stays 100% sealed and untouched during Wave 2.** It may ONLY be opened in a separate, subsequent pre-lockbox freeze commit if `B2_routed` promotes on `VAL_W4` at **`>= 85%` zero-tool Neon parity** (`expected == {}`, 2nd replay refused fail-closed).
5. **Unconditional Custody (Nodes 16–17):** `Merge(Settled)` unconditionally stops SSH tunnels and restores `vllm_dsv41` across all 3 Sparks on promote, hold, smoke-fail, `DEV_HOLD` fast-fail, or any mid-flight error.

---

## 6. Stage-0 Pre-VAL Freeze Checklist

- [x] Gen-1 parent `B1d_routed` independently audited & legally promoted (`wave_lineage_receipt.json`, `d2f3b74c…`, Vault Note 229; audit items `P1-1`, `P1-2`, `P2-1` closed)
- [x] `workflows/neon_bootstrap_nemotron_3spark.ncl` upgraded for `VAL_W4` (`9` pools / `656` tasks), Node 5 parent routed hot-swap + self-win/ORPO harvest + `--parent-adapters-dir`/`--parent-router-state` warm-start wiring, and Node 7 `10`-adapter (`<= MAX_LORAS=12`) dual-Spark SHA-256 verification
- [x] Budget-safe Gen-2 warm-start step math verified (`10/24/18` -> Node 6 `~4,373s–4,936s <= 6,000s`, DEV `~5,880s–6,573s <= 7,200s` [`<= 6,887s` even incl. `DEV_W2_HOLD`], VAL `~2,621s <= 7,200s`)
- [x] `lattice import --check`, `lattice lint --strict` (`fatal=0, warnings=0`), `lattice sim --all-branches` (`6/6`), and `workflow_shell_linter.py` (`0` findings) clean
- [x] Stage-0 independent adversarial preregistration review complete (all 3 blockers closed) & pre-VAL freeze commit pushed to `origin/main` strictly **BEFORE** generating `VAL_W4` / collecting `neon_VAL_W4_v1.jsonl`

---

## 7. Wave 2b Pre-VAL Amendment (Post-Wave-2 Forensic Audit)

Following Wave 2's shift-left `DEV_W2_HOLD` fast-fail (`wave_2_routed`, `1f6a2040`, Vault Note 230: `12/16` vs `12/16`, `0/4` Triton, `val_pool_burned = false`, strictest inclusive DEV `6,757.3s <= 7,200s`, `VAL = 0.0s`) and independent forensic audit (`P0-1`, `P1-1`, `P1-2`, `P1-3`), this prospective amendment locks **Wave 2b (`wave_2b_routed`)** strictly before spending any Wave 2b GPU budget or burning `VAL_W4`:

### 7.1 Frozen Wave 2b Identity, Arms & Unburned Asset Reuse
* **Run & Arm Identifiers:** `wave_tag = "wave_2b_routed"`, `cand_arm = "B2b"`, `placebo_arm = "placebo_B2b"`, `parent_arm = "B1d"` (`B1d_routed`, `d2f3b74cfe6a9311…`), `regime = "teacher_bootstrap_distillation"` (`is_rsi_claim_eligible = false`).
* **Sealed Asset Reuse & Unburned Splits:** Reuses Wave 2's already-sealed `neon_DEV_W2_v1.jsonl` (`1623b1ce…`) and **100% unburned `VAL_W4` (`pool_sha256 = 79670c38…`, `48` tasks) + `neon_VAL_W4_v1.jsonl` (`2c61557f…`)**. **`LOCKBOX_ARENA` (`48` tasks) remains 100% untouched**; **`0.0` existing-campaign `α` spent**; production Harbor/Rust bundle `5c2461cf…` untouched.
* **Cumulative GPU Compute Caps:** Strictly `<= 7,200s` inclusive DEV worker-seconds and `<= 7,200s` inclusive VAL worker-seconds across the 3-Spark DGX GB10 fleet.

### 7.2 Sandbox & Verifier Fix (Honest Baseline Disclosure)
* **`safe_torch.cuda` Read-Only / Synchronization Proxy + Expanded `_allowed_tl`:** Expose strictly read-only / stream-sync CUDA inspection (`is_available`, `current_device`, `device_count`, `device`, `synchronize`, `current_stream`, `get_device_capability`, `get_device_properties`) on `safe_torch` (zero filesystem/network/escape surface) alongside expanded `_allowed_tl` primitives in `tools/nemotron-rsi/parity_arena_gen.py`. This eliminates the confirmed **`17/17 (100%)` `torch.cuda.device` wipeout** (incl. `6/6` `swiglu_mlp` + `3/6` `fused_rmsnorm`) on `DEV_W2` Neon demonstrations (`19 -> ~34–36` surviving Triton positives).
* **Honest Baseline Disclosure:** Fixing `safe_torch.cuda` and `_allowed_tl` is applied symmetrically to ALL arms (`B1d_routed`, `B2b_routed`, `placebo_B2b`, and Gemini Neon re-scoring of `neon_VAL_W4_v1.jsonl`), which **also raises Gemini Neon's `VAL_W4` Triton baseline** (making the `>= 85%` parity bar strictly harder and 100% apples-to-apples).

### 7.3 Archetype-Stratified `DEV_W2_HOLD` (`hold_per_domain = 6`, `24` Tasks)
* Both `tools/nemotron-rsi/dev_hold_gate.py` and pure-Rust `crates/rsi-governance/src/parity_arena_gate.rs` (`split_dev_pool_stratified`) now execute identical bit-for-bit round-robin archetype stratification keyed on `(seed, source_pool_id, domain, archetype, task_id)` with `0%` overlap across `(task_id, normalized_prompt_sha256, symbol_name)`:
  * **`DEV_W2_HOLD = 24` tasks (`hold_per_domain = 6`):** Guarantees **`6/6` Triton archetypes**, **`4/4` Systems archetypes**, **`6/8` Python archetypes**, and **`6/6` Noble `.nssa` archetypes**.
  * **`DEV_W2_TRAIN = 136` tasks (`34 × 4`):** Strictly disjoint (`0%` overlap vs `DEV_W2_HOLD`, `VAL_W4`, and `LOCKBOX_ARENA`).
* **Frozen Wave 2b `DEV_W2_HOLD` Thresholds:** `RSI_HOLD_PER_DOMAIN=6`, `RSI_DEV_HOLD_MIN_NET_GAIN=1` (`B2b` strictly beats `B1d`), `RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES=6` (preserving `B1d`'s `6/6` `.nssa` floor while requiring Triton lift or full hard-domain retention), `RSI_DEV_HOLD_MAX_TRUNC_RATE=0.07` (`<= 1/24` on `DEV_HOLD`; strict `<= 0.05` unchanged on `VAL_W4`).

### 7.4 Frozen Wave 2b Training Schedule & Trainer Stability Fixes (`P1-1` / `P1-2`)
* **Step Schedule `0 / 26 / 18` (`RSI_STEPS_NSSA=0`, `RSI_STEPS_TRITON=26`, `RSI_STEPS_PYFIX=18`):**
  * **`B2b_nssa` (`0` steps — Frozen Carry-Forward of `B1d_nssa`):** `B1d_nssa` already scored `12/12 (100%)` on `VAL_W3` and `36/36 (100%)` on `DEV_W2_TRAIN` (`0` ORPO negatives), whereas `10` warm-start steps drifted to `mean_kl = 4.0343` with `weight_surgery_sweep = null`. Carrying `B1d_nssa` forward unchanged (`executed_steps = 0`, `carried_forward = true`) eliminates `.nssa` KL drift and saves `~600s` Spark 2 compute.
  * **`B2b_triton` (`26` steps, `~1.44` epochs over recovered `~34–36` Triton positives)** + matched warm-started `placebo_B2b_triton` (`26` steps).
  * **`B2b_pyfix_sys` (`18` steps)** + matched warm-started `placebo_B2b_pyfix_sys` (`18` steps).
* **Trainer Stability Invariants (`P1-1` / `P1-2`):**
  * **Warm-start delta-only `scale_0.75`:** Weight surgery scales strictly the Gen-2 delta `0.75 * (W - W_init) + W_init` rather than attenuating the inherited `B1d` base weights.
  * **`>= 2`-step LR warmup:** Eliminates step-0 gradient shock on warm-started LoRA weights.
  * **Clamped K3 KL (`log_ratio` clamped to `[-5, 5]`, per-step KL cap `20.0`):** Prevents unbounded K3 KL spikes during warm-start consolidation.
* **3-Spark DAG Parallelism (`workflows/neon_bootstrap_nemotron_3spark.ncl`):** Node 3 passes `--peer-endpoint "$PEER_ENDPOINT"` to `g0-live-smoke` and parallelizes `probe_r32_host` across Sparks 1 & 3 (`~28s` saved); Node 5/6 accept `max_steps = 0` (`carried_forward = true`) cleanly; Node 7 parallelizes `vhl.sync_and_hot_swap` across Sparks 1 & 3 via `ThreadPoolExecutor(max_workers=2)` (`~106s` saved).

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `37/37` + `ep60` `K_0 -> K_1` + `ep62` (`v6`, `8,118` Mantle CA roots) + Vault Note 225 (`HOLD` erratum) + Wave 1/1b/1c (`HOLD`) + Wave 1d (`wave_1d_routed`, `d962398f`, Vault Note 229, CLEAN `PROMOTE`: `B1d_routed = 29/48 [60.42%, 72.5% of Neon 40/48]`) + Wave 2 (`wave_2_routed`, `1f6a2040`, Vault Note 230, intentional `DEV_HOLD` `FAST_FAIL_NO_LEARNING`, `val_pool_burned = false`, strictest inclusive DEV `6,757.3s <= 7,200s`, `VAL = 0.0s`) + **Wave 2b Pre-VAL Amendment Locked (`wave_2b_routed`, `B1d -> B2b`, `0s` Wave 2b GPU spent, `VAL_W4` & `LOCKBOX_ARENA` 100% unburned)** | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
* `Upstream Friction: coordinator host OnixOS: kiln-fleet iroh-secret.key permission gap -> awaiting host-admin declarative fix; OnixResearch/lattice: lattice sim --fail-at false-positive deadlock -> blocked`
