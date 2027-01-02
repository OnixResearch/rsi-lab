# Stage-0 Preregistration: Wave 2 Multi-Epoch Routed Specialists, `DEV_HOLD` Fast-Fail Gate & Parallel 3-Spark Eval (`neon-bootstrap-wave2-3spark-parallel`)

* **Status:** `STAGE-0 DRAFT — PENDING INDEPENDENT ADVERSARIAL REVIEW & PRE-VAL FREEZE (0s WAVE-2 GPU SPENT)`
* **Date:** 2027-01-02
* **Parent Preregistrations:**
  * [`docs/prereg/neon-bootstrap-nemotron-parity-v1.md`](neon-bootstrap-nemotron-parity-v1.md) (`170cfce5`)
  * [`docs/prereg/neon-bootstrap-routed-specialists-v2.md`](neon-bootstrap-routed-specialists-v2.md) (`0dcdc78c`)
* **Primary Orchestration DAG:** `workflows/neon_bootstrap_nemotron_3spark.ncl` (18-node Lattice Nickel DAG; optional standalone preflight `workflows/neon_bootstrap_dev_hold_preflight.ncl`)
* **Clean-Room Boundary:** `MIT OR Apache-2.0` strictly; zero `AGPL-3.0` or external all-rights-reserved code copied or translated.

---

## 1. Explicit Target Provenance & Strict Regime Separation (`AGENTS.md §1`)

Wave 2 explicitly separates its two authorized execution regimes via `RSI_BOOTSTRAP_REGIME` and NEVER uses unqualified "zero-teacher" claims:

| Mode / Arm | `regime` | Target Provenance (`DEV_W2` Train Slice, `144` tasks) | `teacher_calls` (DEV / EVAL) | `optimizer_updates` | `is_rsi_claim_eligible` |
|---|---|---|---|---|---|
| **Track 2A (Hybrid Teacher-Bootstrap)** | `"teacher_bootstrap_distillation"` | Verified standalone `B1_routed` self-wins (`RSI_SELF_WINS_JSONL`, `teacher_calls = 0`, target `>= 40%` of `DEV_W2_TRAIN`) + execution-verified `gemini_neon` critique/repair strictly on remaining `B1_routed` `DEV_W2_TRAIN` failures + `B1`/`B0` ORPO negatives (`teacher_calls = 0`) + `15%` `OOF_36` chat replay | `> 0` (exact count logged) / **`0`** | `> 0` (logged per job) | **`false`** (explicitly non-RSI teacher distillation) |
| **Track 2B (Zero-Teacher Self-Win Consolidation)** | `"sleep_consolidation"` | Strictly execution-verified `B1_routed` self-win rejection sampling on `DEV_W2_TRAIN` (`RSI_SELF_WINS_JSONL`, `teacher_calls = 0`, `E_TEACHER_CALLS_FORBIDDEN` fail-closed) + `B1` failed-rollout ORPO negatives (`teacher_calls = 0`) + `15%` `OOF_36` chat replay | **`0` / `0`** | `> 0` (logged per job) | **`true` (subject to E4 clauses + blind single-use lockbox)** |

* **Rollout Continuation & Peer Driver:** Single-shot deterministic `temperature = 0.0` (`retries = 0`, `sidecar = null`, `tools = none`) evaluated through identical isolated real verifiers (`python3 -I` unit tests, live Spark 2 GB10 CUDA vs eager & `F.scaled_dot_product_attention`, native Rust `rsi-tools noble-gate` / `noble check --fastvc` + `noble-lower`).
* **Campaign Isolation:** `0.0` existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` remains 100% untouched.

---

## 2. Empirical Motivation From Wave 1c (Zero `VAL` Trajectory Inspection)

Wave 1c (`wave_1c_routed`, Vault Note 228, commit `edb9681d`) demonstrated a clean zero-loss jump on strictly unseen `VAL_W2` (`N = 48`):
* `B1_routed` jumped from `B0_v58_blend = 15/48 (31.25%)` to **`22/48 (45.83%)`** (`+7W:0L`, exact one-sided McNemar `p = 0.0078125`) and beat matched-step deranged SFT `placebo_B1 = 13/48 (27.08%)` (`+9W:0L`, `p = 0.00195312`), lifting parity vs zero-tool `Neon (41/48)` from `36.6%` to **`53.7%`** with `2.08%` truncation (`<= 5%`) and `0` paired losses on `HELD_OUT_RETENTION_24` (`15/24` vs `15/24`).
* However, two concrete aggregate bottlenecks caused honest `HOLD` and left `19` tasks of headroom vs Neon:
  1. **Instrument Nondeterminism on Identical-Adapter `v58_anchors_16` (`E_ANCHOR_REGRESSION`):** `3/16` (`18.75%`) anchors drifted across 3 identical `B0_v58_blend` passes (`3/16 -> 2/16`) under `--mamba-ssm-cache-dtype float16 --enable-prefix-caching` when `POST /reset_prefix_cache` was omitted between arms.
  2. **Severe Undertraining in Hard Domains (`nssa` & `triton`):** While `B1_pyfix_sys` converged (`final_loss = 0.0575`, `20/24 = 83.3%` on Python+Systems), `B1_triton` stopped after only `12` steps (`realized_epochs = 0.522`, `final_loss = 1.3782`, `0/12` solved) and `B1_nssa` stopped after only `16` steps (`0.70` epochs, `2/12` solved).
  3. **Placebo Control Parity & Eval Wall-Time:** Wave 1c evaluated `B0`, `B1`, and `placebo_B1` serially on Spark 1 (`3,398.6s` VAL) and ran `placebo_B1` without matched ORPO/norm parity (`1.48×` Frobenius norm divergence on `pyfix_sys`).

---

## 3. Frozen Pool Discipline (`0%` Overlap, Zero Reuse, `LOCKBOX_ARENA` Sealed)

Every pool has **`0%` scenario, seed, repository, symbol, and normalized-AST overlap** (fail-closed `check-overlap` in Node 1):

| Pool ID | Size | Wave 2 Role | Status / Overlap Guarantee |
|---|---:|---|---|
| `DEV_W1` | `160` | Permanently retired Wave 1/1b/1c DEV pool | `0%` overlap vs all `VAL_*`, `DEV_W2`, `LOCKBOX_ARENA` |
| `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2` | `48` each | Permanently retired prior calibration/validation pools | **NEVER reused for Wave 2 promotion decisions** (`0%` overlap vs `DEV_W2`, `VAL_W3`, `LOCKBOX_ARENA`) |
| **`DEV_W2_TRAIN`** | **`144` (`36 × 4`)** | Wave 2 specialist training, ORPO negative harvest, and prompt-only router fitting | Deterministic stratified split of `DEV_W2` (`seed = 20270101`, `hold_per_domain = 4`, verified by both `dev_hold_gate.py` & Rust `rsi-tools parity-gate dev-hold-split`) |
| **`DEV_W2_HOLD`** | **`16` (`4 × 4`)** | **Mandatory fast-fail pre-VAL gate (`RSI_DEV_HOLD_GATE=1`)** before burning any `VAL` pool | **`0%` overlap vs `DEV_W2_TRAIN`**; never seen by trainer or router |
| **`VAL_W3` (Fresh Unseen Validation Pool)** | **`48` (`12 × 4`)** | **Single-use Wave 2 (`B1_routed -> B2_routed`) promotion pool** (new cryptographic pool salt, zero LLM authorship) | **`0%` overlap vs `DEV_W1`, `DEV_W2`, `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2`, `LOCKBOX_ARENA`, FrontierRSI** |
| **`LOCKBOX_ARENA`** | **`48` (`12 × 4`)** | **Blind single-use final `NEMOTRON_PARITY_CONFIRMED` verdict ONLY (`expected == {}`, 2nd replay refused)** | **100% UNTOUCHED until a candidate passes `VAL` promotion at `>= 85%` Neon parity** |
| `HELD_OUT_RETENTION_24` + `v58_anchors_16` | `24 + 16` | Zero-net-regression retention guard (routed honestly through `router_state.json`) | `0%` overlap vs `OOF_36` & all `DEV_*` pools |

---

## 4. Mechanistic Upgrades in Wave 2

### 4.1 Multi-Epoch Hard-Domain Curriculum & Clean-Room `River-1` Controls
All 6 routed `nemotron_moe_full_mamba_shared` specialists (`93` modules across all `52` Nemotron-3.5-Lightning layers, `r = 32`, `lora_alpha = 64.0`, `grad_accum = 2`, `replay_every_n_steps = 4`, `max_seq_len = 4096`, `fail_on_truncate = true`, `kl_beta = 0.03`, `orpo_lambda = 0.10`, `orpo_beta = 0.10`, `orpo_fast_2pass = true`) train with explicit multi-epoch budgets on the undertrained hard domains:

| Specialist Slot (Candidate + Matched Placebo) | `DEV_W2_TRAIN` Positives | `max_steps` Env Knob | Realized Positive Draws (Epochs) | Late-Layer LR Scale (`RSI_LAST_SIXTH_LR_SCALE`) | ORPO / Surgery |
|---|---:|---:|---:|---:|---|
| `B2_nssa` + `placebo_B2_nssa` | `36` `.nssa` | `RSI_STEPS_NSSA=48` | `72` draws (**`2.00` epochs**) | `1.5` (layers `>= 43`)* | `orpo_lambda = 0.10` + Sinkhorn/batched surgery |
| `B2_triton` + `placebo_B2_triton` | `36` Triton | `RSI_STEPS_TRITON=52` | `78` draws (**`2.17` epochs**) | `1.5` (layers `>= 43`)* | `orpo_lambda = 0.10` + Sinkhorn/batched surgery |
| `B2_pyfix_sys` + `placebo_B2_pyfix_sys` | `72` Py+Sys | `RSI_STEPS_PYFIX=32` | `48` draws (`0.67` epochs; warm headroom) | `1.5` (layers `>= 43`)* | `orpo_lambda = 0.10` + Sinkhorn/batched surgery |

*\*Pre-train note on `last_sixth_lr_scale`:* `neon_bootstrap_corpus.py` and `routed_skill_trainer.py` currently enforce clean-room River-1 `E_LAST_SIXTH_LR_BOUNDS` in `(0, 1]` (late-layer damping, e.g. `0.5` or neutral `1.0`). Launching with `RSI_LAST_SIXTH_LR_SCALE=1.5` (late-layer amplification) requires widening `E_LAST_SIXTH_LR_BOUNDS` to `(0, 2.0]` with finite-gradient preflight unit tests prior to the pre-VAL freeze commit; otherwise prospectively pin `RSI_LAST_SIXTH_LR_SCALE=1.0` (or `0.5`) in the freeze commit.

* **Engram N-Gram Prompt Routing (`RSI_ENGRAM_NGRAMS=1`):** Enables zero-VRAM SplitMix64 hashed 2/3-gram structural tags in `DomainSpecialistRouter` (fitted strictly on `DEV_W2_TRAIN` + `v58_dev_noble` + `OOF_36`, fail-closed `>= 98%` 5-fold DEV CV accuracy, sealed with `router_sha256` and verified via pure-Rust `rsi-tools domain-router verify`).
* **Matched-Step & Norm-Matched Placebo Control (`placebo_B2_*`):** Every placebo job receives identical `max_steps`, `learning_rate`, `last_sixth_lr_scale`, `orpo_lambda`, and post-training Frobenius norm matching (`<= 1.05×` candidate delta Frobenius norm per specialist slot) on fixed-point-free prompt/target derangements, eliminating Wave 1c's `1.48×` norm skew.
* **Optional Sharded Training (`RSI_TRAIN_SHARDS`):** Defaults to `1` (single 60 GB BF16 load on Spark 2); supports `RSI_TRAIN_SHARDS=2` across Spark 2 + peer GB10 when `RSI_TRAIN_SHARD_HOSTS` is configured to stay cleanly inside the `<= 7,200s` DEV cumulative worker-second cap.

### 4.2 Deterministic Anchor & Evaluation Invariants (Closing Wave 1c's `E_ANCHOR_REGRESSION`)
1. **Deterministic Mamba-2 SSM Cache & Prefix Cache Discipline (Node 0):** Both Sparks 1 & 3 launch `vllm/vllm-openai:v0.27.1` with `--mamba-ssm-cache-dtype float32` (`RSI_MAMBA_SSM_CACHE_DTYPE=float32`) and `--no-enable-prefix-caching` (`RSI_VLLM_PREFIX_CACHE=0`), rejecting and replacing any stale `float16` or prefix-cached containers automatically.
2. **Fail-Closed `POST /reset_prefix_cache`:** Executed and asserted HTTP 200 (a) during Node 7 hot-swap on both Sparks 1 & 3, (b) before EVERY arm in `eval-vllm-lane` and `eval-cuda-lane`, and (c) immediately before `v58_anchors_16` inside `_eval_retention_suites`.
3. **Pure-Rust `rsi-tools` Gates & Iroh CA Memo (`RSI_USE_RUST_TOOLS=1`, `RSI_IROH_CA_MEMO=1`):**
   * Node 3 executes live `rsi-tools noble-gate smoke` (4 real Noble `.nssa`/`.nsrc` + constant-time red-team checks) alongside live Spark vLLM/CUDA smoke and `r=32` 93-module LoRA probe.
   * Node 8 checks `rsi-tools ca-memo` (or SHA-keyed CA memo store bound to `pool_sha256 + adapter_sha256 + router_sha256 + temp=0.0`) before re-evaluating an unchanged `PARENT_ARM`.

### 4.3 `DEV_HOLD` Fast-Fail Gate & True 3-Spark Parallel Evaluation (`~2×` Faster EVAL)
1. **Shift-Left `DEV_HOLD` Fast-Fail Gate (`RSI_DEV_HOLD_GATE=1`):**
   * Node 5 splits `DEV_W2` (`160`) into `DEV_W2_TRAIN` (`144`) and `DEV_W2_HOLD` (`16`, `4`/domain, `0%` overlap).
   * Right after Node 7 hot-swaps adapters onto Sparks 1 & 3 — and **strictly before Nodes 8–10 touch `VAL_W3`** — Node 7 evaluates `PARENT_ARM` (Spark 1) and `CAND_ARM` (Spark 3) in parallel on `DEV_W2_HOLD` (`16` tasks) and gates via `dev_hold_gate.py evaluate-gate` + pure-Rust `rsi-tools parity-gate dev-hold-eval`:
     * Must satisfy `net_gain >= 3` (`RSI_DEV_HOLD_MIN_NET_GAIN`), `hard_domain_cand_passed >= 1` (`RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES` across `nssa` + `triton`), and `cand_trunc_rate <= 0.05`.
     * On `FAST_FAIL_NO_LEARNING`: exits `E_DEV_HOLD_FAST_FAIL`, burns **`0` `VAL` tasks**, and routes unconditionally through `Merge(Settled)` Node 16 → Node 17 (`restore-3spark-custody`).
2. **True 3-Spark Parallel vLLM Evaluation (Node 8, `RSI_PARALLEL_SPARK_EVAL=1`):**
   * Evaluates/memoizes `PARENT_ARM` once on Spark 1 (`$ENDPOINT`), then forks **`CAND_ARM` on Spark 1 (`$ENDPOINT`)** and **`PLACEBO_ARM` on Spark 3 (`$PEER_ENDPOINT`) concurrently in parallel** (`wait` on both PIDs, failing closed if either exits non-zero), while Node 9 runs Triton kernel generation on Spark 3 and CUDA execution on Spark 2 concurrently (`~2×` faster EVAL wall-clock).

---

## 5. Compute Budget Caps & Binding Stop Rules (Sprint 22+ 3-Spark GB10)

* **DEV Cumulative Worker-Seconds Cap (`<= 7,200s`):**
  * Node 5 `DEV_W2_TRAIN` self-win/negative harvest + verification (`<= 1,400s`) + Node 6 multi-epoch 6-job training (`~5,200s` single-load or `~2,800s` wall / `~5,400s` cumulative worker-seconds under `RSI_TRAIN_SHARDS=2`) = **`<= 6,800s <= 7,200s`**.
* **VAL / EVAL Cumulative Worker-Seconds Cap (`<= 7,200s`):**
  * Node 7 `DEV_HOLD` (`16` tasks × 2 arms in parallel, `~450s`) + Nodes 8–10 parallel 3-Spark `VAL_W3` (`48` tasks + Retention-24 + `v58_anchors_16` across 3 arms + Neon receipt, `~1,800s` wall / `~3,100s` cumulative worker-seconds) = **`~3,550s <= 7,200s`**.
* **Binding Stop & Promotion Rules (`AGENTS.md §2 & §6`):**
  1. **Pre-Train Smoke Gate (`<= 90s` GPU):** Positive control `>= 80%`, raw-token truncation `<= 5%`, `rsi-tools noble-gate smoke` `PASS`, and live `r=32` 93-module LoRA forward probe `PASS` on both Sparks 1 & 3.
  2. **`DEV_HOLD` Fast-Fail Gate:** Abort before touching `VAL_W3` if `net_gain < 3`, `hard_domain_cand_passed < 1`, or `truncation_rate > 0.05`.
  3. **Paired Statistical Promotion Gate on Fresh `VAL_W3` (`N = 48`):**
     * Exact one-sided paired McNemar **`p < 0.025` vs `PARENT_ARM`** (`net_gain > 0`), **AND**
     * Exact one-sided paired McNemar **`p < 0.025` vs matched-step + norm-matched `PLACEBO_ARM`** (`net_gain > 0`), **AND**
     * Pooled raw-token truncation **`<= 5%`** (`<= 2/48`) AND per-domain truncation **`<= 1/12`**, **AND**
     * Zero net regression on **`HELD_OUT_RETENTION_24`** (`passed >= parent`, `<= 1/24` paired loss) AND **`v58_anchors_16`** (`passed >= parent`, deterministic `float32` SSM + reset prefix cache), evaluated honestly through `router_state.json`.
  4. **Lockbox Gate (`LOCKBOX_ARENA`):** Remains **100% sealed and untouched** unless a promoted candidate achieves `>= 85%` Neon parity on `VAL_W3` (and is cleared in a separate pre-lockbox freeze commit); 2nd replay refused fail-closed (`E_LOCKBOX_REPLAY_REFUSED`).
  5. **Unconditional Custody:** `Merge(Settled)` Node 16 → Node 17 unconditionally stops SSH tunnels and restores `vllm_dsv41` across all 3 Sparks on promote, hold, smoke-fail, `DEV_HOLD` fast-fail, or any mid-flight error.

---

## 6. Stage-0 Pre-GPU Checklist

- [ ] Independent Stage-0 Adversarial Preregistration Review (`0` blockers, `0` warnings)
- [ ] Add fresh `VAL_W3` pool spec (`0%` overlap vs `DEV_W1`, `DEV_W2`, `VAL_W0..W2`, `LOCKBOX_ARENA`), matched-ORPO/norm-matched placebo parity, and (if using `1.5`) `last_sixth_lr_scale <= 2.0` preflight before live Wave 2 GPU launch
- [x] `lattice import --check`, `lattice lint --strict` (`fatal=0, warnings=0`), `lattice sim --all-branches` (`deadlocked=0, 6/6`), and `workflow_shell_linter.py` (`0` findings) clean on `workflows/neon_bootstrap_nemotron_3spark.ncl`
- [ ] Pre-VAL freeze commit pushed to `origin/main` strictly before generating/running `VAL_W3`

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `37/37` + `ep60` `K_0 -> K_1` + `ep62` (`v6`, `8,118` Mantle CA roots) + Vault Note 225 (`HOLD` erratum) + Wave 1 (`HOLD`) + Wave 1b (`HOLD`) + Wave 1c (`wave_1c_routed`, Vault Note 228, `B1_routed 22/48` vs `B0 15/48 [+7W:0L, p=0.0078]` vs `placebo_B1 13/48 [+9W:0L, p=0.00195]`, honest `HOLD` on `E_ANCHOR_REGRESSION`, `LOCKBOX_ARENA` 100% untouched) + **Wave 2 Stage-0 Preregistration Draft (`neon-bootstrap-wave2-3spark-parallel.md`, `0s` Wave-2 GPU spent)** | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
* `Upstream Friction: rsi-lab (pre-launch Wave 2 follow-ups outside Worker 1 scope): (1) tools/nemotron-rsi/neon_bootstrap_corpus.py & routed_skill_trainer.py enforce E_LAST_SIXTH_LR_BOUNDS in (0, 1] (widen to (0, 2.0] before using RSI_LAST_SIXTH_LR_SCALE=1.5, or pin 0.5/1.0 in pre-VAL freeze); (2) add fresh VAL_W3 pool salt in parity_arena_gen.py so retired VAL_W2 is never reused; OnixResearch/lattice: lattice sim --fail-at false-positive deadlock -> blocked by kiln-fleet iroh-secret.key permission gap on coordinator host`
