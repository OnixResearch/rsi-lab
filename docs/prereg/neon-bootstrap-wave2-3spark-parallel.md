# Stage-0 Preregistration: Wave 1d Routed Specialists (`B0_v58_blend -> B1d_routed`), `DEV_HOLD` Fast-Fail Gate & Parallel 3-Spark Eval (`neon-bootstrap-wave2-3spark-parallel`)

* **Status:** `STAGE-0 ALIGNED — READY FOR PRE-VAL FREEZE COMMIT ON origin/main STRICTLY BEFORE GENERATING VAL_W3 / COLLECTING neon_VAL_W3_v1.jsonl (0s WAVE-1D GPU SPENT)`
* **Date:** 2027-01-02
* **Parent Preregistrations:**
  * [`docs/prereg/neon-bootstrap-nemotron-parity-v1.md`](neon-bootstrap-nemotron-parity-v1.md) (`170cfce5`)
  * [`docs/prereg/neon-bootstrap-routed-specialists-v2.md`](neon-bootstrap-routed-specialists-v2.md) (`0dcdc78c`)
* **Primary Orchestration DAG:** `workflows/neon_bootstrap_nemotron_3spark.ncl` (18-node Lattice Nickel DAG; optional standalone preflight `workflows/neon_bootstrap_dev_hold_preflight.ncl`)
* **Clean-Room Boundary:** `MIT OR Apache-2.0` strictly; zero `AGPL-3.0` or external all-rights-reserved code copied or translated.

---

## 1. Lineage & Why Wave 1d Starts From Promoted `B0_v58_blend` (`AGENTS.md §6(5)`)

Wave 1c (`wave_1c_routed`, Vault Note 228, commit `edb9681d`) demonstrated a clean zero-loss jump on strictly unseen `VAL_W2` (`N = 48`):
* `B1_routed` jumped from `B0_v58_blend = 15/48 (31.25%)` to **`22/48 (45.83%)`** (`+7W:0L`, exact one-sided McNemar `p = 0.0078125`) and beat matched-step deranged SFT `placebo_B1 = 13/48 (27.08%)` (`+9W:0L`, `p = 0.00195312`), lifting parity vs zero-tool `Neon (41/48)` from `36.6%` to **`53.7%`** with `2.08%` truncation (`<= 5%`) and `0` paired losses on `HELD_OUT_RETENTION_24` (`15/24` vs `15/24`).
* However, Wave 1c exited as an **honest `HOLD` on `E_ANCHOR_REGRESSION`**: `3/16` (`18.75%`) `v58_anchors_16` drifted across identical `B0_v58_blend` passes (`3/16 -> 2/16`) under `--mamba-ssm-cache-dtype float16 --enable-prefix-caching` without `POST /reset_prefix_cache` between arms, while hard domains were undertrained (`B1_triton`: `12` steps / `0.522` epochs / `0/12`; `B1_nssa`: `16` steps / `0.70` epochs / `2/12`; `B1_pyfix_sys`: `14` steps / `20/24 = 83.3%`).
* **Binding Causal Inheritance Rule (`AGENTS.md §6(5)`):** Because `B1_routed` was `HOLD` (not promoted), stacking Wave 2 directly on top of an unpromoted child would violate multi-generation lineage discipline. **Wave 1d therefore runs `B0_v58_blend -> B1d_routed` on fresh unseen `VAL_W3` (`N = 48`)** to earn a clean, deterministic, zero-regression first `PROMOTE` before Wave 2 stacks `B1d_routed -> B2_routed` on a subsequent unseen pool.

---

## 2. Explicit Target Provenance & Strict Regime Separation (`AGENTS.md §1`)

Wave 1d runs strictly under **`regime = "teacher_bootstrap_distillation"`** (never unqualified "zero-teacher"):

| Field | Frozen Wave 1d Specification |
|---|---|
| **`regime`** | `"teacher_bootstrap_distillation"` |
| **`parent_arm -> cand_arm`** | `B0_v58_blend` (promoted) `->` `B1d_routed` (`B1d_nssa`, `B1d_triton`, `B1d_pyfix_sys`, `B0_v58_blend` frozen fallback) |
| **`bootstrap_teacher`** | `"gemini_neon"` (`teacher_calls = 160` on `DEV_W1` candidate harvest; **`0`** on `B0_v58_blend` ORPO negatives; **`0`** on `DEV_W1_HOLD` & `VAL_W3` evaluation) |
| **`b0_dev_rollouts` reuse** | Reuses Wave 1c's verified `teacher_calls = 0` `B0_v58_blend` `DEV_W1` rollout harvest via `RSI_B0_DEV_ROLLOUTS_JSONL` (`160` rows -> `105` verified ORPO negatives; corpus builder attaches negatives strictly by matching `DEV_W1_TRAIN` `task_id`s, `0%` `DEV_W1_HOLD` overlap), saving `~1,200s` DEV GPU |
| **Replay Mix** | `30%` verified `v58` DEV Noble-Rust replay (`0%` anchor/eval overlap) + `15%` `OOF_36` chat replay |
| **`optimizer_updates`** | `> 0` (logged per specialist job in `trainer_receipt_w1.json`) |
| **`is_rsi_claim_eligible`** | **`false`** (explicitly teacher-bootstrap distillation; causal multi-generation RSI claims remain gated on `AGENTS.md §1` E4 + blind `LOCKBOX_ARENA`) |
| **Rollout Continuation & Peer Driver** | Single-shot deterministic `temperature = 0.0` (`retries = 0`, `sidecar = null`, `tools = none`), evaluated through identical isolated real verifiers (`python3 -I` unit tests, live Spark 2 GB10 CUDA vs eager & `F.scaled_dot_product_attention`, native Rust `rsi-tools noble-gate` / `noble check --fastvc` + `noble-lower`) |
| **Campaign Isolation** | **`0.0`** existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` and **`LOCKBOX_ARENA` (`48` tasks) remain 100% untouched** |

---

## 3. Frozen Pool Discipline (`0%` Overlap, Zero Reuse, `LOCKBOX_ARENA` Sealed)

Every pool has **`0%` scenario, seed, repository, symbol, and normalized-AST overlap** (fail-closed `check-overlap` across `DEV_W1 DEV_W2 VAL_W0 VAL_W1 VAL_W1B VAL_W2 VAL_W3 LOCKBOX_ARENA` in Node 1):

| Pool ID | Size | Wave 1d Role | Status / Overlap Guarantee |
|---|---:|---|---|
| **`DEV_W1_TRAIN`** | **`144` (`36 × 4`)** | Wave 1d specialist training, ORPO negative attachment, and prompt-only router fitting | Deterministic stratified split of `DEV_W1` (`seed = 20270101`, `hold_per_domain = 4`, verified by `dev_hold_gate.py` & Rust `rsi-tools parity-gate dev-hold-split`) |
| **`DEV_W1_HOLD`** | **`16` (`4 × 4`)** | **Mandatory fast-fail pre-VAL gate (`RSI_DEV_HOLD_GATE=1`)** before touching `VAL_W3` | **`0%` overlap vs `DEV_W1_TRAIN`**; never seen by trainer or router |
| `DEV_W2` | `160` | Reserved untouched for Wave 2 (`B1d_routed -> B2_routed`) after Wave 1d `PROMOTE` | `0%` overlap vs `DEV_W1`, `VAL_W0..W3`, `LOCKBOX_ARENA` |
| `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2` | `48` each | Permanently retired prior calibration/validation pools | **NEVER reused for Wave 1d promotion decisions** (`0%` overlap vs `VAL_W3` & `LOCKBOX_ARENA`) |
| **`VAL_W3` (Fresh Unseen Validation Pool)** | **`48` (`12 × 4`)** | **Single-use Wave 1d (`B0_v58_blend -> B1d_routed`) promotion pool** (new cryptographic pool salt, zero LLM authorship; generated & Neon-scored strictly AFTER pre-VAL freeze commit on `origin/main`) | **`0%` overlap vs `DEV_W1`, `DEV_W2`, `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2`, `LOCKBOX_ARENA`, FrontierRSI** |
| **`LOCKBOX_ARENA`** | **`48` (`12 × 4`)** | **Blind single-use final `NEMOTRON_PARITY_CONFIRMED` verdict ONLY (`expected == {}`, 2nd replay refused)** | **100% UNTOUCHED** |
| `HELD_OUT_RETENTION_24` + `v58_anchors_16` | `24 + 16` | Zero-net-regression retention guard (routed honestly through `router_state.json`) | `0%` overlap vs `OOF_36` & all `DEV_*` pools |

---

## 4. Exact Budget-Safe Step Math, Hyperparameters & Honest Controls

### 4.1 Single Spark 2 Load Step Budget (`replay_every_n_steps = 4`, `grad_accum = 2` -> `1.75` pos/step)
All 6 routed `nemotron_moe_full_mamba_shared` specialists (`93` modules across all `52` Nemotron-3.5-Lightning layers, `r = 32`, `lora_alpha = 64.0`, `grad_accum = 2`, `replay_every_n_steps = 4`, `max_seq_len = 4096`, `fail_on_truncate = true`, `kl_beta = 0.03`, `orpo_beta = 0.10`, `orpo_fast_2pass = true`) train in a **single 60 GB BF16 model load on Spark 2**:

| Specialist Slot (Candidate + Matched Placebo) | `DEV_W1_TRAIN` Positives | Frozen Env Knob | Realized Pos Draws (`1.75`/step) | Epochs (vs Wave 1c) | Candidate + Placebo Runtime (Adj / Linear) |
|---|---:|---:|---:|---:|---:|
| `B1d_nssa` + `placebo_B1d_nssa` | `36` `.nssa` | `RSI_STEPS_NSSA=24` | `42` pos draws | **`1.17` epochs** (`1.5×` Wave 1c) | `~1,569s` adj (`1,606s` linear) |
| `B1d_triton` + `placebo_B1d_triton` | `36` Triton | `RSI_STEPS_TRITON=24` | `42` pos draws | **`1.17` epochs** (**`2.0×` Wave 1c**) | `~2,144s` adj (`2,181s` linear) |
| `B1d_pyfix_sys` + `placebo_B1d_pyfix_sys` | `72` Py+Sys | `RSI_STEPS_PYFIX=12` | `21` pos draws | `0.29` epochs (Wave 1c hit `83.3%` at 14 steps) | `~727s` |
| **Fixed Spark 2 Overhead** | — | Single BF16 load + probe/surgery | — | — | `417s` model load + `394s` probe/surgery |
| **Node 6 Total (`<= 6,000s` node timeout)** | `144` | `RSI_TRAIN_SHARDS=1` | `105` pos draws | — | **`~5,251s` adj (`5,325s` linear) <= `6,000s` (`+675s` margin)** |

* **DEV Cumulative Worker-Seconds (`<= 7,200s` Cap):** Nodes 1–5 verification & live smoke (`~210s`, with `B0` `DEV_W1` rollout harvest reused via `RSI_B0_DEV_ROLLOUTS_JSONL`, saving `~1,200s`) + Node 6 training (`~5,325s` linear) = **`~5,535s <= 7,200s` (`+1,665s` margin)**.
* **VAL / EVAL Cumulative Worker-Seconds (`<= 7,200s` Cap):** Node 7 `DEV_HOLD` (`16` tasks × 2 arms in parallel, `~450s`) + Nodes 8–10 parallel 3-Spark `VAL_W3` (`48` tasks + Retention-24 + `v58_anchors_16` across 3 arms + Neon receipt, `~1,800s` wall / `~3,100s` cumulative worker-seconds) = **`~3,550s <= 7,200s` (`+3,650s` margin)**.

### 4.2 Honest Placebo Control Specification (100% Faithful to Code)
Each placebo adapter (`placebo_B1d_nssa`, `placebo_B1d_triton`, `placebo_B1d_pyfix_sys`) is a **matched-step (`24 / 24 / 12`) deranged SFT placebo**:
* `placebo_shuffled = true` with fixed-point-free prompt/target derangement (`verdict_corr = 0.0`, zero prompt assigned its own target).
* **`orpo_active = false`** and **`surgery = null`** (no ORPO term and no post-training Frobenius norm rescaling; candidate specialists use `orpo_lambda = 0.10` + logit-margin probe/surgery while placebo isolates matched-step SFT optimization noise under identical learning rate, rank `r = 32`, target modules, and replay cadence).
* Candidate and placebo both route through the identical prompt-only `router_state.json` (with `candidate` vs `placebo` adapter slot mapping and shared frozen `B0_v58_blend` fallback for `chat_general` / `v58_anchor`).

### 4.3 Exact Frozen Hyperparameters & Deterministic Invariants
All launch parameters are pinned prospectively and match the exact runtime code in `workflows/neon_bootstrap_nemotron_3spark.ncl`, `tools/nemotron-rsi/*`, and `crates/rsi-tools`:
* **Training & Routing Knobs:** `RSI_ROUTED_SPECIALISTS=1`, `RSI_STEPS_NSSA=24`, `RSI_STEPS_TRITON=24`, `RSI_STEPS_PYFIX=12`, `RSI_REPLAY_EVERY_N_STEPS=4`, `RSI_LAST_SIXTH_LR_SCALE=1.0`, `RSI_ENGRAM_NGRAMS=1`, `RSI_ORPO_LAMBDA=0.10`, `RSI_TRAIN_SHARDS=1`, `RSI_B0_DEV_ROLLOUTS_JSONL=<wave_1c_b0_dev_rollouts.jsonl>`.
* **Deterministic vLLM Serving & Reset (Closing Wave 1c's `E_ANCHOR_REGRESSION`):**
  * `RSI_MAMBA_SSM_CACHE_DTYPE=float32` (`--mamba-ssm-cache-dtype float32`) and `RSI_VLLM_PREFIX_CACHE=0` (`--no-enable-prefix-caching`) enforced on both Sparks 1 & 3 (Node 0 rejects and replaces stale containers and fail-fast exits with last 40 log lines if a container exits during startup).
  * **Fail-closed `POST /reset_prefix_cache` asserting `success == true`** (and HTTP 200) on every hot-swap, before every arm in `eval-vllm-lane` / `eval-cuda-lane`, and immediately before `v58_anchors_16`.
  * **Per-Spark exclusive locks (`spark1_vllm` / `spark3_vllm`)** preventing concurrent arm interference across lanes.
* **Shift-Left `DEV_HOLD` Fast-Fail Gate (`RSI_DEV_HOLD_GATE=1`):**
  * `DEV_W1` (`160`) split deterministically into `144` train / `16` hold (`4`/domain, `seed = 20270101`).
  * Right after Node 7 hot-swap — strictly before Nodes 8–10 touch `VAL_W3` — evaluates `B0_v58_blend` (Spark 1) and `B1d_routed` (Spark 3) in parallel on `DEV_W1_HOLD` (`16` tasks), gating via both `dev_hold_gate.py evaluate-gate` and pure-Rust `rsi-tools parity-gate dev-hold-eval`:
    * `RSI_DEV_HOLD_MIN_NET_GAIN=3` (`net_gain >= 3`),
    * `RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES=1` (`hard_domain_cand_passed >= 1` across `nssa` + `triton`),
    * `RSI_DEV_HOLD_MAX_TRUNC_RATE=0.07` (`<= 1/16 = 6.25%` on `DEV_HOLD`; **strict `<= 0.05` remains enforced on `VAL_W3`**).
  * On `FAST_FAIL_NO_LEARNING`: exits `E_DEV_HOLD_FAST_FAIL`, burns **`0` `VAL_W3` tasks**, and routes unconditionally through `Merge(Settled)` Node 16 -> Node 17 (`restore-3spark-custody`).
* **Parallel Eval, Pure-Rust Verification & Iroh CA Memo:**
  * `RSI_PARALLEL_SPARK_EVAL=1`: Node 8 evaluates/memoizes `PARENT_ARM` once on Spark 1, then evaluates `CAND_ARM` (Spark 1) and `PLACEBO_ARM` (Spark 3) concurrently in parallel with fail-closed dual-PID wait.
  * `RSI_USE_RUST_TOOLS=1`: Node 3 runs live `rsi-tools noble-gate smoke`, Node 5 runs 100% fail-closed `rsi-tools domain-router verify` (native `oof_36_chat_replay` support, zero grep workaround) and `rsi-tools parity-gate dev-hold-split`, Node 7 runs `rsi-tools parity-gate dev-hold-eval`, and Node 8 uses `rsi-tools ca-memo` when `RSI_IROH_CA_MEMO=1` (BLAKE3-keyed by `arm + weights_sha + pool_sha + decode_cfg + router_sha + temp=0`).

---

## 5. Binding Stop & Promotion Rules (`AGENTS.md §2 & §6`)

1. **Pre-Train Smoke Gate (`<= 90s` GPU, Node 3):** Positive control `>= 80%`, raw-token truncation `<= 5%`, `rsi-tools noble-gate smoke` `PASS`, and live `r=32` 93-module LoRA forward probe `PASS` on both Sparks 1 & 3.
2. **`DEV_HOLD` Fast-Fail Gate (Node 7):** Abort before touching `VAL_W3` if `net_gain < 3`, `hard_domain_cand_passed < 1`, or `cand_trunc_rate > 0.07` (`> 1/16`).
3. **Paired Statistical Promotion Gate on Fresh `VAL_W3` (`N = 48`, Node 12–13):**
   * Exact one-sided paired McNemar **`p < 0.025` vs `B0_v58_blend`** (`net_gain > 0`), **AND**
   * Exact one-sided paired McNemar **`p < 0.025` vs matched-step deranged SFT `placebo_B1d`** (`net_gain > 0`), **AND**
   * Pooled raw-token truncation **`<= 5%`** (`<= 2/48`) AND per-domain truncation **`<= 1/12`**, **AND**
   * Zero net regression on **`HELD_OUT_RETENTION_24`** (`passed >= parent`, `<= 1/24` paired loss) AND **`v58_anchors_16`** (`passed >= parent`, deterministic `float32` SSM + reset prefix cache), evaluated honestly through `router_state.json`.
4. **Lockbox Gate (`LOCKBOX_ARENA`):** Remains **100% sealed and untouched** unless a promoted candidate achieves `>= 85%` Neon parity on `VAL` and is cleared in a separate pre-lockbox freeze commit; 2nd replay refused fail-closed (`E_LOCKBOX_REPLAY_REFUSED`).
5. **Unconditional Custody (Nodes 16–17):** `Merge(Settled)` unconditionally stops SSH tunnels and restores `vllm_dsv41` across all 3 Sparks on promote, hold, smoke-fail, `DEV_HOLD` fast-fail, or any mid-flight error.

---

## 6. Stage-0 Pre-VAL Freeze Checklist

- [x] Stage-0 blocker & warning fixes aligned across `workflows/neon_bootstrap_nemotron_3spark.ncl` (`VAL_W3` pool & overlap, routed `B0_v58_blend` hot-swap & materialization guards, `DEV_HOLD` `0.07` trunc cap, fail-closed Rust `domain-router verify`, fail-fast Node 0 container exit check, verified `RSI_B0_DEV_ROLLOUTS_JSONL` reuse) and preregistration
- [x] Budget-safe single-load step math verified (`24/24/12` -> `~5,251s` adj / `5,325s` linear `<= 6,000s` Node 6 timeout; DEV total `~5,535s <= 7,200s` cap)
- [x] Honest matched-step deranged SFT placebo specification (`orpo_active=false`, `surgery=null`, `verdict_corr=0.0`) aligned 100% with code
- [x] `lattice import --check`, `lattice lint --strict` (`fatal=0, warnings=0`), `lattice sim --all-branches` (`deadlocked=0, 6/6`), and `workflow_shell_linter.py` (`0` findings) clean
- [ ] Pre-VAL freeze commit pushed to `origin/main` strictly **BEFORE** generating `VAL_W3` / collecting `neon_VAL_W3_v1.jsonl`

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `37/37` + `ep60` `K_0 -> K_1` + `ep62` (`v6`, `8,118` Mantle CA roots) + Vault Note 225 (`HOLD` erratum) + Wave 1 (`HOLD`) + Wave 1b (`HOLD`) + Wave 1c (`wave_1c_routed`, Vault Note 228, `B1_routed 22/48` vs `B0 15/48 [+7W:0L, p=0.0078]` vs `placebo_B1 13/48 [+9W:0L, p=0.00195]`, honest `HOLD` on `E_ANCHOR_REGRESSION`, `LOCKBOX_ARENA` 100% untouched) + **Wave 1d Stage-0 Preregistration Aligned & Freeze-Ready (`neon-bootstrap-wave2-3spark-parallel.md`, `0s` Wave-1d GPU spent)** | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
* `Upstream Friction: OnixResearch/lattice: lattice sim --fail-at false-positive deadlock -> blocked by kiln-fleet iroh-secret.key permission gap on coordinator host`
