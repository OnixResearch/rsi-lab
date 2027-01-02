# Stage-0 Preregistration Amendment: Routed Full-Depth Nemotron Specialists + Verifier-Feedback ORPO (`neon-bootstrap-routed-specialists-v2`)

* **Status:** `STAGE-0 AUDITED & CLEARED FOR LIVE 3-SPARK LAUNCH (0 Blockers, 0 Warnings; Pre-VAL Freeze)`
* **Date:** 2027-01-01
* **Parent Preregistration:** `docs/prereg/neon-bootstrap-nemotron-parity-v1.md` (`170cfce5`)
* **Prior Evidence Driving Amendment:** Wave 1 (`wave_1_v11`, Vault Note 226) and Wave 1b (`wave_1b_v3_eval2`, Vault Note 227) both returned honest `HOLD` on `VAL_W1` and `VAL_W1B`:
  * Blackwell `sm_121` Triton sandbox was proven live (`40/40` `DEV_W1`, `5/12` `VAL_W1B` Neon; `0.0%` truncation across all 4 arms).
  * However, training ONE shared `36`-module (`6.79 MB = 0.011%` of 30B weights) upper-layer attention/shared-expert LoRA across 6 disparate tasks for `68` steps (`~25` positive draws/domain, `orpo_lambda = 0.0`) tied its own deranged placebo (`16/48` vs `16/48`, `p = 0.50` vs `B0 15/48`), scored `0/12` on latest-Noble `.nssa` and `0/12` on Blackwell Triton, and eroded `v58_anchors_16` (`3/16 -> 0/16`).
* **Strict Two-Regime Separation (`AGENTS.md §1`):**
  * **Wave 1c (`B0_v58_blend -> B1_routed`):** Explicitly `regime = "teacher_bootstrap_distillation"` (`bootstrap_teacher = "gemini_neon"`, `teacher_calls = 160` on `DEV_W1`, `0` on `B0` negative rollouts, `0` on all evaluations; `is_rsi_claim_eligible = false`). `repair_diff_distill.py`'s `E_TEACHER_CALLS_FORBIDDEN` guard for `sleep_consolidation` remains 100% untouched.
  * **Campaign Isolation:** `0.0` existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` 100% untouched.
  * **Zero Pool Reuse (`AGENTS.md §3`):** `VAL_W1` and `VAL_W1B` are permanently retired. Wave 1c evaluates strictly on the never-previously-used **`VAL_W2` (`N = 48`, `12 × 4` domains, `0%` overlap against all 6 other pools & FrontierRSI repos)**. **`LOCKBOX_ARENA` remains 100% untouched and sealed.**

---

## 1. Architectural Upgrades (3 Targeted Mechanistic Changes)

### 1.1 Expanded Full-Depth LoRA Capacity (`nemotron_moe_full_mamba_shared`, `r = 32`, `lora_alpha = 64.0`)
Verified directly against `Nemotron-3.5-Lightning-30B-A3B-BF16` (`52` layers) and `vllm/vllm-openai:v0.27.1`'s `NemotronHForCausalLM` / `MambaMixer2` unpacked linear classes:
* **All 6 Attention layers** `[5, 12, 19, 26, 33, 42]`: `mixer.{q_proj, k_proj, v_proj, o_proj}` (`24` modules; vLLM `QKVParallelLinear` + `RowParallelLinear`).
* **All 23 Shared-Expert MLP layers** `[1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]`: `mixer.shared_experts.{up_proj, down_proj}` (`46` modules; vLLM `ColumnParallelLinear` + `RowParallelLinear`).
* **All 23 Mamba-2 layers** `[0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]`: unpacked `mixer.out_proj` (`23` modules; vLLM `RowParallelLinear`; custom-packed `in_proj` intentionally excluded).
* **Total:** `93` target modules across all `52` layers at `r = 32`, `lora_alpha = 64.0` (`~19.5M` trainable parameters = `~39 MB` BF16 per specialist — **`5.8×` Wave 1b's capacity**).
* **Serving (`Node 0`):** Sparks 1 & 3 vLLM launch with `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 32`, serving all `7` adapters simultaneously (`B0_v58_blend` at `r=16` + `3` candidate specialists at `r=32` + `3` placebo specialists at `r=32`).

### 1.2 Prompt-Only DEV-Fitted TF-IDF `DomainSpecialistRouter` (Zero Oracle Metadata, Zero Anchor Erosion)
* **Strict No-Oracle Rule:** `tools/nemotron-rsi/domain_specialist_router.py` inspects **ONLY raw `prompt: str` text** (never `task["domain"]`, never suite names, never eval pool metadata) AND explicitly strips any leading `Task ID:` / `Domain:` header lines before tokenization so routing generalizes strictly on problem/language/code vocabulary. All 6 DEV domain classes must be present (`E_ROUTER_MISSING_CLASSES`).
* **DEV-Only Fitting & Pre-Eval Freeze:** Fitted strictly on `DEV_W1` (`160` prompts across 4 domains) + `v58` DEV Noble-Rust (`49` prompts, `0%` overlap with `v58_anchors_16`) + `OOF_36` chat (`36` prompts, `0%` overlap with `HELD_OUT_RETENTION_24`), serialized with SHA-256 digest to `router_state.json` BEFORE any `VAL_W2` evaluation begins. Fail-closed requires `>= 98%` 5-fold DEV cross-validation accuracy.
* **Symmetric Routing Table (Identical `router_state.json` for Candidate & Placebo):**
  * `latest_noble_nssa_kernels` centroid → `B1_nssa` (placebo: `placebo_B1_nssa`)
  * `triton_blackwell_kernels` centroid → `B1_triton` (placebo: `placebo_B1_triton`)
  * `multifile_python_bugfix` & `systems_and_meta_policy` centroids → `B1_pyfix_sys` (placebo: `placebo_B1_pyfix_sys`)
  * `v58_dev_noble_replay` & `oof_36_chat_replay` centroids → **frozen `B0_v58_blend`** (both candidate & placebo!)
* **Honest Retention Routing:** Both `HELD_OUT_RETENTION_24` and `v58_anchors_16` are routed through the **exact same `router_state.json`** (never hardcoded to `B0_v58_blend`), so any misrouting into a specialist is honestly measured and gated.

### 1.3 Verifier-Feedback ORPO From Live `B0_v58_blend` `DEV_W1` Failures
* Before Node 6 training, Node 5 runs `B0_v58_blend` single-shot on `DEV_W1` (`teacher_calls = 0`, fail-closed `E_HARVEST_NON_DEV_FORBIDDEN` on any non-`DEV_` pool) and verifies every rollout through the exact real verifiers.
* Every `DEV_W1` task where `B0_v58_blend` failed attaches its failed raw completion as `"orpo_rejected"` on the corresponding verified Neon `DEV_W1` training row, activating `orpo_lambda = 0.10`, `orpo_beta = 0.10`, `orpo_fast_2pass = true`, and `weight_surgery_sweep = true` (`task_pair_count > 0`) inside `routed_skill_trainer.py`.

---

## 2. Single-Load Spark 2 Training Schedule & Compute Cap (`<= 7,200s` DEV / `<= 7,200s` EVAL)

Calibrated directly from Wave 1b's empirical Spark 2 GB10 trainer receipt (`wave_1b_v3_eval2`: `load_secs = 399.1s`, `28.1s/step` at `grad_accum = 2`, `~2.3s` per unshared `ref_cache` forward pass). All 6 specialist jobs (3 candidate + 3 matched-budget fixed-point-free placebo controls, initialized cleanly from base Nemotron, `use_chat_template = true`, per-row `system_prompt`, `grad_accum = 2`, `replay_every_n_steps = 4`, `max_seq_len = 4096`, `fail_on_truncate = true`, `kl_beta = 0.03`, `learning_rate = 2.0e-4`, `probe_batch_size = 4`, `probe_max_pairs = 4`, non-truncated `DEV_`-only `B0` negatives `0 < completion_tokens <= 1280` & `<= 5,000` chars for ORPO) run in ONE 60 GB BF16 model load on Spark 2:

| Specialist Pair (Candidate + Matched Placebo) | DEV Positives | `OOF_36` Replay | `max_steps` | Realized Positive Draws (Epochs) | Projected Pair Time (incl. ORPO + `ref_cache` + Batched Surgery) |
|---|---:|---:|---:|---:|---:|
| `B1_nssa` + `placebo_B1_nssa` | `40` `.nssa` | `6` | `16` | `28` (`0.70` ep) | `~1,340s` |
| `B1_triton` + `placebo_B1_triton` | `40` Triton | `6` | `12` | `21` (`0.53` ep) | `~1,620s` |
| `B1_pyfix_sys` + `placebo_B1_pyfix_sys` | `80` Py+Sys | `12` | `14` | `25` (`0.31` ep) | `~1,320s` |
| **Total Single-Load Spark 2 (`6` jobs + `400s` load)** | **`160`** | **`24`** | **`84` total (`~112` ORPO step-eq)** | **`87.5%` single-domain focus** | **`~4,680s` (`<= 6,000s` Node 6, `>1,300s` margin)** |

* **DEV Cumulative Cap:** Node 5 `B0` `DEV_W1` negative harvest incl. Spark 2 CUDA verification (`~600s`) + DEV verify (`~230s`) + Node 6 Spark 2 single-load train (`~4,680s`) = **`~5,510s <= 7,200s`** (`>1,650s` margin).
* **EVAL Cumulative Cap:** Unseen `VAL_W2` (`N=48`) + `HELD_OUT_RETENTION_24` + `v58_anchors_16` across `B0_v58_blend`, `B1_routed`, `placebo_B1_routed`, and zero-tool Neon = `~2,600s <= 7,200s`.

---

## 3. Binding Promotion & Stop Rules (`VAL_W2`, `N = 48`, Zero Reuse)

1. **Pre-Train Live Smoke (`g0-live-smoke-gate`):** `>= 80%` positive controls (`8/8`), `0%` raw-token truncation (`<= 5%`), live vLLM + Spark 2 CUDA + `noble` `e0cfe24d` verified, AND live vLLM hot-load + forward-pass verification of `r=32` `out_proj`-inclusive LoRA support on **both** Spark 1 (`nemotron-parent`) and Spark 3 (`nemotron-peer`, with Node 0 rejecting stale `rank=16` containers).
2. **Statistical Promotion Gate (`B1_routed` on unseen `VAL_W2`):**
   * Exact one-sided paired McNemar `p < 0.025` vs `B0_v58_blend` (`net_gain > 0`), **AND**
   * Exact one-sided paired McNemar `p < 0.025` vs matched-budget `placebo_B1_routed` (`net_gain > 0`), **AND**
   * Pooled raw-token truncation `<= 5%` (`<= 2/48`) AND every domain `<= 1/12`, **AND**
   * Zero net regression on `HELD_OUT_RETENTION_24` (`passed >= B0`, `<= 1/24` paired loss) AND `v58_anchors_16` (`passed >= B0`), evaluated strictly through `router_state.json`.
3. **Failure Custody:** Unconditional `Merge(Settled)` restores `vllm_dsv41` on all 3 Sparks.

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` `37/37` + `ep60` `K_0 -> K_1` + `ep62` (`v6`, `8,118` Mantle CA roots) + Vault Note 225 (`HOLD`) + Latest Noble `e0cfe24d` + Wave 1 (`HOLD`) + Wave 1b (`3f3fc1bb`, `HOLD`, Vault Note 227 in Mneme `c8b2e036…`) + **Wave 1c Routed Specialists Preregistration Draft** | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
* `Upstream Friction: OnixResearch/lattice: lattice sim --fail-at false-positive deadlock on multi-hop upstream failure inside Merge(All) branches (src/shift_left/sim.rs maps failure-cancelled downstream nodes to SimToken::Skipped instead of propagating SimToken::Failed; verified live lattice run executes restore-3spark-custody cleanly on r1-lane-spark2-opt failure) -> blocked from claiming OnixResearch/lattice by kiln-fleet iroh-secret.key permission gap on coordinator host; kiln-fleet CLI on coordinator host: cannot read iroh-secret.key (Permission denied) -> local host permission gap; OnixOS/Mantle on coordinator host: fish login shell resolves ssh via Mantle shim hitting MANTLE_INTERNAL_ERROR ambiguous runnable binary for package 'openssh' during ssh -J ProxyCommand (mitigated at runtime via SHELL=/run/current-system/sw/bin/bash) -> host-level Mantle shim issue`
