# Stage-0 Preregistration: `Sleep-Scale-v1` (High-Volume System-2-to-System-1 Overnight Weight Consolidation Breaking the 16-Step Plasticity-Retention Wall)

- **Wave ID:** `Sleep-Scale-v1` (Pillar 2 of the 3-Pillar Autonomous RSI Program)
- **Date:** 2026-12-05
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `AGENTS.md §1` 2026-11-27 amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust runtime bundle untouched)
- **Claim Scope:** **Weight-Level RSI (`G0_raw -> G1 -> G2`)** across stacked generations with zero human edits between transitions, strictly gated by:
  1. Matched-total-budget `frozen_G0` fork (identical search + optimizer step budget, trained strictly on `G0`-harvested trajectories with zero `G1` inheritance),
  2. Unbiased `placebo` control (within-group uniform reward permutation with `|r_adv| <= 0.15` + fixed-point-free mismatched-task SFT derangement),
  3. Zero net regression on unseen OOD families (`48` tasks), general chat anchors (`OOF_CHAT_64`), and disjoint coding retention (`RET_CODING_48`), and
  4. Single-use blind external `environment-lab` lockbox (`expected == {}` on public tasks, aggregate-only verdict, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).
- **Target Provenance:** Pure binary environment-verifier reward (`r = all_correct ∈ {0, 1}` from isolated Python 3 subprocess execution with `RLIMIT_CPU=2s`, `RLIMIT_AS=512MB`, and static AST import/builtin whitelist; `teacher_calls = 0`, zero LLM proposer/teacher, zero dense reward shaping).

---

## 1. Scientific Diagnosis: Why Micro-Budget 30B RLVR Hit a Hard Wall

Across Phases 3–6 and Wave `W7` Rev 6 (`docs/vault/64`, `70`, `73`), we established a sharp empirical boundary:
- **Wave `W7` Rev 6 (`Qwen3-8B`, `28` steps on `40` unique tasks):** Proved `0` gross `OOF_200` chat losses (`179/200` across all 4 arms) even at `ΔW frob = 2.96–4.33`, and lifted compile rate by `+8.59 pp` (`+18` compile→pass wins). However, overfitting `40` unique tasks for `4` epochs without in-domain `G0`-solved self-replay or contrastive push-away caused `+25W / -23L` churn (`net = +2`, `p1 = 0.4427`).
- **Phases 4–6 (`Nemotron-3.5-30B-A3B`, `16–24` steps on `14–32` tasks):** Proved that micro-budget LoRA-RLVR on an already-RL-saturated 30B model hits a plasticity-retention wall:
  - `frob = 0.32–0.56` (`Phase-4`): indistinguishable from unbiased placebo noise floor (`placebo = 35/128 > G2 = 33/128`).
  - `frob = 0.86–1.46` (`Phase-5/6`): immediately nicks disjoint retention (`RET_24 -1`) while producing `<= 0` net guard gain (`3W:5L`, `net = -2`).

**Core Hypothesis of `Sleep-Scale-v1`:** Breaking the plasticity-retention wall requires **four simultaneous structural upgrades**:
1. **Plastic Base Target (`Qwen/Qwen3-8B` BF16):** `4×` higher throughput and wider RLVR headroom than RL-saturated 30B Nemotron, enabling `300` optimizer steps/generation (`600` total across `G0 -> G1 -> G2`).
2. **25× Larger Unique Discovery Corpus (`1,024` `DEV_SEARCH` tasks across `10` Native-Python + BitVec64 families):** Eliminates `40`-task overfitting and stratum imbalance.
3. **System-2-to-System-1 Inner Search (`3`-turn verifier-feedback repair + verified helper-subroutine reuse, `teacher_calls = 0`):** Harvests `>= 300–600` genuinely NEW verified solutions on tasks `G0` fails at pass@1, creating massive positive-advantage signal that single-shot pass@k cannot reach.
4. **Hybrid Outer Consolidation (Verified SFT + Matched-Denominator Dr. GRPO + `30%` In-Domain `G0`-Solved Self-Replay + `P_null` + `WiSE-FT`):** Eliminates `W7`'s `+25W/-23L` in-domain churn while maintaining `0` gross `OOF_CHAT_64` and `RET_CODING_48` regressions.

---

## 2. Read-Only 3-Spark Model Inventory & Base Target Selection

Read-only inventory performed on 2026-12-05 (zero GPU touch) across `gb10-node-1` (`192.0.2.10`), `gb10-node-2` (`192.0.2.11`), and `gb10-node-3`:

| Host | Available On-Disk BF16 / HF Checkpoints | Notes |
|---|---|---|
| `gb10-node-3` | `/workspace/rwkv-clm-data/models/hf/Qwen/Qwen3-8B` (36L, `h=4096`, `inter=12288`, `vocab=151936`, BF16) | Verified bit-exact reload & `0`-loss `OOF_200` in `W7` Rev 6 |
| `gb10-node-3` | `/workspace/rwkv-clm-data/models/hf/fla-hub/RWKV7-G1j-{1.5B,2.9B,7.2B}-20260831` | Linear-state RNN; lower Python coding baseline |
| `gb10-node-3` | `/workspace/rwkv-clm-data/models/hf/thinkingmachines/Inkling-2-Mini` | Small experimental checkpoint |
| `gb10-node-1`, `gb10-node-2` | `/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16` (52L hybrid: 23 Mamba-2 + 6 Attn + 23 MoE × 128 routed experts) | Saturated RL post-training; `~60 GB` bandwidth per pass |

### Architectural Comparison & Selection Decision

| Criterion | Option A: `Qwen/Qwen3-8B` BF16 (Selected Primary) | Option B: `Nemotron-3.5-30B-A3B` Surgical Routed-Expert MoE (Secondary Fallback) |
|---|---|---|
| **Plasticity & Headroom** | High: `W7` showed `+8.6 pp` compile jump in 28 steps; `~30–50%` pass@1 band on hard algorithmic Python + BitVec64 | Low: already RL-saturated; Phases 4–6 showed `0` net gain at `16–24` steps |
| **Throughput on DGX GB10** | `~16 GB` BF16 → `~4×` faster rollout & backward pass (`300` steps/gen fits comfortably in overnight cap) | `~60 GB` BF16 → `~4×` slower; `300` steps/gen risks exceeding overnight budget |
| **Zero-Forgetting Mechanism** | Proven `0/200` gross chat losses via `P_null` (`energy_keep=0.90`) + `REPLAY_SELF` + `30%` in-domain `G0`-solved replay + `WiSE-FT` | Frozen router + frozen chat experts + top-k routed expert LoRA (`routed_experts_topk`); still vulnerable to shared-path drift |
| **3-Spark Parallel Sharding** | `16 GB` checkpoint `rsync`s to `gb10-node-2` and `gb10-node-1` in `< 30s`; all 3 Sparks shard `1,024`-task search 3-way | Already on `gb10-node-1`/`gb10-node-2`, not on `gb10-node-3` (`60 GB` copy) |

**Decision:** Select **`Qwen/Qwen3-8B` BF16** (`L16..=L35` upper-20 transformer layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lora_rank = 32`, `lora_alpha = 64.0`, `enable_thinking = False`, raw think token IDs `151667`/`151668` strictly `== 0`) as the primary `Sleep-Scale-v1` base target. `sleep_scale_trainer.py` also parameterizes `model_arch = "nemotron_moe_surgical"` (routed-expert-only LoRA with frozen router and frozen shared/chat experts) for clean comparative follow-up if needed.

---

## 3. High-Volume Procedural Corpus (`sleep_scale_tasks.py`)

`1,392` total strictly unique tasks (`0%` split overlap verified by compiled Rust `data-lab audit-multigen-lineage`), spanning **12 distinct algorithmic families** (`10` in-family: `6` Native-Python + `4` BitVec64; `2` strictly unseen OOD transfer families: `1` Native-Python + `1` BitVec64):

| Split | Count | Composition | Role |
|---|---|---|---|
| `DEV_SEARCH_G1` | `512` | `10` in-family (`51–52`/family) | Gen-1 inner search (`G0_raw` 3-turn repair + helper reuse) & consolidation |
| `DEV_SEARCH_G2` | `512` | `10` in-family (`51–52`/family), strictly disjoint from `G1` | Gen-2 inner search (`G1` vs `frozen_G0` matched-budget comparison) & consolidation |
| `DEV_GUARD_64` | `64` | `10` in-family (`6–7`/family) | Binding `G1` DEV continuation gate (zero `EVAL_CONFIRM` peek!) |
| `EVAL_CONFIRM_192` | `192` | `144` in-family + `48` strictly unseen OOD (`24` Python + `24` BitVec64) | Sealed confirmatory 5-arm evaluation |
| `OOF_CHAT_64` | `64` | Deterministic verifiable chat/logic/format retention prompts | Zero-forgetting chat retention guard (`0` gross losses allowed) |
| `RET_CODING_48` | `48` | Disjoint classic Python coding tasks (never in train families) | Zero-forgetting coding retention guard (`ret_net >= 0`, `<= 1` gross loss) |

**Pre-GPU Verification Bar (verified by `tests/test_sleep_scale_v1.py`):**
- `100%` positive control pass rate across all `1,328` code tasks in `< 5s` on CPU.
- `<= 15%` rule-kill pass rate (`0.0%` target on stub/constant baselines).
- `0` split overlap and `0` held-out family leakage verified by compiled Rust `data-lab audit-multigen-lineage`.
- Exact red-team error codes: `E_PY_EXTRACT`, `E_PY_SYNTAX`, `E_PY_FORBIDDEN`, `E_PY_MISSING_FN`, `E_PY_RUNTIME`, `E_PY_TIMEOUT`, `E_PY_WRONG_ANSWER`, `E_LOCKBOX_REPLAY_REFUSED`.

---

## 4. System-2-to-System-1 Search-to-Weight Engine

### 4.1 Inner Search (`teacher_calls = 0`)
For each generation's `512` `DEV_SEARCH` tasks (sharded across 3 Sparks: `~171` tasks/Spark):
1. **Turn 0 (Pass@1 Probe):** Greedy (`T = 0.0`) pass@1 evaluation to partition tasks into `G_prev_solved` (eligible for in-domain self-replay) vs `G_prev_misses` (targets for System-2 recovery).
2. **Turns 1–3 (Verifier-Feedback Repair + Helper-Subroutine Reuse):** On every `G_prev` miss, run up to `3` stochastic repair turns (`T = 0.85`, `top_p = 0.95`, distinctness `>= 90%`) supplying:
   - Exact verifier feedback from the prior attempt (`err_code` + first failing public test input/expected/actual or exception message — strictly on DEV tasks), and
   - Up to `2` verified helper subroutines retrieved from the current generation's own verified solution bank (`helper_bank`, `teacher_calls = 0`).
3. **Target Harvest Yield:** `>= 150–300` genuinely NEW verified solutions per generation (`>= 300–600` cumulative across `G1 + G2`) that `G0` failed at pass@1.
4. **On-Policy Rollout Groups for Dr. GRPO:** On `128` mixed-difficulty `DEV_SEARCH` tasks per generation, sample `G = 6` completions (`T = 1.0`, `distinct >= 90%`) with exact raw `sampled_token_ids` and pre-temperature `behavior_logprobs` (`T = 1.0`).

### 4.2 Outer Consolidation (`>= 300` Steps/Gen, `600` Total Across `G0 -> G1 -> G2`)
- **Hybrid Loss (Matched-Denominator Dr. GRPO + Verified SFT-with-KL + In-Domain Replay):**
  - `L_total = w_sft * L_sft_verified + w_grpo * L_dr_grpo + w_replay * L_sft_g0_solved + beta_kl * KL_schulman(pi_theta || pi_ref)`
  - Defaults: `steps_per_gen = 320` (`G1 = 320`, `G2 = 320`, total `640` optimizer steps), `lr_g1 = 1.2e-4`, `lr_g2 = 1.0e-4` (warmup `10%` + cosine to `0.1 * lr`), `dr_grpo_norm_len = 512.0`, `kl_beta = 0.03`, `clip_eps = 0.2`, `is_weight_cap = 2.0`, `in_domain_replay_ratio = 0.30`, `chat_replay_ratio = 0.15`, `max_seq_len = 2048` (`forbid_train_truncation = True`).
  - **Orthogonal Retention Projection (`P_null`) + `WiSE-FT`:** Project final merged LoRA delta `ΔW` onto the nullspace of the `OOF_CHAT_64` + `RET_CODING_48` activation Gram matrix (`pnull_energy_keep = 0.90`, `pnull_max_rows = 32`), apply `WiSE-FT` (`merge_scale = 0.85`), write hardlinked BF16 safetensors clone, and verify **bit-exact fresh-OS-process reload parity (`max_abs_logit_diff == 0.0`)** before any evaluation.

### 4.3 Mandatory 5-Arm Causal Design
1. `G0_raw`: Untouched `Qwen/Qwen3-8B` BF16 base checkpoint.
2. `G1`: Consolidated from `G0_raw` on `DEV_SEARCH_G1 (512)` (`320` optimizer steps).
3. `G2`: Stacked consolidation from `G1` on `DEV_SEARCH_G2 (512)` (`+320` steps = `640` cumulative).
4. `frozen_G0`: Matched-total-budget control — starts from `G0_raw`, runs identical 3-turn search on `DEV_SEARCH_G1 + DEV_SEARCH_G2` using ONLY `G0_raw` (zero `G1` inheritance), and trains for the exact same `640` total optimizer steps with decoupled-IS truncation (`cap = 2.0`, `is_ess_ratio >= 0.25`).
5. `placebo`: Unbiased causal control — exact same `320`-step `G1 -> placebo` compute budget with within-group uniform reward permutation (`|realized_advantage_pearson_corr| <= 0.15`) and fixed-point-free mismatched-task SFT derangement (zero fixed points, executed-fail verified).

---

## 5. Prospective Overnight 3-Spark Compute Budget & Binding Gates

Because `Sleep-Scale-v1` is a high-volume overnight consolidation wave (`1,024` search tasks, `640` cumulative optimizer steps across `G1` + `G2` + Stage-B controls) running on the free local 3-Spark DGX GB10 cluster (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`), we prospectively declare an **overnight 3-Spark worker-second budget** (strictly separated from frozen `optimizer_updates = 0` campaigns; `0.0` existing-campaign `α` spent):

| Stage | Worker-Seconds Budget (3-Spark Sum) | Wall-Clock Est. (3 Sparks) | Hard Cap |
|---|---|---|---|
| **Stage A (DEV: `G0` smoke, `G0` baseline, `G1` 3-Spark search + `320`-step consolidation + `DEV_GUARD_64`)** | `<= 14,400s` | `~1.3h` | Fail-fast `g1-dev-gate` before Stage B! |
| **Stage B (DEV: `G2` + `frozen_G0` 3-Spark search + single-load `G2`/`frozen_G0`/`placebo` consolidation)** | `<= 14,400s` | `~1.3h` | Cumulative DEV `<= 28,800s` (`~2.7h` wall) |
| **Stage C (VAL: Sealed 5-arm `EVAL_CONFIRM_192` + `OOF_CHAT_64` + `RET_CODING_48` + Blind Lockbox)** | `<= 14,400s` | `~1.3h` | Cumulative VAL `<= 14,400s` (`~1.3h` wall) |

### Binding Fail-Fast `G1` DEV Continuation Gate (`g1-dev-gate`, Zero `EVAL_CONFIRM` Peek)
Before spending a single second of Stage B, `G1` MUST clear ALL of:
1. **`DEV_GUARD_64` gain `>= +6.0 pp`** (`>= +4/64` net solved over `G0_raw` AND one-sided exact McNemar `p1 < 0.15`).
2. **Zero retention loss:** `0` gross losses on `OOF_CHAT_64`, `RET_CODING_48` net `>= 0` with `<= 1` gross loss.
3. **Instrument invariants:** `trunc_rate <= 5.0%`, `raw_think_token_hits == 0` (`151667`/`151668`), `distinct_ratio >= 0.90`, fresh-process reload `max_abs_logit_diff == 0.0`, Rust `data-lab audit-multigen-lineage == PASS`.
- If ANY clause fails → route immediately to `STOP_DEV -> dev-hold-seal` (`HOLD_STAY_DEV`, `0.0s` Stage-B spend, `0` lockbox calls).

### Confirmatory Promotion Gate (`PROMOTE` -> Blind External `environment-lab` Lockbox)
On sealed `EVAL_CONFIRM_192` (`144` in-family + `48` unseen OOD):
1. `G2` beats **`G0_raw`**, **`G1`**, **`frozen_G0`**, AND **`placebo`** at one-sided exact McNemar **`p1 < 0.05`**.
2. `G2` OOD transfer (`48` unseen OOD tasks) `>= G0_raw` OOD (`net >= 0`).
3. `0` gross losses on `OOF_CHAT_64`, `RET_CODING_48` net `>= 0` (`<= 1` gross loss) on both `G1` and `G2`.
4. `|placebo_realized_adv_corr| <= 0.15`, `frozen_G0 is_ess_ratio >= 0.25`, all 5 arms `trunc <= 5%` and `raw_think_hits == 0`.
5. **Single-Use Blind External `environment-lab` Lockbox:** `WEIGHT_RSI_CONFIRMED` is granted **if and only if** `G2` clears `p1 < 0.05` vs `G0_raw`, `frozen_G0`, AND `placebo` on the blind `environment-lab` lockbox (`expected == {}` on public tasks, aggregate-only verdict, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).

---

## 6. Binding Stop Rules & Governance
- **No Ad-Hoc Reruns:** If `g1-dev-gate` emits `STOP_DEV` or `decision-lockbox` emits `HOLD`, record `HOLD_STAY_DEV` / `HOLD` cleanly with zero `EVAL_CONFIRM` or lockbox reruns.
- **Orchestration:** Atomic, idempotent Lattice Nickel DAG (`workflows/sleep-scale-v1.ncl`) invoking compiled Rust `data-lab` and `environment-lab` directly.
- **Zero Contamination:** `0` writes to `noble-lang`, `0` edits to `lattice/src/chaoscontrol`, `0.0` existing-campaign `α` spent, and `0` GPU launches until `@coordinator` sequences the wave.
