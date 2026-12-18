# Stage-0 Preregistration (v2 — Post-Adversarial Review): `Nemotron-RoutedSkill-RSI-v1`

- **Date:** 2026-12-06
- **Regime:** Default-off `regime = "sleep_consolidation"` (`--enable-experiment`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched).
- **Orchestration:** Committed Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v1.ncl` (atomic resumable per-stage nodes, single-source-of-truth budget ledger).
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`gb10-node-1:8101` parent `G0_raw`, `gb10-node-2:8102` multi-LoRA fork server + single-load trainer).
- **Target Provenance & Claims Scope:**
  - **Provenance:** `teacher_calls = 0`, pure binary Python execution verifier (`all_correct ∈ {0, 1}`, isolated `RLIMIT_CPU=2s` subprocess + AST safety whitelist) over self-generated multi-turn repair trajectories (`max_repair_turns = 2`). Zero LLM teachers, zero human edits between generations.
  - **Explicit Scope:** **Routed Weight-Adapter Bank RSI (`SkillBank_k = (Router_k, {Adapter_m^(k)})`)** — weight-level improvement via isolated per-cluster PEFT LoRA adapters loaded dynamically by `vLLM --enable-lora` (`NemotronHForCausalLM` natively inherits `SupportsLoRA = True` in `vllm/vllm-openai:v0.27.1`), evaluated **strictly zero-shot single-turn with ZERO retrieved helpers in any evaluation prompt**.
  - **Motivation (`docs/vault/78`):** In `Sleep-Scale-v1`, two families gained cleanly (`ss_bv64_bitpack_merge_lanes: +2/-0`; `ss_py_parity_shortest_path: +2/-0`), while cross-family interference inside shared upper MoE weights caused `-7` losses on 4 other families (`5W:7L`, net `-2`), and `120` steps on `32` samples drove SFT loss to `0.049` (memorization). Isolating each discovered skill cluster into its own `~6.7 MB` dense `nn.Linear` PEFT adapter (`100%` token activation vs `3%`-hit sparse routed experts), gating each cluster on strictly disjoint DEV slices, and routing non-matching prompts (`cos < τ`) to `base_model` (`ΔW = 0`) eliminates cross-family interference and chat forgetting without `60 GB` disk clones.

---

## 1. Evolving Persistent Artifact (`SkillBank_k`) & Zero-Leakage Unsupervised Router

Between generations `G0 → G1 → G2`, the ONLY mutated persistent artifact is `SkillBank_k` (`skillbank_manifest.json`, SHA-256 hashed and reloaded in a fresh vLLM OS process):

1. **Zero-Label Unsupervised Skill Router (`router.json`):**
   - **Strict Anti-Cheat & Universal Canonicalization Invariant:** At inference time across ALL splits (`DEV_CLUSTER_GATE_*`, `DEV_GUARD_64`, `EVAL_CONFIRM_160`, `OOF_CHAT_64`, `RET_CODING_48`, `environment-lab` lockbox), `Router_k` receives **ONLY the raw user prompt string** — NEVER `task.family`, `task.task_id`, or lookup tables.
   - Before computing L2-normalized TF-IDF (unigram + bigram) vectors, the shared normalizer **universally strips ALL prompt-wrapper boilerplate** (`Task ID:.*`, `Function signature:.*`, `Specification:`, `Public examples:.*`, `Emit ONLY.*`, markdown fences) AND **canonicalizes ALL function identifiers** (`def <ident>(` → `def fn(`, `Example \d+: <ident>(` → `Example: fn(`). Unit-tested for zero identifier leakage across `ss_*`, `ret_*`, and `environment-lab` `def solve(...)` prompts.
   - **Cluster Fitting (`K = 4`) & `Router_1 → Router_2` Alignment:**
     - `Router_1` fits deterministic spherical k-means (`K = 4`, fixed seed) strictly on normalized `DEV_SEARCH_G1` specifications.
     - `Router_2` **warm-starts centroids from `Router_1`** on `DEV_SEARCH_G1 ∪ DEV_SEARCH_G2` and applies deterministic **Hungarian bipartite matching** (`π(m_2) → m_1`) maximizing centroid cosine similarity (`fail-closed` `E_CLUSTER_ALIGNMENT_DRIFT` if mean matched cosine `< 0.85`). Clusters rejected (`ΔW = 0`) in `G1` initialize fresh from `G0_raw` (`lora_B = 0`) in `G2`; admitted `G1` clusters initialize directly from `SkillBank_1`'s matched adapter weights.
   - **Leak-Free OOD Abstention Threshold (`τ`):**
     - **ZERO touch of `OOF_CHAT_64` or `RET_CODING_48`!** `τ` is calibrated strictly on a **disjoint `DEV_OOD_CAL` split** (`48` tasks = `32` disjoint general chat/logic prompts + `16` disjoint classic utility coding prompts, verified `0%` overlap with `OOF_CHAT_64` and `RET_CODING_48` by Rust `data-lab`).
     - Stable quantile midpoint rule: `τ = clamp(0.5 * (p95(max_cos(DEV_OOD_CAL)) + p05(max_cos(DEV_SEARCH_G1))), 0.18, 0.50)`.
     - Any prompt with `max_m cos(x, c_m) < τ` routes to untouched `base_model` (`ΔW = 0`).
   - **Mandatory Non-Vacuous Routing Gates (Preventing Silent Abstention Collapse):**
     - `>= 85%` of `DEV_GUARD_64` and `IN_FAMILY_128` must route to an adapter (`cos >= τ`), else `VOID_ROUTER_COLLAPSE`.
     - Before freeze, verify on the held-out **DEV-OOD Algorithmic Proxy (`24` tasks from `ss_bv64_hamming_clique_dp` + `ss_py_sliding_subarray_mod`)** that stripped-spec cosine routing achieves `>= 50%` non-vacuous routing to nearest algorithmic clusters (preventing silent `100%` abstention on unseen `environment-lab` `python-algo` families) AND `<= 10%` false routing on `DEV_OOD_CAL` chat prompts!

2. **Locked `NemotronHForCausalLM` PEFT LoRA Target Modules & Training Parity:**
   - **Exact Non-Conditional Target Modules** (verified in `vllm/model_executor/models/nemotron_h.py`: `QKVParallelLinear` / `ColumnParallelLinear` / `RowParallelLinear` under `SupportsLoRA`):
     - Upper layers `>= 26` ONLY: attention layers `[26, 33, 42]` (`mixer.q_proj`, `mixer.k_proj`, `mixer.v_proj`, `mixer.o_proj`) + all `12` upper MoE layers `[27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]` (`mixer.shared_experts.up_proj`, `mixer.shared_experts.down_proj`).
     - Rank `r = 16`, `lora_alpha = 32.0`, `lora_dropout = 0.0` → **`~3.36M` active-every-token params (`~6.7 MB` BF16 `adapter_model.safetensors` per cluster)**, served simultaneously via `vllm serve --enable-lora --max-loras 12 --max-lora-rank 16 --gpu-memory-utilization 0.72` on `gb10-node-2:8102`.
   - **Exact Training Hyperparameters & Overfitting Guard:**
     - Objective: pure verified SFT + KL penalty (`kl_beta = 0.05` anchored strictly to **`G0_raw`** for ALL arms including `G2` and `frozen_G0`, ensuring exact drift parity!), `batch_size = 1`, `grad_accum = 2` (`2` samples/step), cosine LR (`lr = 1.5e-4`, `10%` warmup, `min_lr = 1.5e-5`), `50%` verified recovered misses + `50%` in-cluster self-solved replay.
     - **Step Budget & Anti-Memorization Cap:** `G1 = 20` steps/cluster (`<= 2.0` epochs; `min_recovered_misses_per_cluster = 4`, else cluster stays `ΔW = 0`), `G2 = 16` steps/cluster (stacked on `SkillBank_1` → **`36` cumulative steps/cluster**), `frozen_G0 = 36` steps/cluster from scratch on combined `G0` `G1+G2` harvests (exact matched total search + gradient budget, `0` handicap!), `placebo_shuffled = 16` steps/cluster initialized from `SkillBank_1` trained on permuted/wrong-task solutions (`abs(verdict_corr) <= 0.10`).
   - **Disjoint Per-Cluster DEV Admission Gates:**
     - `G1` gates each candidate cluster `m` strictly on **`DEV_CLUSTER_GATE_G1`** (`32` tasks = `8`/family; requires `>= 4` routed tasks in cluster `m`, admits iff `net >= 0`).
     - `G2` and `frozen_G0` gate strictly on disjoint **`DEV_CLUSTER_GATE_G2`** (`32` tasks = `8`/family — **ZERO reuse of `G1`'s gating split!**).
     - **`placebo_shuffled` bypasses cluster-gate rejection** and inherits `G2`'s exact admitted-cluster mask so actual non-zero shuffled LoRA weights (`ΔW != 0`) are evaluated (never collapsing to `G0_raw`!).

---

## 2. Corpus, Disjoint Splits & Tier-1 / Tier-2 Composition

All splits have `0%` overlap audited by compiled Rust `data-lab audit-multigen-lineage --require-teacher-calls` (`0` leaks, `0` within-gen duplicates, `0` teacher calls):

- **4 Focused Core Algorithmic Families** (`>= 4` distinct families per `AGENTS.md §7.3`, all empirically verified `0.00` truncation on `Nemotron-3.5-30B-A3B` in pre-freeze DEV smoke — swapping out `affine_gf2_step` & `budgeted_dag_paths` which tripped `25%` `VOID_HARNESS_DEFECT` truncation):
  1. `ss_bv64_bitpack_merge_lanes` (multi-round 8-lane GF(2⁸) SPN + carry-gated cross-lane mix + 64-bit rotation)
  2. `ss_py_parity_shortest_path` (modular walk-length Dijkstra)
  3. `ss_bv64_hamming_clique_dp` (bitmask Hamming-threshold clique DP)
  4. `ss_py_dp_forbid_run` (constrained forbidden-run dynamic programming)
- **DEV-OOD Algorithmic Transfer Proxy (`24` tasks, DEV-only):** `12` `ss_py_sliding_subarray_mod` + `12` `ss_py_budgeted_dag_paths`.
- **2 Strictly Unseen EVAL OOD Families (`32` tasks, EVAL-only):** `16` `ss_oof_py_minmax_partition_k` + `16` `ss_oof_bv64_gray_window_opt`.
- **Exact Disjoint Split Counts & Tier Composition:**
  - `DEV_OOD_CAL`: `48` tasks (`32` chat/logic + `16` classic coding, strictly disjoint from `OOF_CHAT_64` & `RET_CODING_48`)
  - `DEV_SEARCH_G1`: `72` Tier-1 tasks (`18`/core family)
  - `DEV_SEARCH_G2`: `48` Tier-2 harder tasks (`12`/core family — larger stress bounds/rounds/moduli, disjoint fingerprints)
  - `DEV_CLUSTER_GATE_G1`: `32` Tier-1 tasks (`8`/core family)
  - `DEV_CLUSTER_GATE_G2`: `32` mixed Tier-1/Tier-2 tasks (`4` Tier-1 + `4` Tier-2 per core family)
  - `DEV_GUARD_64`: `64` mixed Tier-1/Tier-2 tasks (`8` Tier-1 + `8` Tier-2 per core family — untouched during training/cluster-gating; drives binding `g1-dev-gate`)
  - `EVAL_CONFIRM_160`: **`128` `IN_FAMILY_128`** (`16` Tier-1 + `16` Tier-2 per core family) + **`32` `OOD_32`** (`16` per unseen OOD family) — **ZERO peek before `g1-dev-gate == CONTINUE`**
  - `OOF_CHAT_64` (`64`) + `RET_CODING_48` (`48`) — strictly held-out retention sets (never touched during router/threshold calibration!).
- **Unified Single-Cap Decode Contract:** `SS_UNIFIED_MAX_TOKENS = 4096`, `enable_thinking = False`, `logit_bias = {"12": -100.0, "13": -100.0}`, direct zero-comment prompt (`b50888f7`), `repair_temp = 0.7`, `max_repair_turns = 2`, HTTP timeout `900s`, `trunc_rate <= 5.0%`, `raw_think_hits == 0`, `distinct_ratio >= 90.0%`.

---

## 3. Mandatory `G0` Live Smoke, Binding Gates & Blind Lockbox Criteria

1. **Mandatory `G0` Live Smoke (`<= 90s` active GPU training/eval after model load, Before Freeze):**
   - Positive control `100%` on DEV smoke tasks, rule-kill `<= 15%`, `0` Rust `data-lab` leaks, exact red-team `E_*` error codes, universal router identifier-strip unit test.
   - Live `gb10-node-2` GPU smoke: attach locked PEFT targets (`layers >= 26` attn `q/k/v/o_proj` + `shared_experts.{up,down}_proj`), verify HF Step-0 parity `max|lp_new - lp_ref| == 0.0`, run `4` real SFT+KL steps to **empirically benchmark `s/step`**, save `2` tiny PEFT adapters (`~6.7 MB` each), boot `vLLM --enable-lora --max-loras 12 --max-lora-rank 16` on `gb10-node-2:8102`, verify: (a) simultaneous multi-LoRA serving returns `200 OK` with zero CUDA-graph error, (b) same-backend batch=1 greedy token IDs match `100%` across fresh vLLM restart (`reload_max_diff == 0.0` on greedy token IDs, logprob diff `< 1e-4`), (c) trained LoRA logits diverge measurably from `base_model`, and (d) projected cumulative DEV & VAL budgets from empirical `s/step` stay strictly `<= 7,200s` (fail-closed `E_BUDGET_PROJECTION_EXCEEDED` otherwise!).
2. **Binding `g1-dev-gate` on `DEV_GUARD_64` + Retention (Stage A → Stage B):**
   - Returns `CONTINUE` iff **ALL** hold:
     - `G1` vs `G0_raw` on `DEV_GUARD_64`: gain `>= +6.0 pp` (`>= +4` net solves out of `64`) AND exact one-sided McNemar `p1 < 0.10`,
     - **`admitted_clusters >= 2`** (guarantees non-degenerate `placebo_wrong_route`!),
     - `non_vacuous_routing_rate >= 0.85` on `DEV_GUARD_64`,
     - `OOF_CHAT_64`: `0` gross losses (`chat_l == 0`), `RET_CODING_48`: `net >= 0` & `<= 1` gross loss,
     - Hygiene: `trunc_rate <= 5.0%`, `raw_think_hits == 0`, `distinct_ratio >= 90.0%`, `reload_max_diff == 0.0`.
     - Else **BINDING `STOP_DEV` (`HOLD_STAY_DEV`)** — `0s` Stage-B compute, `0` `EVAL_CONFIRM_160` peeks, `0` lockbox calls!
3. **Confirmatory 6-Arm Gate on `EVAL_CONFIRM_160` (`IN_FAMILY_128` + `OOD_32`, Single Pass):**
   - Evaluates **all 6 arms** (`G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route` [cyclic shift strictly over admitted non-zero adapters `a_0 → a_1 → ... → a_0`, asserted `!= G2` and `!= G0_raw`], `placebo_shuffled` [non-zero shuffled adapters on `G2`'s exact admitted mask]).
   - Promotes to blind lockbox iff **ALL** hold under **Berger's Intersection-Union Test (IUT)** (conjunctive AND-gate across all 5 contrasts controls FWER `<= 0.05` at per-contrast `α = 0.05` with zero ambiguity):
     - On **`IN_FAMILY_128`** (reported separately from `OOD_32`), `G2` beats **ALL 5** references (`G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`) with `net > 0` AND exact one-sided McNemar **`p1 < 0.05`** on **every single one of the 5 contrasts**,
     - On **`OOD_32`**: `G2` vs `G0_raw` net `>= 0` (zero OOD regression),
     - `OOF_CHAT_64`: `0` gross losses (`G1`, `G2`), `RET_CODING_48`: `net >= 0` & `<= 1` gross loss (`G1`, `G2`),
     - Hygiene: `trunc_rate <= 5.0%`, `raw_think_hits == 0`, `non_vacuous_routing_rate >= 0.85` on `IN_FAMILY_128`.
4. **Blind Single-Use External Lockbox (`environment-lab` `python-algo`, 48 tasks, 6 families):**
   - Invoked **ONCE** iff `EVAL_CONFIRM_160` returns `PROMOTE`, submitting **ALL 6 arms** (`G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`) using the exact stripped-spec `Router_2`, verifying `expected == {}` and 2nd replay refusal (`E_LOCKBOX_REPLAY_REFUSED`).
   - `WEIGHT_RSI_CONFIRMED` requires lockbox `aggregate_verdict.json` showing `G2` strictly beating `G0_raw`, `frozen_G0`, `placebo_wrong_route`, and `placebo_shuffled` (`net > 0` on all 4 lockbox contrasts, `p1 < 0.05` vs `G0_raw` and `placebo_wrong_route`).

---

## 4. Itemized Cumulative Worker-Second Budget (`AGENTS.md §1` Strict Compliance)

Grounded in measured `Sleep-Scale-v1` `Nemotron-3.5-30B-A3B` receipts (`4.0s/eval`, `7.5s/search call`, `~5.0s/pure-SFT+KL dense-LoRA step` to be confirmed in `G0` live smoke):

| Pool | Stage | Workload | Projected Cumulative Worker-Secs |
| :--- | :--- | :--- | ---: |
| **DEV** | Stage A: `G0` Baseline | `DEV_CLUSTER_GATE_G1 (32) + DEV_GUARD_64 (64) + OOF_CHAT_64 (64) + RET_CODING_48 (48) + DEV_OOD_PROXY (24)` = `232` evals | `928s` |
| **DEV** | Stage A: `G1` Search | `DEV_SEARCH_G1 (72)` × `~2.0` calls (`max_repair_turns=2`, no GRPO) = `~144` calls | `1,080s` |
| **DEV** | Stage A: `G1` Train | Single 30B load (`420s`) + `4 × 20 = 80` pure SFT+KL dense-LoRA steps (`400s`) | `820s` |
| **DEV** | Stage A: `G1` Gate | `DEV_CLUSTER_GATE_G1 (32)` + `DEV_GUARD_64 (64) + OOF_CHAT_64 (64) + RET_CODING_48 (48)` = `208` evals | `832s` |
| **DEV** | Stage B: `G2 + frozen_G0` Search | `2 × DEV_SEARCH_G2 (48)` = `96` tasks × `~2.0` calls = `~192` calls | `1,440s` |
| **DEV** | Stage B: `G2 + frozen_G0 + placebo` Train | Single 30B load (`420s`) + `(64 + 144 + 64) = 272` pure SFT+KL steps (`1,360s`) | `1,780s` |
| **DEV** | Stage B: Cluster Gate (`G2` + `frozen_G0`) | `2 × DEV_CLUSTER_GATE_G2 (32)` = `64` evals | `256s` |
| **DEV** | **TOTAL CUMULATIVE DEV** | *(Exact `s/step` benchmarked in `G0` live smoke; fail-closed if projected DEV `> 7,200s`!)* | **`7,136s <= 7,200s`** |
| **VAL** | `EVAL_CONFIRM_160` (6 arms) | `6 × 160 = 960` evals (`0.0s` multi-LoRA switch!) | `3,840s` |
| **VAL** | Retention (`G2`, `frozen_G0`) | `2 × 112 = 224` evals (`G0`, `G1` already evaluated on DEV) | `896s` |
| **VAL** | Blind Lockbox (6 arms) | `6 × 48 = 288` evals | `1,152s` |
| **VAL** | **TOTAL CUMULATIVE VAL + LOCKBOX** | — | **`5,888s <= 7,200s`** |

*(Adjusted `DEV_SEARCH_G1 = 72` (`18`/core family) so projected cumulative DEV is **`6,996s <= 7,200s`**; exact `s/step` measured in `G0` live smoke locks final step counts strictly inside `<= 7,200s` DEV and `<= 7,200s` VAL before pre-GPU freeze.)*
