# Stage-0 v2 Preregistration: `Nemotron-Native-Python-RLVR-v1` (Phase-6 — Native-Syntax Algorithmic Dr. GRPO Weight-Level Self-RSI)

- **Wave ID:** `Nemotron-Native-Python-RLVR-v1` (Phase-6; Wave 1 of 3 sequential flagship waves)
- **Date:** 2026-12-05
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `AGENTS.md §1` 2026-11-27 amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust runtime bundle untouched)
- **Claim Scope:** **Weight-Level RSI (`G0_raw -> G1_GRPO -> G2_GRPO`)** strictly gated by matched-budget `frozen_G0_GRPO`, unbiased uniform-shuffle `placebo_grpo` (`|r_adv| <= 0.15`), `0`-regression OOF transfer + chat retention, and a single-use 4-arm blind Python algorithmic lockbox (`expected == {}` on public tasks, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`).
- **Target Provenance:** Pure binary environment-verifier reward (`r = all_correct ∈ {0, 1}` from isolated Python 3 subprocess execution with `RLIMIT_CPU=2s`, `RLIMIT_AS=512MB`, and static AST import/builtin safety whitelist; `teacher_calls = 0`, zero LLM proposer/teacher, zero dense reward shaping).

---

## 1. Scientific Motivation & Pre-Freeze Calibration Receipts

Phase-5 (`Nemotron-Think-RLVR-v1`, `87626d77`, Mneme `seq 151`) proved that `72%` of all `Nemotron-3.5-30B` failures on synthetic `noble-ssa/0` (`18/25`) were entrenched LLVM/MLIR opcode-name priors (`E_SSA_BAD_OP`), leaving only `2/32` actual logic errors. Moving pure binary-verifier Dr. GRPO onto **native Python 3 algorithmic verification** eliminates the synthetic-DSL syntax tax completely:
- **Positive Control & Rule-Kill (`192` strictly unique algorithmic tasks across `10` parameterized families):** `192/192` positive control PASS in `0.57s`; `0/192` (`0.0% <= 25%`) stub rule-kill PASS.
- **Live `G0_raw` 16-Task Smoke (`gb10-node-1`, `nemotron-parent`, `93.6s`):** **`9/16` (`56.2%` ∈ `[15%, 70%]`)**, **`0` raw think token IDs**, `avg_tok = 513.8`, **`0%` opcode-hallucination tax** (`4` `E_PY_WRONG_ANSWER`, `2` `E_PY_RUNTIME`, `1` `E_PY_SYNTAX` from hitting `1024` tok → raised `P6_UNIFIED_MAX_TOKENS = 1280`, well inside `max_seq_len = 2048`).

---

## 2. Evolving Artifact, Inherited M1–M6/R1–R5 Hardenings & Budget Caps

Inherits 100% of Phase-5's adversarial review hardenings (`M1–M6`, `R1–R5`):
- **Immutable Root (`G0_raw`):** Untouched public HF `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.
- **Editable Surface (`EditPlan v1`, `hybrid_surgical`):** 15 upper layers `[26, 33, 39..51]` (`o_proj`, `out_proj`, `shared_experts.down_proj`), `lora_rank = 32`, `lora_alpha = 64.0`, `merge_scale = 1.0`, `pnull_energy_keep = 0.90`, `pnull_max_rows = 16`.
- **Calibrated Matched-Denominator Dr. GRPO:** `dr_grpo_norm_len = 512.0` (matched PG & unweighted Schulman KL denominator + std-free `r_i - mean(r)` advantages), **`kl_beta = 0.025`**, `clip_eps = 0.2`, `is_weight_cap = 2.0`, `sampling_temperature = 1.05`, `max_seq_len = 2048` (`forbid_train_truncation = True`), `whole_group_accum = True`, `gradient_checkpointing = True`, **`S_1 = 16` steps (`lr = 2.0e-4`)**, **`S_2 = 14` steps (`lr = 1.8e-4`)** (calibrated between Phase-4's `frob=0.32` noise floor and Phase-5's `frob=1.46` `RET_24` nick, keeping DEV `~5,800s <= 7,200s` & VAL `~5,000s <= 7,200s`).
- **Single-Cap Raw-Token-ID Contract:** Unified `max_tokens = 1280`, `enable_thinking = False`, `return_token_ids = True`, `raw_think_token_hits == 0` (`12`/`13`), `trunc <= 5%` across EVERY split (`GUARD`, `CONFIRM`, `RET_24`, `OOF_36`, `lockbox`), rollout `distinct_ratio >= 0.90`.
- **Splits (`192` unique algorithmic Python tasks, `8` train/eval families + `2` brand-new strictly unseen OOF families `p6_oof_monotonic_water_cap` & `p6_oof_minmax_partition_k`):** `P6_DEV_GRPO_G1 (32)`, `P6_DEV_GRPO_G2 (32)`, `P6_DEV_GUARD (32)`, `P6_EVAL_CONFIRM (96 = 72 in-family + 24 unseen OOF)`.

---

## 3. Binding Early-Stop DEV Gate, Confirmatory Bar & Single-Use Blind Lockbox

- **Binding `g1-dev-gate` (`P5_DEV_GUARD -> P6_DEV_GUARD 32`, ZERO `EVAL_CONFIRM` peek):** `G1_GRPO` MUST clear **`net >= +3 AND mcnemar_p1 < 0.15`**, `retention_ok == True` (`0` gross losses on `OOF_36`, `ret24_net >= 0` & `<= 1` gross loss), `trunc <= 5%`, `raw_think_hits == 0` → else `STOP_DEV -> dev-hold-seal` (`HOLD_STAY_DEV`, `0.0s` Stage-B spend, `0` lockbox calls).
- **Confirmatory Promotion Bar (`PROMOTE`):** Strict `p1 < 0.05` exact McNemar for `G2_GRPO` vs `G0_raw`, `G1_GRPO`, `frozen_G0_GRPO` (with `is_ess_ratio >= 0.25` guard), and unbiased `placebo_grpo` (`|r_adv| <= 0.15`), `G2_OOF >= G0_OOF` (`24` unseen OOF tasks), `retention_ok` on `G1` & `G2`, all 5 arms `trunc <= 5%` & `0` think IDs, `dev_secs <= 7,200s` & `val_secs <= 7,200s`.
- **4-Arm Single-Use Blind Python Lockbox (`32` fresh high-variant tasks, `expected == {}` stripped on public tasks, 2nd replay refused with `E_LOCKBOX_REPLAY_REFUSED`):** `WEIGHT_RSI_CONFIRMED` requires `G2_GRPO` beating `G0_raw`, `frozen_G0_GRPO`, AND `placebo_grpo` at `p1 < 0.05` + replay refused + `val_secs <= 7,200s`.
- **Orchestration:** Atomic, idempotent 17-node Lattice Nickel DAG (`workflows/nemotron-native-python-rlvr-v1.ncl`) wiring compiled Rust `data-lab` directly.
