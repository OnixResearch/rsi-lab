# Stage-0 v2 Preregistration: `Nemotron-Think-RLVR-v1` (Structured `// PLAN` CoT + High-SNR Dr. GRPO Weight-Level Self-RSI)

- **Wave ID:** `Nemotron-Think-RLVR-v1` (Phase-5, **Stage-0 v2 — All M1–M6 & R1–R5 Adversarial Review Findings Resolved**)
- **Date:** 2026-12-05
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `AGENTS.md §1` 2026-11-27 amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust runtime bundle untouched)
- **Claim Scope:** **Weight-Level RSI (`G0_raw -> G1_GRPO -> G2_GRPO`)** strictly gated by matched-budget `frozen_G0_GRPO`, unbiased uniform-shuffle `placebo_grpo`, `0`-regression OOF transfer + chat retention, and single-use 4-arm blind external `environment-lab` lockbox (`expected == {}`, 2nd replay refused).
- **Target Provenance:** Pure binary environment-verifier reward (`r = all_correct ∈ {0, 1}` from `noble-ssa/0` 128-vector BitVec64 oracle with Rust `compiler-lab` Cranelift JIT parity; `teacher_calls = 0`, zero LLM proposer/teacher, zero dense reward shaping).

---

## 1. Stage-0 v2 Resolutions to Adversarial Review (`M1–M6`, `R1–R5`)

| ID | Finding | Stage-0 v2 Binding Fix |
|---|---|---|
| **M1** | `64×6` rollouts + `36×12`/`3×28×12` fwd/bwd projected `13.7k–15.7k s` DEV & `9.5k–10.1k s` VAL | Resized via exact measured Phase-4 GB10 rates (`86.3` tok/s rollouts, `3.913s` fwd+bwd, `2.08s` ref-fwd, `741s` reload): `32×6 = 192` rollouts/split, `S_1 = 20` (`G=6`), `S_2 = 16` (`G=6`), concise `3–5` line `// PLAN` (`~230–280` avg tok), `P5_DEV_GUARD (32)` evaluated only on `G0`/`G1` (dropped on Stage-B arms), `P5_EVAL_CONFIRM (96 = 72 in-fam + 24 brand-new OOF)`, `G2_GRPO` evaluated last so it stays hot into lockbox → **Projected DEV `~5,600s <= 7,200s`, VAL `~4,950s` pre-lockbox / `~6,550s <= 7,200s` incl. 4-arm lockbox!** |
| **M2** | Asymmetric `sum/384` PG vs `mean` KL causes length hacking; `std`-normalized outlier spikes | Exact matched-denominator Dr. GRPO in `grpo_trainer.py`: **both** `pg_loss = sum(w_is * pg_tok) / L_norm` AND `kl_loss = sum(kl_tok) / L_norm` (`L_norm = 384.0`) + **std-free advantages `r_i - mean(r)`** (constant per-token `kl_beta = 0.015` at all lengths `L` — zero length hacking!). |
| **M3** | `extract_noble_ssa_function` breaks on `// PLAN`; `max_seq_len=1536` crash risk; missing grad checkpointing | Hardened `extract_plan_cot_ssa` (strips `//` comment lines, prefers last `fn` fence, extracts LAST `fn ... -> i64 { ... }` block); restored **`max_seq_len = 2048`** (`forbid_train_truncation = True`); enabled **`gradient_checkpointing` + `enable_input_require_grads()`** in `grpo_trainer.py` (live-verified `step0_max_lp_diff < 1e-3`). |
| **M4** | `distinct_ratio >= 0.85` violates `§7.2`; string-only eval think check; `RET_24`/lockbox cap drift | Restored **`distinct_ratio >= 0.90`**; unified `/v1/chat/completions` client with `return_token_ids: True` and **`max_tokens = 1024`** across **EVERY** split (`GUARD`, `CONFIRM`, `RET_24`, `OOF_36`, `lockbox`), enforcing exact raw token IDs `12`/`13` == `0` and `trunc <= 5%` everywhere! |
| **M5** | `p1 < 0.10` doubles FWER; 5-arm retention gate self-sabotages `G2`; placebo `|r| <= 0.15` unimplemented | Restored **`p1 < 0.05`** for `G2_GRPO > frozen_G0_GRPO` (strict IUT FWER `<= 0.05`); gated `retention_ok` on `G1_GRPO` and `G2_GRPO` only (`trunc <= 5%` & `raw_think_hits == 0` across all 5 arms); deterministic placebo seed-stepping (`seed + k`, `k = 0..31`, first `|r_adv| <= 0.15`, fail closed `E_PLACEBO_CORR_EXCEEDED`). |
| **M6** | `w_is` multiplied `kl_tok`; high-drift `G1` could cause `frozen_G0` IS collapse | Removed `w_is` from `kl_tok`; logged exact IS diagnostics (`is_mean_w`, `is_clip_frac`, `is_ess_ratio`) and added fail-closed `E_IS_COLLAPSE` confound guard if `frozen_G0_GRPO < G1_GRPO` while `is_ess_ratio < 0.25`. |
| **R1–R5** | Early-stop power, whole-group accum, lockbox bar, red-team tests, per-tier breakdown | `G1` early-stop gate (`N = 32`): **`net >= +3 AND mcnemar_p1 < 0.15`**; strict whole-group accumulation (`groups_per_step = 1`, never splits a 5-rollout group); lockbox enforces `p1 < 0.05` vs `G0_raw`, `frozen_G0_GRPO`, AND `placebo_grpo`; full `E_*` red-team test suite + per-tier/per-family & completion-length telemetry. |

---

## 2. Evolving Artifact, Editable Surface & High-SNR Dr. GRPO Recipe

- **Immutable Root (`G0_raw`):** Untouched public HF `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (pinned SHA-256 index verified before every stage).
- **Editable Surface (`EditPlan v1`, `hybrid_surgical`):** 15 upper layers `[26, 33, 39..51]` (`o_proj`, `out_proj`, `shared_experts.down_proj`), strictly excluding `mtp.*`, embeddings, `lm_head`, `*norm*`, `conv1d`, `a_log`, `dt_bias`, `gate.weight`.
- **Dr. GRPO / RLVR Hyperparameters:**
  - `lora_rank = 32`, `lora_alpha = 64.0`, `merge_scale = 1.0`, `pnull_energy_keep = 0.90`, `pnull_max_rows = 16`, `max_delta_frob_budget = 10.0`, `max_rel_param_drift = 0.25`.
  - `dr_grpo_norm_len = 384.0` (matched PG & KL denominator + std-free `r_i - mean(r)` advantages), `kl_beta = 0.015`, `clip_eps = 0.2`, `is_weight_cap = 2.0`, `sampling_temperature = 1.05`, `max_seq_len = 2048` (`forbid_train_truncation = True`), `gradient_checkpointing = True`.
  - Whole-group accumulation (`groups_per_step = 1`, `G = 6`), **`S_1 = 20` steps (`lr = 3.0e-4`)** for Gen-1 (`G0_raw -> G1_GRPO`), **`S_2 = 16` steps (`lr = 2.5e-4`)** for Stage-B (`G2_GRPO`, decoupled-IS `frozen_G0_GRPO`, and unbiased `placebo_grpo` in ONE model load with shared `P_null` Grams and shared `G2`/placebo ref log-probs).

---

## 3. Strictly Disjoint 192-Task Suite (`phase5_think_tasks.py`)

`0%` overlap with `DEV`, `EVAL`, `B3`, `B4`, `P3B`, `P3C`, `P3D`, `P4`, `LV1`, and `envlab_*` (verified by unit tests + compiled Rust `data-lab audit-multigen-lineage --require-teacher-calls`):
- **8 brand-new `p5_*` train/eval families:** `p5_affine_sat`, `p5_bit_window`, `p5_sign_fold`, `p5_rot_mask_add`, `p5_dual_clamp`, `p5_unsigned_mux`, `p5_parity_shift`, `p5_tri_blend`.
- **2 brand-new strictly unseen OOF transfer families (NEVER in any DEV split):** `p5_oof_median_xor`, `p5_oof_carry_mux`.
- **Splits (`192` strictly unique semantic specs & alpha-normalized SSA digests):**
  - `P5_DEV_GRPO_G1 (32)`: `16` T2 + `16` T3 (`2 T2 + 2 T3` per train family; `192` rollouts at `G = 6`)
  - `P5_DEV_GRPO_G2 (32)`: `32` T3 (`4 T3` per train family; `192` rollouts at `G = 6`)
  - `P5_DEV_GUARD (32)`: `16` T2 + `16` T3 (`2 T2 + 2 T3` per train family)
  - `P5_EVAL_CONFIRM (96)`: `72` in-family (`24` T2 + `48` T3) + `24` brand-new OOF transfer (`12` T2 + `12` T3)
- **Pre-GPU Gates (`AGENTS.md §7.2–7.3`):** `192/192` positive control, `0/192` (`<= 25%`) rule-kill, `20/20` compiled Rust `compiler-lab` Cranelift JIT parity, `G0_raw` on `P5_DEV_GUARD` strictly inside `[15%, 70%]`, rollout `distinct_ratio >= 0.90`, mixed-variance floor `>= 8` groups (`G1`/`G2`) and `>= 4` (`frozen_G0`).

---

## 4. Binding Gates, Controls & Promotion Bar

- **Early-Stop DEV Gate (Lattice `g1-dev-gate` — BEFORE Stage-B or `P5_EVAL_CONFIRM`):**
  - `G1_GRPO` evaluated ONLY on `P5_DEV_GUARD (32)` + `RET_24` + `OOF_36` (zero `EVAL_CONFIRM` peek!).
  - Must clear: **`G1_GRPO - G0_raw >= +3 AND mcnemar_p1 < 0.15`**, `retention_ok == True` (`0` gross losses on `OOF_36`, `ret24_net >= 0` & `<= 1` gross loss), `trunc <= 5%`, `raw_think_hits == 0`.
  - Else Lattice routes immediately to `STOP_DEV -> dev-hold-seal` (`HOLD_STAY_DEV`, `0.0s` Stage-B / `EVAL_CONFIRM` spend, `0` lockbox calls).
- **Confirmatory Promotion Bar (`PROMOTE -> 4-arm Blind External environment-lab Lockbox`):**
  1. `G2_GRPO > G0_raw` on `P5_EVAL_CONFIRM (96)` (`p1 < 0.05` exact McNemar),
  2. `G2_GRPO > G1_GRPO` on `P5_EVAL_CONFIRM (96)` (`p1 < 0.05` exact McNemar),
  3. `G2_GRPO > frozen_G0_GRPO` on `P5_EVAL_CONFIRM (96)` (`p1 < 0.05` exact McNemar, AND `is_collapse_confounded == False`),
  4. `G2_GRPO > placebo_grpo` on `P5_EVAL_CONFIRM (96)` (`p1 < 0.05` exact McNemar, `|r_adv| <= 0.15`),
  5. `G2_GRPO_OOF >= G0_raw_OOF` (`0` net regression on `24` unseen OOF tasks) + `retention_ok == True` for `G1_GRPO` and `G2_GRPO` + `trunc <= 5%` & `raw_think_hits == 0` across ALL 5 arms,
  6. Cumulative GPU budgets `dev_secs <= 7,200.0s` and `val_secs <= 7,200.0s`.
- **`WEIGHT_RSI_CONFIRMED`** requires additionally passing the 4-arm single-use blind external `environment-lab` lockbox (`G0_raw`, `G2_GRPO`, `frozen_G0_GRPO`, `placebo_grpo`; `expected == {}`, 2nd replay refused) with `G2_GRPO` beating `G0_raw`, `frozen_G0_GRPO`, and `placebo_grpo` at `p1 < 0.05`.
- **Orchestration:** Atomic, idempotent 17-node Lattice Nickel DAG (`workflows/nemotron-think-rlvr-v1.ncl`).

---

## 5. Pre-Freeze Live `G0` Smoke & Verification Receipts (`AGENTS.md §7.2–7.3`, 2026-12-05)

- **Unit & Red-Team Suite (`tests/test_phase5_think_rlvr.py` + prior suites):** **`26/26` PASS** (`192/192` unique positive control, `0/192` rule-kill, `0%` overlap with all prior waves, `extract_plan_cot_ssa` red-team cases, Dr. GRPO matched-denominator length invariance, unweighted KL, `E_PLACEBO_CORR_EXCEEDED`, AST kwarg parity, Lattice newline guard).
- **Compiled Rust `compiler-lab` Cranelift JIT Parity (`20/20` covering all `10` `p5_*` families × `{T2, T3}`):** `verdict = PASS`, `valid_ssa_count = 20/20`, `baseline_equivalent_count = 20/20`, `discrepancy_count = 0`, `receipt_seal_verified = True` (`receipt_sha256 = c353a136ce9ab465…`).
- **Live `G0_raw` `G0` Smoke (`gb10-node-1`, `nemotron-parent`, `114.4s` total):**
  - `P5_DEV_GUARD` greedy (`8` tasks): **`2/8` (`25.0%` ∈ `[15%, 70%]`)**, **`0.0%` trunc**, **`0` raw think IDs**, `avg = 265.1` tok (`p95 = 299`, `max = 343 << 1024`), **`0` `E_SSA_PARSE`** (`E_SSA_REDEF: 3`, `E_SSA_BAD_OP: 3`), `25.2s`.
  - `P5_DEV_GRPO_G1` rollouts (`4 × G=6 = 24`, `temp = 1.05`): **`mixed = 2/4` (`50.0%`)**, **`distinct = 100.0%` (`>= 90%`)**, **`0.0%` trunc**, **`0` raw think IDs**, `avg = 315.4` tok (`p95 = 420`, `max = 494 << 1024`), `89.2s`.
- **Lattice Import:** `lattice import workflows/nemotron-think-rlvr-v1.ncl` succeeded cleanly (`17` nodes). **FREEZE CLEARED.**
