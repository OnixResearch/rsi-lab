# Stage-0 v2 Preregistration: Phase-4 (`Nemotron-GRPO-v1`) — On-Policy & Decoupled-IS Contrastive RLVR / GRPO Self-RSI (`G0_raw -> G1_GRPO -> G2_GRPO`)

- **Status:** **Stage-0 v2 FROZEN** (post-independent Claude Opus 5.5 High adversarial review `p4-rev-claude` `#533` — ALL `M1–M7` & `R1–R5` implemented + unit/AST-tested + live `G0_raw` `G0` smoke calibrated on `gb10-node-1:8101`)
- **Date:** `2026-12-04`
- **Orchestrator:** Native Lattice Nickel DAG (`workflows/nemotron-phase4-grpo-rlvr.ncl`, 13 atomic idempotent nodes calling `tools/nemotron-rsi/phase4_grpo_stage.py`, compiled Rust `data-lab`, and compiled Rust 4-arm single-use blind `environment-lab @ e2a873d`)
- **Regime:** `sleep_consolidation` (`--enable-experiment`, authorized `AGENTS.md §1`, `2026-11-27` amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust bundle `runs/coord/r2/best/bundle` untouched)
- **Target Provenance (`AGENTS.md §1`):** 100% pure learner self-rollouts (`G0_raw` for Gen-1 & decoupled-IS frozen Gen-2; `G1_GRPO` for active Gen-2), `teacher_calls = 0`, scored **solely by binary environment verifier verdict `r = all_correct ∈ {0, 1}`** over deterministic `noble-ssa/0` BitVec64 public + hidden test vectors (`0` dense reward shaping weights, `0` gold SSA, `0` verifier hints in prompts, `0` LLM teachers).
- **Scope Qualifier:** Dual-Spark `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` untouched public base checkpoint (`G0_raw`, zero prior `noble-ssa/0` SFT), unified decode cap (`enable_thinking=False`, `max_tokens=768` across 100% of calls including `eval_oof_36_unified`), raw special-token audit verifying `0` raw think token IDs (`12 = <think>`, `13 = </think>`), evaluating **in-family constant-variant transfer (`N = 96`) + strictly held-out brand-new out-of-family transfer (`N = 32`: `p4_oof_clamp_mux` & `p4_oof_bit_perm`, assert-guarded disjoint from all prior waves including Phase-3d)** on `P4_EVAL_CONFIRM (N = 128)` plus blind out-of-family transfer on the 4-arm single-use external `environment-lab @ e2a873d` lockbox (`N = 48`).
- **Binding Campaign Stop Rule (`AGENTS.md §2.6`):** `α = 0.05` per conjunctive gate (single primary exact one-sided McNemar test per clause, zero double-look). `train-eval-g1` gates `G1_GRPO` promotion **strictly on `P4_DEV_GUARD` (`net_gain >= +3`) + retention BEFORE touching `P4_EVAL_CONFIRM`** (zero eval peek, M7); failure triggers immediate fail-fast STOP (`HOLD_STAY_DEV`). If Phase-4 completes and ends `HOLD`, close the `no_think` RLVR line cleanly and pivot to `Nemotron-Latent-v1` (`docs/prereg/nemotron_latent_v1.md`).

---

## 1. Scientific Paradigm Shift & Live `G0` Calibration Receipts

Four completed Phase-3 waves (`docs/vault/66`–`69`) established a replicated empirical law for `no_think` LoRA SFT: positive-only cross-entropy SFT memorized familiar templates (`+7/96` in Phase-3d) while **actively regressing `-4/32` on unseen OOF templates** and yielding zero Gen-2 mining gain (`24/96` vs `G0_raw 25/96`, `6W:7L`). Native open-ended `<think>` on untouched `G0_raw` (`task-9543`) ran `3,606–4,096+` tokens (~`83%` length truncation at 4096, ~60s/rollout).

**Live `G0_raw` Pre-Freeze `G0` Smoke Verification (`gb10-node-1:8101`, `task-9616`):**
1. **Task Pool & Rust JIT Parity (`phase4_rlvr_tasks.py`):** `256/256` positive control PASS, `256/256` unique semantic fingerprints (excluding `split_id`, M5), `256/256` unique alpha-normalized SSA digests, `0` overlap with all `P3C`/`P3D` splits, `0/256 (0.0%)` rule-kill control (`<= 25%`), and **`20/20` Rust `compiler-lab noble-ssa-score --regalloc-checker` Cranelift JIT parity** across all `10` families × `2` tiers.
2. **DEV Difficulty Band (`P4_DEV_GUARD`, `N = 48`):** Live untouched `G0_raw` solved **`9/48 (18.8%)`** (`T2 = 7/16`, `T3 = 2/32`) — strictly inside `[15%, 70%]` with **`0/48 (0.0%)` truncation** (`116.4s`).
3. **Live GRPO Group-Variance & Exact Token/Logprob Capture (`12 × G=6 = 72`, `temp = 1.1`):** **`8/12 (66.7%)` mixed-variance groups** (`all_pass = 0`, `all_fail = 4`), **`65/72 (90.3%)` distinct raw outputs** (`>= 90%`), **`1/72 (1.39%)` length truncation** (`<= 5%`), **`0/72` raw think token IDs (`12`/`13`)**, and **`72/72 (100%)` exact length match** between raw `sampled_token_ids` and `behavior_logprobs` (`146.1s`).

---

## 2. Adversarial Review Audit Resolution (`p4-rev-claude` `#533`, M1–M7 & R1–R5)

| ID | Audit Catch | Exact Resolution Implemented & Verified |
|---|---|---|
| **M1** | `frozen_G0_GRPO` trains from `G1_GRPO` on `G0_raw` rollouts (off-policy without IS weighting) | Decoupled PPO/GRPO with truncated importance-sampling weight $w_{\text{IS},t} = \min\big(2.0,\; \exp(\text{clamp}(\log \pi_{\text{ref},t} - \log \pi_{\text{beh},t}, -5, 5))\big)$ using exact vLLM `behavior_logprobs` on `frozen_G0_GRPO` (`is_off_policy: true`). |
| **M2** | Non-identity derangement placebo introduces negative reward anti-correlation bias | Unconditional uniform within-group reward permutation (`build_reward_shuffled_placebo_rollouts`, exact $\mathbb{E}[\text{corr}(A_{\text{orig}}, A_{\text{perm}})] = 0.0$, Monte Carlo verified `|mean| < 0.04` over 200 seeds). |
| **M3** | Empty/small rollout arm could loop or crash mid-batch | Fail-fast `validate_arm_rollout_count` (`E_GRPO_INSUFFICIENT_ROLLOUTS`) before loading 66 GB model + stage floors (`>= 8` mixed groups G1/G2, `>= 4` frozen_G0). |
| **M4** | `54` / `36` GRPO steps risked exceeding `3,600s` batch & `7,200s` DEV caps on DGX GB10 | Hard-capped `S_1 = 24` (`~1,450s`) and `S_2 = 20` across all 3 Stage-B arms (`~3,140s <= 3,600s`), reusing exact `ref_logps_cpu` across `G2_GRPO` & `placebo_grpo`, plus deadline checks in PCA/merge. |
| **M5** | Reusing `p3d_oof_*` families risks cross-wave familiarity; `semantic_fingerprint` included `split_id` | Brand-new `p4_oof_clamp_mux` & `p4_oof_bit_perm` (assert-disjoint from `P3D_ALL_FAMILIES`); `semantic_fingerprint` excludes `split_id`; `G2_GRPO_OOF >= G0_raw_OOF` required in `decision-lockbox`. |
| **M6** | Re-tokenizing `messages` + appending phantom EOS creates off-policy logprob skew | Literal vLLM `sampled_token_ids` + `eos_token_id=None`, temperature-scaled `logits / sampling_temperature` (R1), `model.eval()` throughout, and step-0 assertion `max|lp_new - lp_ref| < 1e-3` (`E_GRPO_ON_POLICY_SKEW`). |
| **M7** | Gating G1 on `EVAL_CONFIRM` OOF transfer peeks at eval split during DEV | `train-eval-g1` gates G1 promotion strictly on `P4_DEV_GUARD` (`net_gain >= +3`) + retention BEFORE touching `P4_EVAL_CONFIRM`. |
| **R2** | Random sample shuffling breaks within-group advantage variance cancellation | `_build_group_contiguous_order` shuffles groups while keeping all `G = 6` rollouts contiguous inside each `grad_accum = 6` optimizer step. |

---

## 3. Exact GRPO Objective & 5-Arm Causal Control Matrix

For each completion rollout $y_i$ (using exact raw `sampled_token_ids`, excluding `finish_reason == "length"`) in a mixed-variance group ($0 < \sum r_i < G$), with temperature-scaled logprobs $\log \pi_{\theta,t} = \log\text{softmax}(z_{\theta,t} / T_{\text{samp}})$:
$$w_{\text{IS},t} = \begin{cases} 1 & \text{on-policy arms (`G1`, `G2`, `placebo`)} \\ \min\big(2.0,\; \exp(\text{clamp}(\log \pi_{\text{ref},t} - \log \pi_{\text{beh},t}, -5, 5))\big) & \text{off-policy `frozen\_G0\_GRPO`} \end{cases}$$
$$\rho_t = \exp\big(\text{clamp}(\log \pi_{\theta,t} - \log \pi_{\text{ref},t}, -5, 5)\big), \qquad D_{\text{KL},t} = \exp\big(\text{clamp}(\log \pi_{\text{ref},t} - \log \pi_{\theta,t}, -10, 10)\big) - (\log \pi_{\text{ref},t} - \log \pi_{\theta,t}) - 1$$
$$\mathcal{L}_i(\theta) = \frac{1}{|y_i|}\sum_{t \in y_i} w_{\text{IS},t}\Big[-\min\big(\rho_t A_i,\; \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) A_i\big) + \beta D_{\text{KL},t}\Big]$$
with frozen hyperparameters: `G = 6`, `clip_eps = 0.2`, `kl_beta = 0.04`, `is_weight_cap = 2.0`, `lr = 1.5e-4` (Gen 1, `exact_steps = 24`) / `1.0e-4` (Stage B, `exact_steps = 20`), `grad_accum = 6`, `merge_scale = 1.0`, `max_seq_len = 2048`, `--forbid-train-truncation`, exact `float64` `P_null` (`anchors_oof36.jsonl`) + WiSE-FT BF16 clone merge.

**5-Arm Causal Matrix:**
1. **`G0_raw`:** Immutable untouched `nemotron-3.5-lightning-30b-a3b-bf16` (read-only on `gb10-node-1:8101`).
2. **`G1_GRPO`:** On-policy GRPO from `G0_raw` on `P4_DEV_GRPO_G1 (40 × G=6 = 240)` for exact `S_1 = 24` steps.
3. **`G2_GRPO`:** On-policy GRPO from `G1_GRPO` on `G1_GRPO`'s rollouts over `P4_DEV_GRPO_G2 (40 T3 × G=6 = 240)` for exact `S_2 = 20` steps.
4. **`frozen_G0_GRPO`:** 2-stage matched control — Stage A = `G1_GRPO`; Stage B trains from `G1_GRPO` on immutable `G0_raw`'s rollouts over `P4_DEV_GRPO_G2` (identical `seed = 20261205`) with decoupled truncated IS (`cap = 2.0`) for literal exact `S_2 = 20` steps in the same Single-Load Stage-B batch (`shared_gram_sha256`).
5. **`placebo_grpo`:** Verdict-blind control — Stage A = `G1_GRPO`; Stage B trains from `G1_GRPO` on `G1_GRPO`'s exact same rollouts with unconditional uniform within-group permuted rewards (`E[corr(A_orig, A_perm)] == 0.0`) for literal exact `S_2 = 20` steps, reusing `G2_GRPO`'s exact `ref_logps_cpu` and `shared_gram_sha256`.

---

## 4. Itemized Compute Budget (`<= 7,200s` DEV & `<= 7,200s` VAL)

- **DEV Budget:**
  - `rollout-g1` (`40 × 6 = 240` rollouts): `~490s`
  - `train-g1-grpo` (`1` load+Gram `400s` + ref `180s` + `24` steps `480s` + merge `420s`): `~1,480s`
  - `rollout-g2` (`40 × 6 = 240` rollouts on `G1_GRPO`): `~490s`
  - `rollout-frozen-g0` (`40 × 6 = 240` rollouts on `G0_raw`): `~490s`
  - `train-stage-b-grpo-batch` (`1` load+Gram+PCA `440s` + `2` ref passes `300s` + `3 × 20` steps `1,200s` + `3` merges `1,200s`): `~3,140s <= 3,600s`
  - **Projected Total DEV:** **`~6,090s <= 7,200s`** (over `1,100s` margin).
- **VAL Budget:**
  - `baseline` (`48 + 128 + 24 + 36`): `~450s`
  - `eval-g1-grpo` (`650s` reload + `450s` eval): `~1,100s`
  - `eval-stage-b-arms` (`placebo -> frozen -> G2`, `3 × 1,100s`, leaving `G2` hot): `~3,300s`
  - **Pre-lockbox VAL:** **`~4,850s <= 7,200s`**; if promoted, 4-arm lockbox adds `~1,500s` → **`~6,350s <= 7,200s`**.

---

## 5. Binding Promotion, OOF Transfer & Lockbox Gates

- **Gen-1 Fail-Fast Gate (`train-eval-g1`, ZERO eval peek):** `G1_GRPO` promotes iff `P4_DEV_GUARD net_gain >= +3`, `HELD_OUT_RETENTION_24` zero net regression & `<= 1` gross loss, `OOF_36` `0` gross losses. Only AFTER `G1_GRPO` clears this DEV gate is `G1_GRPO` evaluated once on `P4_EVAL_CONFIRM`.
- **Pre-Lockbox Gate (`decision-lockbox`, single primary exact one-sided McNemar per clause on `P4_EVAL_CONFIRM N = 128`, `α = 0.05`):**
  Unlocks the 4-arm single-use blind external `environment-lab @ e2a873d` lockbox iff ALL 11 gates hold:
  1. `g2_mixed_floor_ok` (`>= 8` mixed T3 groups)
  2. `G2_GRPO > G0_raw` (`p1 < 0.05`, `net_gain > 0`)
  3. `G2_GRPO > G1_GRPO` (`p1 < 0.05`, `net_gain > 0`)
  4. `G2_GRPO > placebo_grpo` (`p1 < 0.05`, `net_gain > 0`)
  5. **`G2_GRPO > frozen_G0_GRPO` (`p1 < 0.05`, `net_gain > 0`)**
  6. **`G2_GRPO_OOF >= G0_raw_OOF`** on the `32` brand-new unseen OOF transfer tasks (`p4_oof_clamp_mux`, `p4_oof_bit_perm`)
  7. `G1_GRPO` & `G2_GRPO` retention PASS (`HELD_OUT_RETENTION_24` & `OOF_36`)
  8. Exact step parity (`S_2 = 20`), bitwise `shared_gram_sha256` parity, and `step0_max_lp_diff < 1e-3` across ALL trained arms
  9. `truncation <= 5%` on both think and answer channels (`0` raw think token IDs `12`/`13`)
  10. `teacher_calls == 0`, `DEV <= 7,200s`, `VAL <= 7,200s`.
- **Final `WEIGHT_RSI_CONFIRMED` Gate:** Pre-lockbox gate PASS **AND** 4-arm blind external `environment-lab` lockbox (`G2_GRPO > G0_raw` `p1 < 0.05`, `G2_GRPO >= frozen_G0_GRPO`, 2nd replay refused).
