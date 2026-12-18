# Sprint 24 Flagship Wave `W8` Stage-0 Preregistration: WiSE-FT Low-Displacement Balanced Consolidation (`G0 → G1`) on `RustCore-8 v3 x12`

- **Wave ID:** `sprint24-wave-w8-wiseft-rustcore8-rev1`
- **Manifest:** `docs/prereg/sprint24_wave_w8_wiseft_rustcore8_spec.json`
- **Regime:** Default-off `--enable-experiment`, `regime = "sleep_consolidation"` (`AGENTS.md §1` & `§7`)
- **Existing-Campaign `α` Spent:** `0.0` (strictly separated from frozen `optimizer_updates = 0` weight-compiler ledgers; production bundle `runs/coord/r2/best/bundle` `5c2461cf…` untouched)
- **Target Provenance:** `Qwen/Qwen3-8B` BF16 `L24..=L35` (`o_proj`, `gate_proj`, `up_proj`, `down_proj`, `think = false`, `teacher_calls = 0`, `canonical_fallback_count = 0`, Pure-Rust + CUDA on free local 3-Spark DGX GB10 cluster), consolidated solely from `Qwen3-8B` self-generated `rustc + 128-bit nonce + catch_unwind`-verified `RustCore-8 v3 x12` `DEV_TRAIN` solutions discovered via same-model 3-round feedback + anti-copy repair.
- **Claim Scope:** First-order self-generated weight acquisition and causal transfer (`G0 → G1`) on `RustCore-8 v3 x12`. **NO `WEIGHT_RSI_CONFIRMED` verdict and NO production promotion are available in `W8`.** Clearing `ADVANCE_TO_W9_G2` unlocks **Wave `W9` (`G1 → G2` stacked causal inheritance vs. matched-total-budget frozen-`G0` fork + placebo on an independent blind single-use external `environment-lab` lockbox)**, which is the sole wave authorized to emit `WEIGHT_RSI_CONFIRMED`.

---

## 1. Empirical Foundation (W7 Rev 6 + `DEV_GUARD_128` 6-Point Mechanism Trial)

Wave `W7` Rev 6 (`docs/vault/64-sprint23-w7-rustcore8-rev6-inconclusive-close.adoc`, `auditor18 AUDIT_PASS`, `0/557` mismatches) closed `VALID` → `INCONCLUSIVE_UNDERPOWERED` (`110/256` vs. `108/256`, `25W/23L`, `p1 = 0.4427`). Its aggregate 3×3 transition matrix revealed a real **`+8.59 pp` compile/panic gain** (`+18 / -9 = +9` net passes through the compile wall) masked by **`23` regressions (`21.3%` loss rate on `G0` passes)** and `4` empty `(family, sig)` strata (`F02_sigB=0`, `F03_sigA=0`, `F07_sigB=0`, `F08_sigB=0`).

To isolate the causal fix strictly on DEV (`0` EVAL tasks touched), we ran a 3-arm × 2-scale (`6`-point) trial across all 3 DGX Sparks on disjoint `DEV_GUARD_128` (`data/evidence/wave_w8_dev_mechanism_trial/*.json`, Vault Note 65):

| Arm | `merge_scale` | Guard (`G0=54/128`) | `W / L` | Net | `p1` | `Win/M` | `Loss/P` | `CompΔ` | `Frob` | Breadth | `OOF_200` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w7_orig` | `1.0` | `59/128` | `17 / 12` | `+5` | `0.2291` | `23.0%` | `22.2%` | `+12.50%` | `2.96` | `+3/-2` | `179/200 (0)` |
| **`w7_orig`** | **`0.5`** | **`60/128`** | **`9 / 3`** | **`+6`** | **`0.0730`** | **`12.2%`** | **`5.6%`** | **`+8.59%`** | **`1.30`** | **`+5/-1`** | **`179/200 (0)`** |
| `coding_replay` | `1.0` | `59/128` | `13 / 8` | `+5` | `0.1917` | `17.6%` | `14.8%` | `+8.59%` | `3.03` | `+4/-1` | `179/200 (0)` |
| `coding_replay` | `0.5` | `55/128` | `4 / 3` | `+1` | `0.5000` | `5.4%` | `5.6%` | `+3.12%` | `1.34` | `+2/-1` | `179/200 (0)` |
| `zero_pass_cf` | `1.0` | `60/128` | `14 / 8` | `+6` | `0.1431` | `18.9%` | `14.8%` | `+8.59%` | `3.09` | `+4/-2` | `179/200 (0)` |
| `zero_pass_cf` | `0.5` | `56/128` | `5 / 3` | `+2` | `0.3633` | `6.8%` | `5.6%` | `+5.47%` | `1.37` | `+3/-1` | `179/200 (0)` |

**Two causal findings govern `W8`:**
1. **WiSE-FT `merge_scale = 0.5` (`W_0 + 0.5 · ΔW`) is the decisive retention lever:** Halving merged displacement (`frob 2.96 → 1.30`) kept **91%** of compile-failure elimination (`34 → 24` vs. `34 → 23`), slashed `loss_on_pass` **4×** (`22.2% → 5.6%`), flipped `W:L` from `1.42:1` to **`3.0:1` (`9W / 3L`, `net = +6`, `+4.69 pp`, `p1 = 0.0730` on `N=128`)**, improved family breadth to `+5/-1`, and **cut total discordance in half (`22.7% → 9.4%`)**.
2. **`G0`-pass CE replay did NOT beat `zero_pass_cf` on aggregate `W/L`:** `G0`'s own passes already have `NLL = 0.012`, while `28` AdamW steps still inflated `frob` to `3.03`. Instead, scaling `DEV_TRAIN` to `384` tasks (`24`/stratum across all `16` `(family, sig)` strata, capping per stratum so no signature dominates) eliminates W7's `F02_sigB=0 / F03_sigA=0` blind spots without diluting the miss signal!

---

## 2. Exact `W8` Protocol & Controls

1. **Frozen Base & Unified Decode (`AGENTS.md §7.2`):**
   - Identical `Qwen/Qwen3-8B` BF16, `think = false` direct-code template, `max_prompt_tokens <= 1280`, `max_answer_tokens = 512`, `max_train_seq_len = 1808`, `uniform_batch_size = 16`, stop after Rust fence, raw token-ID checks (`151667`/`151668` = `0`, length stops `<= 5%`), bit-exact `16+8` full-151,936-vocab fresh-PID reload parity (`max_abs_logit_diff = 0.0`).
2. **Stage 1a-DEV (`0.0s` GPU):**
   - Generate `DEV_SMOKE (8)` + `DEV_TRAIN (384, 24/stratum across 16 strata)` + `DEV_GUARD (128, 8/stratum)` using completely fresh `w8_*_s24_r1` salts excluding ALL prior W7 + `DEV_GUARD_128` trial salts (`22` excluded salts). Verify `100%` refs (`520/520`), `12/12` exact red-team error codes, unified kill controls (`<= 25%` overall, `<= 35%` per family), `0` overlap. **`eval_fresh_generated = false`.**
3. **Stage 1b-1 (`~90s` worker-s):**
   - Live `G0` smoke on `DEV_SMOKE (8)` (`>= 2/8` and `<= 7/8`, `0` think, `<= 5%` len-stop) + `16`-seed high-entropy creative canary (`>= 15/16` unique) + `OOF_200` baseline (`>= 175/200`).
4. **Stage 2a (`DEV_TRAIN = 384`, 3 Parallel Spark Shards of `128` Tasks):**
   - `G0` greedy evaluation (`15%–70%` band) + 3-round feedback/anti-copy repair on misses.
   - Deterministic balanced selection over all eligible non-singleton verified repairs: up to **`exposed_max = 80`** (`exposed_min = 48` floor; per-stratum cap `= 6` across `16` `(family, sig)` strata, round-robin stratified so no single signature hijacks a family).
5. **Stage 2b (3 Matched Arms Trained in Parallel Across 3 Sparks, All at Frozen `merge_scale = 0.5`):**
   - **`arm_2_G1_verified`:** Selected `K ∈ [48, 80]` verified pure `G0`-miss self-recoveries (`3` epochs) interleaved within every `ga = 8` window with `REPLAY_SELF_16` (`[6 coding, 2 chat]` per step, zero chat-only steps!), `L24..=L35`, `r = 16`, `alpha = 32`, `lr = 2e-4 -> 2e-5`, `warmup_steps = max(1, floor(steps/10))`, `PCA_ANCHOR_36(16, 0.90)`, merged at **`merge_scale = 0.5` (`alpha_eff = 16.0`)**.
   - **`arm_3_G1_system2_ablated`:** Exact same prompts, schedule, hyperparameters, `PCA_ANCHOR_36`, and **`merge_scale = 0.5`**, replacing verified repairs with `G0` blind `T=1.0` drafts.
   - **`arm_4_G1_shuffled_placebo`:** Exact same schedule, `PCA_ANCHOR_36`, and **`merge_scale = 0.5`**, replacing verified repairs with complete Kuhn-matched non-panicking executed-`HID=14`-fail wrong targets from other tasks (`0` fixed points).
   - **Merge-fidelity & Install Gates (measured at `alpha_eff = 16.0`):** `rel_merge_err <= 0.25`, `miss_nll_drop_frac >= 0.20`, `exposed_install >= 0.30` (calibrated to `w7_orig s=0.5` observed `42.5%`!), `OOF_200` `0` gross losses across all 3 arms, plus `16+8` fresh-PID reload parity (`max_abs_logit_diff = 0.0`) on every frozen BF16 weight blob!
6. **Stage 2b-guard (Binding Pre-EVAL GO/NO-GO on Fresh `DEV_GUARD_128`):**
   - Run frozen `arm_1_G0_base` and `arm_2_G1_verified` on fresh disjoint `DEV_GUARD_128`.
   - **Binding GO Rule (ALL required to unlock Stage 1a-EVAL & Stage 2c):**
     - `net_diff >= +5` (`>= +3.91 pp`)
     - `loss_rate_on_g0_passes <= 0.12`
     - `OOF_200` `0` gross losses
   - Otherwise → immediate binding **`NO_ADVANCE_PRE_EVAL_GUARD`** closure (`0.0s` VAL spent, `eval_fresh_generated = false`).
7. **Stage 1a-EVAL (`0.0s` GPU, Strictly Post-2b-Guard) & Stage 2c (`EVAL_FRESH = 512`, Two-File Custody):**
   - Generate fresh `EVAL_FRESH = 512` (`384` matched + `128` OOD-struct, `64`/family), verify `512/512` refs, `12/12` red-team, kills `<= 25%/35%`, `0` overlap.
   - Evaluate all **4 arms** in **4 fresh OS PIDs** (parallelized across 3 Sparks), writing strictly separated two-file custody (`stage2c_summary.json` aggregate-only + SHA-256-pinned `stage2c_sealed_rows.json` via `wave_harness/custody.rs`).
   - Audit with `scripts/audit-wave.py`, `scripts/mneme-verify-wave.sh`, and independent fresh swarm auditor `auditor19`.

---

## 3. Power Analysis, Budget Caps & Decision Rules

### Exact Binomial Power (`EVAL_FRESH = 512`, One-Sided McNemar)
- Observed `w7_orig s=0.5` (`40` repairs, `+4.69 pp`, `W=7.0%`, `L=2.3%`, `3.0:1`): **`93.1%`** at `p1 <= 0.025`, **`86.7%`** at `p1 <= 0.01` (`E[W/L] = 36 / 12`, `net = +24`).
- Conservative larger-bank (`+5.5 pp`, `W=8.5%`, `L=3.0%`, `2.8:1`): **`95.6%`** at `p1 <= 0.025`, **`90.8%`** at `p1 <= 0.01` (`E[W/L] = 43.5 / 15.4`, `net = +28.2`).
- Target larger-bank (`+6.5 pp`, `W=9.5%`, `L=3.0%`, `3.2:1`): **`98.8%`** at `p1 <= 0.025`, **`96.9%`** at `p1 <= 0.01` (`E[W/L] = 48.6 / 15.4`, `net = +33.3`).

### Cumulative 3-Spark Worker-Second Budgets (`AGENTS.md §1`: Standard `<= 7,200s` DEV & `<= 7,200s` VAL)
- **DEV projected:** `Stage 1a-DEV (0s)` + `Stage 1b-1 (90s)` + `Stage 2a (3,180s)` + `Stage 2b (1,750s)` + `Stage 2b-guard (750s)` = **`5,770s <= 7,200s`** (`1.15×` launch gate = `6,635.5s <= 7,200s`; ~35 min wall-clock across 3 Sparks).
- **VAL projected:** `Stage 1a-EVAL (0s)` + `Stage 2c (4 × 512 = 5,440s)` = **`5,440s <= 7,200s`** (`1.15×` launch gate = `6,256.0s <= 7,200s`; ~30 min wall-clock across 3 Sparks).

### Binding `ADVANCE_TO_W9_G2` Gate (ALL Required on `EVAL_FRESH = 512`)
1. **Primary (`arm_2` vs. `arm_1`):** exact one-sided McNemar `p1 <= 0.01`, `net_diff >= +18` (`>= +3.52 pp`), Newcombe-Wilson 95% CI lower bound `> 0`, `loss_rate_on_g0_passes <= 0.10`.
2. **Causal Ablation (`arm_2` vs. `arm_3_system2_ablated`):** `net_diff > 0` AND `p1 <= 0.025`.
3. **Placebo Attribution (`arm_2` vs. `arm_4_shuffled_placebo`):** `net_diff > 0` AND `p1 <= 0.005`.
4. **Generalization & Non-Dominance:**
   - `EVAL_OOD_STRUCT (128)`: `net_diff >= 0`.
   - `unsolved_by_all_kills` subset: `net_diff >= +10` AND `p1 <= 0.025`.
   - Leave-one-family-out: `arm_2 vs. arm_1` stays `net_diff > 0` and `p1 <= 0.025` after dropping any single family `F01..F08`.
   - `OOF_200`: `0` gross losses across all 4 arms.
5. **Preregistered Diagnostics (Reported, Not Sole Veto per `AGENTS.md §2.1`):** per-family breadth (`pos/neg` out of `8`), compile-state McNemar (`non-running -> running` vs. reverse), and `pass | compile`.
6. **Binding Stop Rule:** One EVAL execution only (zero EVAL reruns). If `W8` finishes `VALID` without clearing `ADVANCE_TO_W9_G2`, record binding closure (`INCONCLUSIVE_UNDERPOWERED` / `NO_ADVANCE_VERIFIED_NULL` / `NO_ADVANCE_ABLATION_UNRESOLVED`) and do not rerun `EVAL_FRESH`.
