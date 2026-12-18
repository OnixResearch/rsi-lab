# Sprint 22 Flagship Wave `W6` (Rev 4 — Single Authorized Post-1b VOID Fix): Calibrated Short-Output Rust Ladder (`RustLadder-8`) First-Order Weight Acquisition & Causal Transfer (`G0 → G1`)

- **Status:** Rev 4 (single authorized post-Stage-1b `VOID_BUDGET_EXCEEDED` root-cause fix before any `CALIB_64`, `DEV_TRAIN`, or `EVAL_FRESH` execution; Rev 3 Stage 1b measured `16/16` live positive control, `0/16` length-stop, `0` raw think tokens, `93.8%` distinctness, `179/200` OOF, `8.26s/step` LoRA, and bit-exact full-151,936-vocab reload parity on `16` full + `8` padded probes, while catching `384`-token parity decodes blowing the `90s` smoke cap and `2.14s/gen` live throughput projecting `9,955s > 7,200s` on `480/400` splits).
- **Rev 4 Surgical Fixes (anchored to live `gb10-node-3` `2.14s/gen`, `8.26s/step`):** (1) `reload_parity_decode_tokens = 8` + 1-batch `K=2` distinctness + 1-step `grad_accum=4` LoRA timing calibration (`<= 90s` active GPU smoke), (2) splits right-sized to `DEV_SMOKE = 16`, `CALIB_64 = 64` (exact 1 task/tuple across all 8 matched tuples), `DEV_TRAIN = 256` (`32`/fam, `max_misses = 192`, `min_disc = 112`, `exposed = 112`, `18` steps × `grad_accum = 8` = `112` coding + `32` replay), `EVAL_FRESH = 256` (`192` matched + `64` held-out = exact `16` batches of `16`, `eval_min_net_gain_tasks_gte = 10`), and (3) `preset 0/1/2` retain `extra_boundary_guards >= 1` (defeating `arm_0d` `0.0%` across all presets; `preset 1` simplifies `edge_rule_count = 1`, `preset 2` adds `extra_boundary_guards = 2`).
- **Single Executable Manifest (Source of Truth):** [sprint22_wave_w6_rust_ladder_spec.json](sprint22_wave_w6_rust_ladder_spec.json) (`format = rwkv-clm-wave-w6-spec/4`). Every threshold, split count, preset knob, arm rule, budget cap, and 13-verdict predicate is loaded strictly from this JSON manifest (`0` hardcoded threshold literals in Rust).
- **Regime, Target Provenance & Scope:** Default-off (`--enable-experiment`), `regime = "sleep_consolidation"`, `teacher_calls = 0`, `canonical_fallback_count = 0`, `optimizer_updates = 18` per trained arm (`54` across `arm_2`/`arm_3`/`arm_4` + `1` discarded Stage 1b timing step = `55` total), `existing_campaign_alpha_spent = 0.0`, `noble_repo_writes = 0`. **NO `WEIGHT_RSI_CONFIRMED` verdict and NO production promotion are available in Sprint 22**; passing `ADVANCE_TO_SPRINT23_G2` establishes eligibility for Sprint 23's causal `G1 → G2` recursion + blind single-use external `environment-lab` lockbox (`expected == {}`).

---

## 1. Exact Split Inventory, Executable Knob Presets & Sealed `EVAL_FRESH`

Active task count per frozen knob preset is **`960`** (`16 + 64 + 480 + 400`, with **`>= 2` semantic mutants/task → `>= 1,920` mutants**):

| Split | Total | Per Family (`8`) | Tuple Allocation (`[edge_rule_count, mixed_int_widths, state_depth]`) | Sealed / Lifecycle |
| :--- | :---: | :---: | :--- | :--- |
| `DEV_SMOKE` | `16` | `2` | `2` distinct matched tuples/family (preset-salted) | Stage 1b live smoke (`<= 90s` active GPU, `0/16` length-stop) |
| `CALIB_64` | `64` | `8` | Stratified shuffle of `8` distinct matched tuples/family (preset-salted) | Stage 1c disposable calibration; discarded forever after freeze |
| `DEV_TRAIN` | `480` | `60` | Exact `6` tasks × `10` matched tuples/family (preset-salted) | Stage 2a discovery + Stage 2b LoRA |
| `EVAL_MATCHED` | `320` | `40` | Exact `4` tasks × `10` matched tuples/family (preset-salted) | **Sealed until after Stage 1c freeze**; single-use in Stage 2c |
| `EVAL_OOD_KNOBS` | `80` | `10` | Exact `5` tasks × `2` held-out tuples (`[3,true,1]`, `[3,true,2]`)/family | **Sealed until after Stage 1c freeze**; single-use in Stage 2c |
| **`EVAL_FRESH` (total)** | **`400`** | **`50`** | `320` matched + `80` held-out (`96` family×knob cells total) | **Burned permanently on first Stage 2c decode** |

- **Executable Knob Presets (`knob_presets[0..=2]`):** Each preset controls within-tuple generator difficulty (`edge_complexity_tier ∈ {0, 1, 2}`, `extra_boundary_guards ∈ {0, 1, 2}`, `max_operand_scale ∈ {100, 1000, 100000}`) while keeping exact per-tuple quotas intact. Stage 1a-DEV asserts that presets 1 and 2 yield distinct task sets and measurably shift CPU reference difficulty (mean AST/token count). Stage 1c starts at `preset 0` (`max_attempts = 2`): in-band is exact integer **`16..=36` of `64`**; `k < 16` skips repair and transitions to `preset 1`; `k > 36` skips repair and transitions to `preset 2` (re-running Stage 1a-DEV + 1b on the new preset-salted DEV splits while keeping `EVAL_FRESH` sealed).
- **Short-Output, Zero-Overflow & Hygiene Bounds (Pre-GPU Rev 3.1 CPU Calibration):** `max_prompt_tokens <= 320`, `max_ref_tokens <= 260`, `max_answer_tokens = 384`, `max_train_seq_len = 720` (`320 + 384 + 16 = 720` → **mathematically 0% training sequence overflow even on maximal 384-token sampled targets**). Stage 1a verifies `0` normalized-spec duplicates, cross-template 3-word literal-masked Jaccard `< 0.55`, `0` 4-gram twins with `OOF_200`/`generic_chat_72`, and `0%` overlap with `data/campaigns` and `data/registry.jsonl` manifests.
- **Four Reproducible Kill-Controls (`<= 25%` overall AND `<= 35%` in every family, evaluated on DEV in Stage 1a-DEV and sealed `EVAL_FRESH` in Stage 1a-EVAL):**
  - `arm_0a`: Canonical typed zero/empty default return.
  - `arm_0b`: Exact `match` over 3 public example inputs falling back to typed default.
  - `arm_0c`: **Leave-one-task-out** signature-matched nearest-neighbor splice (`exclude_self_task_id = true` on `DEV_TRAIN` references in 1a-DEV; over the exact `154` `arm_2` exposed targets in 2c `arm_0c_live`).
  - `arm_0d`: Generator-aware knob/template enumerator (`B = 128` candidates/task given family, signature, prompt numeric literals, and 3 public examples, selecting first public-passing candidate).

---

## 2. Closed Discovery Arithmetic & Exact `154`-Task Matched Exposure

- **Discovery Math:** On `DEV_TRAIN (480)`, `G0 ∈ [16/64, 36/64] = [0.25, 0.5625]` yields `210..360` misses (`max_misses_searched = 320`, `40`/family with round-robin spillover). Stage 1c requires `calib_recovery_rate >= 0.50`, `calib_recovery_cp95_lo >= 0.35`, and `projected_dev_discoveries = round(min(320, 480 * (1 - calib_g0_rate)) * calib_recovery_rate) >= 190` (`>= 18.8%` margin above Stage 2a's **`min_verified_discoveries_total >= 160`** across `>= 6/8` families and `pre_train_target_nll >= 0.10`).
- **Exact `154`-Task Frozen Exposure Set:** Before constructing `arm_3` or `arm_4`, Stage 2b selects **exactly `154` unique verified discoveries** (deterministic family-balanced round-robin from the `D >= 160` pool) into `coding_slots = 154` (`+ 38` replay slots = `192` slots = `24` steps × `grad_accum = 8`, `80.2%/19.8%`):
  - **`arm_2_G1_verified`** (`eligible_for_sprint23_parent = true, lockbox_eligible = false`): Exact `154` verified solutions (canonical fenced + EOS). Install check evaluates fresh-reloaded `arm_2` on those exact `154` unique tasks (`>= 60%` greedy solve, `>= 25%` target-only NLL drop).
  - **`arm_3_G1_verifier_ablated`** (`promotable = false, eligible_for_sprint23_parent = false, lockbox_eligible = false`): Exact same `154` prompts using verdict-blind Round-0 sampled drafts (accidental passes kept; up to 2 purely syntactic closed-fence retries; if still unfenced, deterministically wrap raw body in canonical ` ```rust\n...\n``` ` + EOS, logging `fence_wrapped_fallback_count` and `identical_target_frac`).
  - **`arm_4_G1_shuffled_placebo`** (`promotable = false, eligible_for_sprint23_parent = false, lockbox_eligible = false`): Exact same `154` verified code bodies permuted by a seeded **within-family, within-exact-signature-class derangement** (`<= 2` canonical signatures/family; `0` fixed points; `fn` ident renamed to recipient; verified to fail recipient's `HID20`; any singleton stratum falls back to same-family swap and logs `singleton_strata_count`).
- **Repair Policy:** Round 0 + up to 3 repair rounds (`T = 0.70, top_p = 0.90, top_k = 20`): full `rustc` stderr including `help:` lines (`<= 1,200` chars) on compile fail, failing public example actual-vs-expected on public fail, or fixed non-leaking edge-case nudge when `PUB3` passes and `HID20` fails (zero hidden test values leaked).

---

## 3. Anchored Worker-Second Budget Table (All Paths Pass `1.15×` Launch Gate)

Anchored to Sprint 21 measured `gb10-node-3` batch-16 throughput (`118.6 tok/s`, `OOF_200 = 4.9s`, `PCA = 20.5s`, `load = 80–101s`, `merge = 56s`, `seq=512..640 grad_accum=8 ≈ 11.5s/step`). Conservative decode planning rate: `100 tok/s` at `115` mean tokens = `1.15s/gen`. All three Stage 2b trainings AND all four Stage 2c evaluations run on **canonical host `gb10-node-3`** (zero arm×host confounding), while Stage 2a discovery shards across all 3 Sparks.

| Stage | Workload | Active GPU (s) | Load / Save (s) | Total Worker-Secs |
| :--- | :--- | :---: | :---: | :---: |
| **1b Smoke** | `16` greedy + `32` sampled + `OOF_200` + 2-step LoRA + `16+8` parity | `78` (`<= 90`) | `182` | `260` (`<= 300`) |
| **1c Calib (att1 in-band)** | `64` G0 + `~96` repair gens | `185` (`<= 250`) | `80` | `265` |
| **1c Calib (worst 2-att + 1b re-run)** | `1b (260) + att1 G0-only (154) + 1b re-run (260) + att2 full (265)` | `415` | `524` | `939` (`1c <= 660`) |
| **2a Discovery (3 Sparks)** | `480` G0 + `~650` repair gens (`<= 320` misses) | `1,300` | `240` | `1,540` |
| **2b Consolidate (`gb10-node-3`)** | `PCA + REPLAY + 3×24-step LoRA + 3 merges + 1 fresh reload + 154 install + OOF` | `1,037` | `258` | `1,295` |
| **2c Eval (`gb10-node-3`)** | `4 × 400` EVAL + `4 × OOF_200` in 4 fresh OS processes (`uniform_batch_size = 16`) | `1,860` | `360` | `2,220` |

- **Launch Gate Verification (`spent + 1.15 × projected_remaining <= 7,200.0`, checked post-1b, post-1c, and pre-2c):**
  - 1-calib path: `525 + 1.15 × 5,055 = 6,338.3s <= 7,200.0s` (**`861.7s` slack**).
  - Worst-case 2-calib + 1b re-run path: `939 + 1.15 × 5,055 = 6,752.3s <= 7,200.0s` (**`447.7s` slack**).
  - Pre-2c check (after 2-calib + 2a + 2b): `3,774 + 1.15 × 2,220 = 6,327.0s <= 7,200.0s` (**`873.0s` slack**).

---

## 4. Statistical Endpoints, Verdict Scoping & Binding Stop Rules

- **Primary & Co-Primary Tests (`EVAL_FRESH N = 400`):** Exact McNemar (`p_2 < 0.05`, `p_1 < 0.025`, conditional Clopper-Pearson win-rate `p_win_ci95_lo > 0.50`, `net >= +12/400`), **Newcombe-Wilson Method 10** paired risk-difference 95% CI (`newcombe_ci95_hi_tasks` separating `FAIL_CLOSE` from `INCONCLUSIVE`), `96`-cell family×knob sign-flip permutation (`10,000` iters, `p_1 < 0.05`), unsolved-by-all-kills `net > 0`, **clean-`arm_1` subset** (`arm_1` fenced & non-length-stopped, one-sided McNemar `p_1 < 0.05`), breadth (`>= 5/8` pos, `<= 1/8` neg, all `8` LOFO `> 0`), non-vacuous OOD guard (`EVAL_OOD_KNOBS net >= 0` when `G0_OOD >= 4/80`), causal ablations (`arm_2 > arm_3` and `arm_2 > arm_4`, each `p_1 < 0.05`), and zero-net `OOF_200` retention (`net >= 0`, `gross_losses <= 4`).
- **Stage-Scoped `VOID` Discipline:** `length_stopped_gate_failed` (`0/16` in 1b; `<= 5%` in 1c/2a/2b/`arm_1`) and `forbidden_raw_think_token_count > 0` (`151667`/`151668` on raw token IDs) void ONLY on pre-burn stages or `arm_1` (child-arm violations in 2c grade as row-level `E_RUST_*` failures so child behavior can never void a burned `EVAL_FRESH`). `arm_1_oof_200_solved < 150` routes to `VOID_HARNESS_DEFECT`. Stage 2a checks `dev_train_g0_rate ∈ [0.15, 0.70]` before Stage 2b/2c. Breadth/LOFO/clean-subset misses when primary lift passes route to `INCONCLUSIVE_UNDERPOWERED` rather than falsely closing as zero lift.
- **Binding Stop Rules:** `EVAL_FRESH (400)` is single-use and permanently burned on first Stage 2c decode. Any `FAIL_CLOSE_*` OR `INCONCLUSIVE_UNDERPOWERED` closes Sprint 22 permanently (no rerun on `EVAL_FRESH`). Any `VOID_*` allows at most `1` root-cause fix + fresh revision/budget after Stage-0 sign-off. All 13 verdict paths and `arm_3`/`arm_4` builders are unit-tested on CPU fixtures in Stage 1a before `binary_sha256` freezes at Stage 1b.
