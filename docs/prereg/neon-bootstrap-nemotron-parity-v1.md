# Stage-0 Preregistration: Neon-Bootstrapped Nemotron Weight Parity & Autonomous RSI Off-Ramp (`neon-bootstrap-nemotron-parity-v1`)

* **Status:** `PRE-GPU FROZEN ON MAIN (Stage-0 PASS, User Approved, 8/8 Prerequisites Verified, 160/160 Tests) — CLEARED FOR WAVE 0 LIVE SMOKE`
* **Date:** 2027-01-01
* **Clean-Room Boundary:** `MIT OR Apache-2.0` strictly; zero `AGPL-3.0` or external all-rights-reserved code copied or translated.
* **Strict Two-Regime Separation & Explicit Target Provenance (`AGENTS.md §1`):**
  * **Waves 1–2 — User-Authorized `regime = "teacher_bootstrap_distillation"` (Explicitly Non-RSI Teacher Distillation):**
    * `bootstrap_teacher = "gemini_neon"` (`teacher_calls > 0` explicitly counted and logged in every wave manifest; NEVER labeled "zero-teacher" or `sleep_consolidation`).
    * Uses a dedicated opt-in teacher-distillation corpus builder (`neon_bootstrap_corpus.py`, explicitly gated by `--regime teacher_bootstrap_distillation`) and **NEVER** weakens or bypasses `tools/nemotron-rsi/repair_diff_distill.py`'s fail-closed `E_TEACHER_CALLS_FORBIDDEN` (`teacher_calls == 0`) guard for `sleep_consolidation`.
    * All DEV training examples must pass real execution verification (AST + isolated `python3 -I` unit tests + live Spark 2 GB10 CUDA + `noble-rust-to-nssa`) with **`0%` scenario/seed/repo overlap** against every `VAL`, `LOCKBOX_ARENA`, and certification pool.
  * **Wave 3 (Off-Ramp) & ALL Evaluations — Strict `regime = "sleep_consolidation"` (`teacher_calls = 0` End-to-End):**
    * Every held-out `VAL`, `LOCKBOX_ARENA`, `HELD_OUT_RETENTION_24`, head-to-head parity eval vs Neon, and Wave-3 from-`G0` autonomous `G0 → G1 → G2` FrontierRSI campaign runs with **`teacher_calls = 0`**, `sidecar = null`, and identical decoding budgets across all arms.
  * **Campaign Isolation:** `0.0` existing-campaign `α` spent; production Harbor/Rust bundle `5c2461cf…` 100% untouched.
* **Compute Budget Cap (Sprint 22+ 3-Spark GB10 — Stage-Budgeted & Split Cleanly):**
  * Each **Bootstrap Training + Arena Wave (`workflows/neon_bootstrap_nemotron_3spark.ncl`)** is capped at **`<= 7,200s` cumulative worker-seconds DEV** (Spark 2 single-load multi-job LoRA train `~1,800s` + DEV verification `<= 1,800s`) and **`<= 7,200s` cumulative worker-seconds EVAL** (Arena `N=48` + Retention-24 across 4 arms `~3,600s` wall / `~5,400s` cumulative worker-seconds).
  * **Wave-3 Standalone From-`G0` FrontierRSI Certification (`workflows/frontier_meta_self_improve_3spark.ncl`)** runs as its own separate hash-locked manifest (not nested inside the Arena wave's budget!) under its own `<= 7,200s` DEV / `<= 7,200s` EVAL cumulative worker-seconds cap.

---

## 0. Mission & Why This Plan Exists

Our forensic audit ([Vault Note 225](../vault/225-forensic-audit-erratum-frontier-meta-target67-hold.adoc)) downgraded `meta_self_improve_target67_v1` to **`HOLD`** and isolated two distinct problems:
1. **Harness & governance defects** (seeding from hardcoded `G2` fixtures already at `68.03`, `seed=42` `100%` DEV/CERT overlap, unenforced `<= 5%` truncation cap, serving prefix-cache ordering bias, `MB3` missing 4 bugs in `M_1`, and zero `--model` LoRA selection in all 3 eval harnesses).
2. **Base-model weight capability gap:** Unadapted base `Nemotron-3.5-Lightning-30B-A3B` scored `0/4` on writing a Blackwell `sm_121` Triton FlashAttention kernel, hit `8–17%` truncation on multi-file Python repos, emitted sign/double-update bugs in systems code, and emitted 4 bugs in `M_1`.

**Mission:** Warm-start **`B0`** from our genuinely promoted `WEIGHT_RSI_CONFIRMED` Gen-2 champion **`bootstrap_v58_g2`** (`champion_state.json`, `manifest_sha256: 907b7ede…`) and execute **staged Neon-to-Nemotron BF16 LoRA weight-bootstrapping (`B0 → B1 → B2 → B3`)** on the 3-Spark DGX GB10 fleet until **standalone `Nemotron+B_k` (`teacher_calls = 0`)**:
1. **Holds its own head-to-head against `Neon`** on a **single-use, never-previously-seen `LOCKBOX_ARENA` (`N = 48`)** (`solve_rate(Nemotron+B_k) / solve_rate(Neon) >= 0.85`, with `Neon >= 75%`, `B0` in `15%–65%`, net gain `>= +15` pp over `B0`, pooled truncation `<= 5%`),
2. **Scores `>= 67.0 / 150` from `G0`** (never hardcoded `G2`) via stacked `G0 → G1 → G2` autonomous RSI (`teacher_calls = 0`, `min_rounds = 2`) on the hardened zero-overlap FrontierRSI L2/L3 suite, AND
3. **Maintains strict zero net regression** on `HELD_OUT_RETENTION_24` (`passed(B_k) >= passed(B0)` with `<= 1/24` paired loss) AND on the 16 promoted `bootstrap_v58_g2` Noble anchors (`anchor_gen1_tier1` + `anchor_gen2_tier2`).

---

## 1. Pre-GPU Mandatory Fixes (8 Hard Prerequisites Before Wave 0/1)

Zero GPU training or eval budget may be spent until all 8 prerequisites are implemented, unit-tested, and cleared by Stage-0 Adversarial Review:

1. **Strict `0%` DEV / Per-Wave `VAL` / Single-Use `LOCKBOX` Separation:**
   * Disjoint FrontierRSI seeds: `DEV_SEEDS = (101, 102, 103, 104)` for evolution vs `CERT_SEEDS = (9001, 9002, 9003)` for held-out certification.
   * Disjoint `12` DEV multi-file Python repos vs `12` unseen CERT multi-file Python repos (unit-tested `0%` task-ID, symbol, and normalized-AST overlap).
   * Non-dry-run single-use external lockbox manifest (`expected == {}`, 2nd replay refused) wired for final Wave-3 certification (`AGENTS.md §1` E4).
2. **Fail-Closed `<= 5%` Raw-Token Truncation & Strict Win Gate (`frontier_rsi_stage.py`, `frontier_rsi_spark_backends.py`):**
   * Compute length-stopped completions strictly from **raw generated token counts/IDs** (`completion_tokens >= max_tokens` OR `finish_reason == "length"`, `AGENTS.md §6(2)(b)`).
   * Enforce `truncation_rate <= 0.05` fail-closed inside `cmd_aggregate_and_gate` (`E_TRUNCATION_CAP_EXCEEDED` -> `promote = false`, `decision = HOLD`).
   * Verify unified decode cap (`max_tokens = 1536` or `2048` on multi-file repos so `<= 5%` truncation is genuinely achievable at `N = 12`, i.e., `0/12` truncated) during Wave-0 `<= 90s` live smoke.
   * Require strict net gain (`overall_score > frozen_g0_score`) and zero track tying `frozen_g0` with worse truncation.
3. **Clean From-`G0` Autonomous Starting Point (`frontier_meta_evolver.py`):**
   * Default `--init-gen G0` for all autonomous RSI runs so every point above `frozen_g0` (`~21 / 150`) is genuinely earned by the subject model (explicitly clarifying in reports that `l2_posttrain_data_synth` is in-context curriculum prompting, whereas weight-space post-training happens via `routed_skill_trainer.py`).
4. **De-Confounded `l3_serving_routing` Benchmark (`frontier_rsi_spark_backends.py`, `vllm_hot_lora.py`):**
   * Require **fail-closed HTTP 200** from `POST /reset_prefix_cache` on both Sparks 1 & 3 before EVERY arm (upgrade `_try_reset_prefix_cache` with `require_reset=True`, never silently accepting HTTP 404/405).
   * Run warmup *after* reset using a warmup prompt strictly disjoint from the 3 benchmark prefix families.
   * Run `N = 3` interleaved replicate sweeps (`[cand, g0, placebo]`, `[g0, placebo, cand]`, `[placebo, cand, g0]`) with fresh per-replicate salted prefixes, reporting median & IQR throughput + KV-cache hit rate.
5. **Dual Kernel Baselines (`eager` + `F.scaled_dot_product_attention`) (`frontier_rsi_spark_backends.py`):**
   * Keep frozen `DEFAULT_L2_L3_TRACK_SPECS` untouched (zero moving goalposts), while logging BOTH `speedup_vs_eager` (frozen spec metric) AND `speedup_vs_sdpa` (`torch.nn.functional.scaled_dot_product_attention`) on every Spark 2 GB10 kernel trial.
6. **Hardened Meta-Policy Gate (`MB3-v2`) & Clean Archive Error Tracking (`frontier_meta_evolver.py`):**
   * Expand `verify_meta_policy_candidate` with: (a) unequal-`attempts` mirror scenarios (`attempts=12` vs `attempts=2` with equal `mean_gain`, killing `mean_gain / attempts`), (b) non-tied `errored` scenario (`mean_gain > 0` on non-repair strategies, killing reversed tie-break & ignored `errored`), and (c) temperature sanity/monotonicity checks (`0.05 <= temp <= 0.85`; saturated tracks `score >= 105` must have `max(temps) <= min_low_score_temp`; untried strategies must have `temp >= 0.25`).
   * Never overwrite a valid incumbent's `last_error_code` with a rejected child's error code in `frontier_meta_archive.json`.
7. **Mandatory Live `G0 → G1 → G2` Stacking & External-Custody Mode (`workflows/frontier_meta_self_improve_3spark.ncl`):**
   * Enforce `--min-rounds 2` before `r1-target-gate` early exit can fire so `M_1` always executes live Round 2 (`G1 → G2`).
   * Support `RSI_EXTERNAL_CUSTODY=1` so nested/chained workflows never stop tunnels or restart `vllm_dsv41` mid-flight.
8. **Fail-Closed Explicit LoRA `--model` Selection Across All 3 Eval Harnesses (`B3` Fix):**
   * Thread explicit `--model` / `RSI_SERVED_MODEL` (verified present in `GET /v1/models`, fail-closed `E_MODEL_NOT_SERVED` if absent, NEVER silently falling back to `data[0]["id"]` base model!) through:
     * `tools/nemotron-rsi/held_out_retention.py` (`eval_held_out_retention_24(endpoint, *, model, max_workers=8)`)
     * `tools/nemotron-rsi/frontier_rsi_spark_backends.py` (`_probe_vllm_model` honoring explicit `served_model`)
     * `tools/nemotron-rsi/frontier_meta_evolver.py` (`default_llm_caller` honoring explicit `served_model`)
     * Both `workflows/frontier_rsi_l2_l3_3spark.ncl` and `workflows/frontier_meta_self_improve_3spark.ncl`.

---

## 2. Genuine Promoted Warm-Start (`B0`) & Verified `routed_skill_trainer.py` Config

* **Base Model:** `nemotron-3.5-lightning-30b-a3b-bf16` (`vllm/vllm-openai:v0.27.1` on Sparks 1 & 3, `--enable-lora --max-loras 8 --max-lora-rank 16`, `VLLM_SERVER_DEV_MODE=1`).
* **Genuine Promoted Warm-Start (`B0` from `bootstrap_v58_g2`, NOT `HOLD` `epoch_050_g3`):**
  * Verified promoted Gen-2 champion in `data/evidence/open_ended_rsi_v58/champion_state.json` (`manifest_sha256: 907b7edeb7bb34b4435b883670c3bfbc32ec358d5ba3f9962647b525eacc87a7`): 5 promoted rank-16 PEFT adapters (`g1_c1`, `g1_c2`, `g1_c3`, `g2_c0`, `g2_c2` under `$RSI_REMOTE_HOME/nemotron-rsi-work/noblev3_v58/adapters/`).
  * At Wave 0, materialize **`B0_v58_blend`** via `routed_skill_trainer.py:_load_blended_init_adapters` (exact equal-weight `0.2` rank-16 SVD blend of the 5 promoted adapters, `r=16`, `lora_alpha=32.0`, locked upper attention layers `[26, 33, 42]` + shared MoE experts `[27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]`), verify its SHA-256 on Sparks 1–3, and verify on `anchor_gen1_tier1 + anchor_gen2_tier2` (`16` tasks) + `HELD_OUT_RETENTION_24` against `Nemotron-Base` and single-adapter `g2_c2` before locking `B0` into `$RSI_REMOTE_HOME/nemotron-rsi-work/neon_bootstrap/B0_v58_blend/`.
* **Trainer (`Spark 2`, Single-Load Multi-Job Manifest in `tools/nemotron-rsi/routed_skill_trainer.py`):**
  * **Single 60 GB BF16 model load per wave** runs BOTH jobs sequentially inside ONE `routed_skill_trainer.py` invocation:
    1. `job_bk`: warm-start from `B_{k-1}` with **`kl_anchor_init_adapter = true`** (anchoring KL to `B_{k-1}`, NOT base `G0_raw`!), **`fail_on_truncate = true`**, **`max_seq_len = 4096`**, `lora_rank = 16`, `lora_alpha = 32.0`, `kl_beta = 0.03`, `weight_surgery_sweep` (`ortho_stack_b1.0` protecting `init_sd`), plus mandatory `30%` `B_{k-1}`-solved in-domain replay (incl. Noble anchors) + `15%` general chat replay (`OOF_36`, strictly disjoint from `HELD_OUT_RETENTION_24`).
    2. `job_placebo_bk`: matched-step, matched-hyperparameter negative control trained on fixed-point-free prompt/target derangement (strictly non-promotable).
* **Live Serving & Hot-Swap (`Sparks 1 & 3`):**
  * `tools/nemotron-rsi/vllm_hot_lora.py` syncs `B_k` & `placebo_B_k` (`~6.5 MB` each), verifies byte-exact SHA-256, hot-loads via `/v1/load_lora_adapter`, and calls fail-closed HTTP 200 `POST /reset_prefix_cache` before every evaluation arm.

---

## 3. Staged Off-Ramping Curriculum & Strictly Disjoint Pool Partition (`0%` Reuse)

To prevent adaptive holdout overfitting (`AGENTS.md §3`), **every pool is used AT MOST ONCE** across waves:

| Pool ID | Size | Used Strictly For | Overlap With Any Other Pool |
|---|---:|---|---|
| `DEV_W1` / `DEV_W2` | `~200` / wave | DEV execution-verified synthesis, training & Wave-2 residual error diagnosis (`DEV_DIAG`) | `0%` (strictly disjoint seeds, repo symbols, task hashes) |
| `VAL_W0` | `N = 48` (`12 × 4` domains) | Wave 0 baseline calibration (`Base`, `B0`, `Neon`) & difficulty-band gate | `0%` (never reused in W1/W2/W3) |
| `VAL_W1` | `N = 48` (`12 × 4` domains) | Wave 1 (`B0 → B1`) promotion decision (`Base`, `B0`, `B1`, `placebo_B1`, `Neon`) | `0%` (never reused in W2/W3) |
| `VAL_W2` | `N = 48` (`12 × 4` domains) | Wave 2 (`B1 → B2`) promotion decision (`B1`, `B2`, `placebo_B2`, `Neon`) | `0%` (never reused in W3) |
| **`LOCKBOX_ARENA`** | **`N = 48` (`12 × 4` domains)** | **Single-use final Wave-3 `NEMOTRON_PARITY_CONFIRMED` verdict ONLY** (refuses 2nd replay) | **`0%` (never inspected or touched before Wave 3)** |
| `HELD_OUT_RETENTION_24` + `v58_anchors_16` | `24 + 16` | Zero-net-regression retention guard (never trained on, never used in `OOF_36`) | `0%` vs `OOF_36` & DEV |

### Benchmark Authorship Provenance (Eliminating Circular Teacher Leakage, `B6`)
* **Strict separation between benchmark generation and teacher distillation:**
  * The `VAL_W*` and `LOCKBOX_ARENA` suites are generated by a **deterministic parametric Python/Rust benchmark generator** (`tools/nemotron-rsi/parity_arena_gen.py`, seeded with distinct cryptographic pool salts, clean-room AST/unit-test/CUDA/Noble verifiers, zero LLM-authored prompts/tests) — NOT authored by `gemini_neon`!
  * `gemini_neon` is ONLY permitted to read `DEV_W1` / `DEV_W2` prompts to produce execution-verified training completions/repairs. It NEVER sees `VAL_W*` or `LOCKBOX_ARENA` during training synthesis.

### Apples-to-Apples `Neon` Reference Evaluation Protocol (`B6`)
* Every pool (`VAL_W0`, `VAL_W1`, `VAL_W2`, `LOCKBOX_ARENA`) evaluates **`Neon`** under an exact, logged reference manifest:
  * **Exact Model ID:** `gemini-neon` (exact API/CLI model string pinned & hashed in `neon_reference_receipt.json`).
  * **Identical Constraints:** `tools = none` (zero web/shell/file/code-execution tools), identical system & user prompt, identical `temperature = 0.0`, identical `max_tokens` decode cap, single-shot (`retries = 0`), evaluated through the **exact same isolated verifier** (`python3 -I` / Spark 2 CUDA / `noble-rust-to-nssa`) as `Nemotron-Base`, `B0`, `B_k`, and `placebo_B_k`.
  * **DAG Integration:** Executed in dedicated Node `N10` (`eval-neon-reference`) or loaded from a pre-sealed SHA-256 `neon_reference_receipt.json` bound to that exact pool's SHA-256 manifest before `N12` (`emit-parity-scoreboard`) runs.

### Wave Progression & Multiplicity Control

| Wave | Regime (`AGENTS.md §1`) | DEV Corpus | `teacher_calls` (DEV / EVAL) | Eval Pool | Promotion Gate (Holm-Bonferroni / Exact One-Sided McNemar `α_wave = 0.025`) |
|---|---|---|---|---|---|
| **Wave 0** | `sleep_consolidation` (eval-only) | None | `0 / 0` | `VAL_W0` (`N=48`) | Difficulty band: rule kill `<= 25%`, `B0` in `15%–65%`, `Neon >= 75%`, `<= 90s` live smoke `PASS` |
| **Wave 1 (`B0→B1`)** | `teacher_bootstrap_distillation` | Execution-verified `DEV_W1` Neon corpus + `30%` `B0` replay + `15%` `OOF_36` | `> 0 / 0` | `VAL_W1` (`N=48`) | `B1 > B0` & `B1 > placebo_B1` (McNemar `p < 0.025`), pooled trunc `<= 5%` (`<= 2/48`) & per-domain `<= 1/12`, **zero net regression** on `HELD_OUT_RETENTION_24` (`<= 1/24` paired loss) & `v58_anchors_16` |
| **Wave 2 (`B1→B2`)** | `teacher_bootstrap_distillation` | Hybrid `DEV_W2`: standalone `B1` self-wins (`>= 40%`) + Neon critique/repair ONLY on `DEV_W2` failures | `< W1 / 0` | `VAL_W2` (`N=48`) | `B2 > B1` & `B2 > placebo_B2` (McNemar `p < 0.025`), trunc `<= 5%`, **zero net regression** on Retention-24 & `v58_anchors_16` |
| **Wave 3 (`B2→B3` Hand-Off)** | **`sleep_consolidation` (Pure RSI)** | Strictly `teacher_calls = 0` standalone `B2` from-`G0` FrontierRSI (`min_rounds=2`, `G0→G1→G2`) | **`0 / 0`** | **`LOCKBOX_ARENA` (`N=48`) + `CERT_SEEDS` FrontierRSI + External Lockbox** | **`NEMOTRON_PARITY_CONFIRMED`:** `solve_rate(B_final)/solve_rate(Neon) >= 0.85` (with `Neon >= 75%` & `>= +15` pp over `B0`), from-`G0` stacked `G2 > G1 > G0 >= 67.0/150`, trunc `<= 5%`, zero net retention regression, external lockbox pass |

---

## 4. Typed Lattice DAG Topology (`workflows/neon_bootstrap_nemotron_3spark.ncl`)

Each bootstrap wave (Wave 1 / Wave 2) runs as one clean, strictly acyclic **18-node Lattice Nickel DAG** (single Spark-2 model load for `B_k + placebo_B_k`, fail-closed `Condition` gates on seal & smoke, explicit `_hardware_lane_lock("spark13_vllm")` around Triton kernel generation, dedicated `Neon` reference node, zero nested custody teardown, and unconditional `Merge(Settled)` 3-Spark `vllm_dsv41` restoration):

```mermaid
flowchart TD
  N0["0: boot-3spark-fleet\n(Sparks 1&3 vLLM --enable-lora, Spark 2 freed)"] --> N1["1: seal-and-verify-b0\n(SHA-256 B0_v58_blend + 0% split-overlap audit)"]
  N0 --> N15["15: settled-custody\nMerge(Settled)"]
  N1 --> N2{"2: seal-gate\nCondition"}
  N2 -->|fail| N15
  N2 -->|pass| N3["3: g0-live-smoke-gate\n(<=90s GPU pos-ctrl>=80%, raw trunc<=5%, model check)"]
  N3 --> N4{"4: smoke-gate\nCondition"}
  N4 -->|fail| N15
  N4 -->|pass| N5["5: verify-dev-corpus\n(Verify DEV_Wk: AST+pytest+Spark2-CUDA+Noble)"]
  N5 --> N6["6: train-bk-and-placebo-spark2\n(Single 60GB BF16 load: B_k + placebo_B_k, kl_anchor_init=true, max_seq=4096)"]
  N6 --> N7["7: hotswap-adapters-sparks13\n(vllm_hot_lora SHA-256 sync + HTTP 200 /reset_prefix_cache)"]
  N7 --> N8["8: eval-arena-vllm-lane\n(Sparks 1&3: Python+Systems+Noble Arena + Retention-24 + v58_anchors_16)"]
  N7 --> N9["9: eval-arena-cuda-lane\n(vLLM kernel gen under spark13_vllm lock -> Spark 2 CUDA vs eager & SDPA)"]
  N7 --> N10["10: eval-neon-reference\n(Load/run sealed zero-tool Neon reference receipt on exact same VAL_Wk pool)"]
  N8 --> N11["11: join-wave-evals\nMerge(All)"]
  N9 --> N11
  N10 --> N11
  N11 --> N12["12: emit-parity-scoreboard\n(Paired McNemar, trunc<=5%, retention>=B0, parity ratio vs Neon)"]
  N12 --> N13{"13: wave-promotion-gate\nCondition"}
  N13 -->|promote| N14["14: freeze-bk-champion\n(Seal B_k SHA-256 + update wave lineage receipt)"]
  N13 -->|hold| N14b["14b: write-hold-diagnostics\n(Log DEV_DIAG error taxonomy only; zero VAL trajectories)"]
  N14 --> N15
  N14b --> N15
  N15 --> N16["16: restore-3spark-custody\n(Unconditional tunnels stop + vllm_dsv41 restore across 3 Sparks)"]
```

*(Wave 3's standalone from-`G0` FrontierRSI certification runs as its own separate hash-locked `workflows/frontier_meta_self_improve_3spark.ncl` invocation with `--init-gen G0 --min-rounds 2 --model B_final`, keeping both compute caps clean and avoiding nested custody teardown completely!)*

---

## 5. Binding Stop Rules (`AGENTS.md §2 & §6`)

1. **Difficulty-Band Gate (Wave 0):** Abort before spending Wave-1 training budget if deterministic rule kill-control `> 25%`, `B0` is outside `15%–65%`, or `Neon < 75%` on `VAL_W0`.
2. **Hard Raw-Token Truncation Gate:** Fail closed (`HOLD`, `E_TRUNCATION_CAP_EXCEEDED`) if pooled truncation `> 5%` (`> 2/48` on Arena, `> 0/12` on FrontierRSI, or `> 1/24` on Retention-24) or any Arena domain exceeds `1/12`.
3. **Strict Zero-Net-Regression Retention Gate (`AGENTS.md §1(3)(b)`):** Reject `B_k` (`HOLD`) if `passed(B_k) < passed(B0)` OR paired losses `> 1/24` on `HELD_OUT_RETENTION_24`, OR `passed(B_k) < passed(B0)` on the `16` promoted `bootstrap_v58_g2` Noble anchors.
4. **Placebo Control Gate:** Reject `B_k` (`HOLD`) if it does not strictly beat matched-budget `placebo_B_k` on `VAL_Wk` (one-sided exact McNemar `p < 0.025`).
5. **Single-Use Lockbox Enforcement:** `LOCKBOX_ARENA` and the external FrontierRSI lockbox refuse any 2nd replay (`E_LOCKBOX_REPLAY_REFUSED`).
6. **Compute Cap & Custody Enforcement:** Abort cleanly at `7,200s` DEV or `7,200s` EVAL cumulative worker-seconds per wave; `Merge(Settled)` unconditionally restores `vllm_dsv41` on all 3 Sparks (verified by live `lattice run` failure-custody test while `OnixResearch/lattice` `sim.rs` remains blocked).

---

## 6. Pre-GPU Checklist

- [x] Stage-0 Adversarial Preregistration Review (`PASS`, `0` blockers)
- [x] User Approval of Preregistration & Lattice DAG Design
- [x] All 8 Pre-GPU Audit & Harness Prerequisites Implemented & Unit-Tested (`160/160` passing, `0` regressions, Stage-0 Code Re-Audit `PASS`)
- [x] `lattice lint --strict`, `lattice sim --all-branches`, AND live `lattice run` failure-custody check clean on `workflows/neon_bootstrap_nemotron_3spark.ncl`
- [ ] `<= 90s` Pre-Freeze `G0` Live Smoke + Wave-0 `B0_v58_blend` Baseline & Difficulty-Band Gate `PASS`

---

## Campaign Governance Footer (`AGENTS.md §2.8`) & Upstream Friction

* **Campaign Ledger (`§2.8`):** `WEIGHT_RSI_CONFIRMED` (`v58`) + `PROMOTE` (`v59`) + `12/12` Stage-A streak + `M_3` undefeated `37/37` + `ep60` `evidence_tlv_crc` `K_0 -> K_1` hot-swapped + `ep62` (`v6` `0/SUCCESS`, `8,118` Mantle CA roots) + Vault Note 225 (`meta_self_improve_target67_v1` downgraded to `HOLD`) + Stage-0 Preregistration `neon-bootstrap-nemotron-parity-v1.md` revised (`B1–B9` & `W1–W6` addressed, `0s` GPU spent) | **Remaining `α`:** `0.0` existing-campaign `α` spent | **`no_advance_streak`:** `0` (production bundle `5c2461cf…` untouched).
* `Upstream Friction: OnixResearch/lattice: lattice sim --fail-at false-positive deadlock on multi-hop upstream failure inside Merge(All) branches (src/shift_left/sim.rs maps failure-cancelled downstream nodes to SimToken::Skipped instead of propagating SimToken::Failed; verified live lattice run executes restore-3spark-custody cleanly on r1-lane-spark2-opt failure) -> blocked from claiming OnixResearch/lattice by kiln-fleet iroh-secret.key permission gap on coordinator host; kiln-fleet CLI on coordinator host: cannot read iroh-secret.key (Permission denied) -> local host permission gap`
