# Stage-0 Preregistration (v2 — Post-Adversarial Review & `G0` Live Smoke Verified): Phase-3c — Untouched-Base Verifier-Feedback Compositional Synthesis Self-RSI (`G0_raw -> G1 -> G2`)

- **Status:** Stage-0 v2 **PRE-GPU FREEZE READY** (all 8 MUST-FIX blockers from `p3c-rev-claude` / Claude Opus 5.5 High `#527` amended and coded; `G0` live smoke + cross-host A/A + same-prompt distinctness + Rust `compiler-lab` Cranelift parity + Rust `environment-lab @ e2a873d` 4-arm lockbox upgrade ALL VERIFIED)
- **Date:** `2026-12-03`
- **Regime:** `sleep_consolidation` (`--enable-experiment`, authorized `AGENTS.md §1`, `2026-11-27` amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust bundle untouched)
- **Scope Qualifier:** Dual-Spark `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` untouched public base checkpoint (`G0_raw`, zero prior `noble-ssa/0` SFT), pure from-scratch `noble-ssa/0` synthesis (`enable_thinking=False`, unified `max_tokens=768`), `teacher_calls = 0`, Lattice Nickel DAG orchestrated (`workflows/nemotron-phase3c-base-rsi.ncl` → `workflows/nemotron-phase3-seal-verdict.ncl`), Rust `data-lab` + `compiler-lab` + `environment-lab` + `research-lab` verified.

---

## 1. Pre-Freeze `G0` Live Smoke & Instrument Calibration (`AGENTS.md §7.2 & §7.3`)

Measured live on untouched public base `G0_raw` (`nemotron-3.5-lightning-30b-a3b-bf16`) before freeze commit:

| Invariant | Measured Result | Threshold | Status |
|---|---|---|:---:|
| Positive control (Python BitVec64) | `240 / 240` (`100.0%`) | `>= 80%` | PASS |
| Positive control (Rust `compiler-lab` Cranelift JIT) | `24 / 24` (`100.0%`, all 8 families × 3 tiers) | `100%` | PASS |
| Semantic spec & alpha-SSA uniqueness | `240 / 240` specs, `240 / 240` alpha-SSA | `100%` | PASS |
| Deterministic rule-kill control | `0 / 240` (`0.0%`) | `<= 25%` | PASS |
| `G0_raw` `P3C_DEV_GUARD` (`max_tokens=768`, `no_think`) | `8/48` (`16.7%`, `gb10-node-2`) / `9/48` (`18.8%`, `gb10-node-1`) | `[15%, 70%]` | PASS |
| Cross-host A/A noise floor (`gb10-node-1` vs `gb10-node-2`) | `1 / 48` (`2.08%`) | low noise | PASS |
| Think & answer truncation (`max_tokens=768`) | `think = 0.0%`, `answer = 0.0%–2.08%`, `0` `<think>` leaks | `<= 5%` | PASS |
| Same-prompt non-greedy distinctness (`8 × 4`, `T=0.35..0.80`) | `29 / 32` (`90.6%`) | `>= 90%` | PASS |
| Disjoint `HELD_OUT_RETENTION_24` (never in `P_null`) | `15 / 24` (`62.5%`, `0.0%` trunc) | measured | PASS |
| `OOF_36` (`P_null` anchor protection check) | `34 / 36` (`94.4%`, `0.0%` trunc) | measured | PASS |

---

## 2. Stage-0 v2 Amendments Addressing All 8 MUST-FIX Blockers (`#527`)

1. **Exact Optimizer-Step Parity (`--exact-steps` in `lora_trainer.py`, MUST-FIX #1):**
   - Added step-driven cycling `--exact-steps N` and `--forbid-train-truncation` (`max_seq_len = 2048`) to `tools/nemotron-rsi/weight_editor/lora_trainer.py`. Every Stage-B control (`frozen_G0_fork` and `placebo_fork`) cycles shuffled passes until `optimizer_updates == S_2` exactly and fails closed (`E_EXACT_STEPS_MISMATCH`) otherwise, with `assert truncated_train_records == 0`.
2. **2-Stage Matched `frozen_G0_fork` (MUST-FIX #2):**
   - Eliminates schedule, rank, LR, and `P_null` projection asymmetry completely:
     - **Stage A** of `frozen_G0_fork` IS `G1` (`nemotron-p3c-g1-clone`, identical Gen-1 weights, `S_1` steps, `lr=1e-4`, `P_null`).
     - **Stage B** of `frozen_G0_fork` trains from `G1` on `D2(G0_raw) + byte-identical G1_replay` for **exact `--exact-steps S_2`** (`lr=8e-5`, fresh `P_null`, identical rank/layers/WiSE-FT `merge_scale=1.0`).
     - Thus the **ONLY** causal variable between `G2` and `frozen_G0_fork` is who mined `P3C_DEV_RSI_G2`: `G1` (`D2(G1)`) vs immutable `G0_raw` (`D2(G0_raw)`).
3. **Disjoint Held-Out Retention (`HELD_OUT_RETENTION_24`, MUST-FIX #3):**
   - Added `tools/nemotron-rsi/held_out_retention.py`: 24 deterministic general-skill tasks (math, logic/bitwise, Python tracing, JSON, reasoning) **strictly disjoint from `build_chat_anchors_36()` and NEVER passed to `lora_trainer --anchors`**.
   - Retention gate requires **zero net regression (`>= baseline`) AND `<= 1` gross loss** on `HELD_OUT_RETENTION_24`, PLUS `0` gross losses on `OOF_36`.
4. **Explicit `G2 > G1` Gate (MUST-FIX #4):**
   - `decision-lockbox` requires `G2` to beat `G1` (`net_gain >= 0` overall AND exact one-sided McNemar `p1 < 0.05` on `P3C_EVAL_CONFIRM` or its Tier-3 stratum), plus reports `G1 vs frozen_G0_fork`.
5. **Tightened Placebo Control (MUST-FIX #5):**
   - `placebo_fork` starts from `G1`, keeps `G1_replay` **100% unshuffled and byte-identical**, and cyclically deranges **ONLY `D2(G1)`** targets within Tier-3, trained for exact `--exact-steps S_2` at `lr=8e-5`.
6. **Yield Floor Precondition (MUST-FIX #6):**
   - Requires `|D2(G1)| >= 8` unique verified Tier-3 records (`d2_g1_floor_ok`), else `decision-lockbox` fails closed to `hold` (`HOLD_STAY_DEV`) and preserves the blind lockbox unspent.
7. **Atomic 4-Arm Blind External `environment-lab` Lockbox (MUST-FIX #7, Rising Tide `environment-lab @ e2a873d`):**
   - Upgraded `OnixResearch/environment-lab` upstream (`e2a873d`, `166/166` Rust tests PASS) with additive `extra_arms` / `extra_arm_comparisons`.
   - One single-use blind lockbox session grades **`G0_raw` (root)**, **`G2` (candidate)**, **`frozen_G0_fork`**, AND **`G1`** against the exact same 48 sealed `envlab_*` tasks (refusing any 2nd replay!).
   - Note scope: `envlab_*` lockbox families are strictly disjoint from `p3c_*`, testing genuine out-of-family transfer. `WEIGHT_RSI_CONFIRMED` requires conjunctive lockbox pass (`G2 > G0_raw` `p1 < 0.05` AND `G2 > frozen_G0_fork` `p1 < 0.05` AND 2nd replay refused).
8. **Zero Hidden-Vector Feedback Leakage & Frozen Hyperparameters (MUST-FIX #8):**
   - During DEV mining (`P3C_DEV_RSI_G1`, `P3C_DEV_RSI_G2`), repair rounds `0..5` check **`public_vectors` ONLY (`hidden_vectors = ()`)**. The instant public passes, repair **stops immediately** and checks `hidden_vectors` ONCE (admitting if pass, discarding with `0` further retries if fail).
   - Exact attempt counts, prompt tokens, completion tokens, and `hidden_fail_after_public_pass_discarded` are logged on every mining stage.
   - All hyperparameters are frozen before Gen-1 mining: `G1` (`epochs=3, lr=1e-4, merge_scale=1.0`), `G2` (`epochs=3, lr=8e-5, merge_scale=1.0`), `frozen_G0_fork` & `placebo_fork` (`--exact-steps S_2, lr=8e-5, merge_scale=1.0`), `max_seq_len=2048`, `max_tokens=768`, `round_temps=(0.0, 0.35, 0.50, 0.65, 0.80, 0.90)`.

---

## 3. Splits, Orchestration & Compute Caps

- **Splits (`tools/nemotron-rsi/phase3c_synthesis_tasks.py`):**
  - `P3C_DEV_RSI_G1` (`64`: `16` T1 + `48` T2)
  - `P3C_DEV_RSI_G2` (`64`: `64` T3)
  - `P3C_DEV_GUARD` (`48`: `8` T1 + `24` T2 + `16` T3)
  - `P3C_EVAL_CONFIRM` (`64`: `16` T1 + `24` T2 + `24` T3)
- **Lattice DAG:** 15-node `workflows/nemotron-phase3c-base-rsi.ncl` invoking compiled Rust `data-lab audit-multigen-lineage` on all 3 training splits (`G1`, `G2`, `frozen_G0_fork`) + fail-closed `lockbox-condition` (`promote` → 4-arm Rust `environment-lab` blind lockbox; `hold` → `lockbox-held`), followed by 11-node `workflows/nemotron-phase3-seal-verdict.ncl` (`research-lab gate-rsi-campaign`).
- **Compute Caps (`AGENTS.md §1`, Sprint 22+):** `<= 7,200` cumulative worker-seconds DEV, `<= 7,200` cumulative worker-seconds VAL/lockbox, tracked continuously in `budget_ledger.json`.
