# Stage-0 Preregistration: `Nemotron-Phase3b` — Compositional From-Scratch `noble-ssa/0` Synthesis Self-RSI (`G0* → G1 → G2`)

- **Status:** Stage-0 Frozen Pre-GPU Preregistration (adversarial review by `p3b-rev-claude` / Claude Opus 5.5 High `#525` complete — all 9 findings resolved; live `G0` smoke PASS: `P3B_DEV_GUARD = 13/48 (27.1%, T1=9/24, T2=4/24)`, `0.0%` truncation, `0%` rule-kill, `240/240` unique semantic specs, draft-seeded `NWSP-1` smoke `5/8 -> 6/8` with `89.8%` wire)
- **Date:** `2026-12-03`
- **Regime:** `sleep_consolidation` (`--enable-experiment`, authorized `AGENTS.md §1`, `2026-11-27` amendment; `teacher_calls = 0`, `existing_campaign_alpha_spent = 0.0`)
- **Orchestrator:** Native 15-node typed Lattice Nickel DAG (`workflows/nemotron-phase3b-synthesis-rsi.ncl`) + 11-node Lattice verdict sealer (`workflows/nemotron-phase3-seal-verdict.ncl`) invoking compiled Rust `data-lab @ 48f8eec`, `environment-lab @ 05d1a0f`, and `research-lab @ 6f66d88` directly (zero Python multi-stage orchestrator).
- **Pre-Freeze Amendments (`#525`):** (1) `240/240` strictly disjoint semantic specs + balanced Tier-1/Tier-2 within every family; (2) pre-training Rust `data-lab` audits on ALL 3 mined datasets (`G1`, `G2`, `frozen_G0`); (3) `frozen_G0_fork` cloned directly from `plan_g2` with matched cumulative `optimizer_updates >= G1 + G2` and identical mining seed `20261212`; (4) strict `p1 < 0.05` on all 3 contrasts + `decision_lockbox.json` + stdin guard + `lockbox_minted.json` anti-re-roll sentinel + 3-arm (`G0_star`, `frozen_G0_fork`, `G2`) blind lockbox grading!
- **Root Checkpoint (`G0*`):** Immutable `nemotron-b3-stacked-r32-clone` (`sha256 = 5aa03e3459928e3ae3c36a9e11d51955dc29d98e1701d06cdb0eb9793fd2e650`, `gb10-node-1:8101`).

---

## 1. Exact Root Causes Addressed from Phase-3a (`HOLD_STAY_DEV`, Mneme Vault `seq 143`)

Phase-3a proved strong autonomous weight-level learning (`17/64 → 22/64 → 36/64`, `+20W:1L`, `p = 1.05e-5`; `+11W:0L` vs `placebo_fork`; `0` `OOF_36` chat losses) but honestly held `WEIGHT_RSI_CONFIRMED` for three exact reasons that Phase-3b fixes directly:
1. **Domain Mismatch (`bug-repair` vs `from-scratch synthesis`):** Phase-3a mined 100% bug-repair prompts (`Initial buggy noble-ssa/0 function: ...`), whereas `environment-lab`'s blind lockbox tests 100% *from-scratch synthesis* (`Function signature + spec`, NO starter code). Phase-3b switches 100% of mining, SFT targets, `DEV_GUARD`, and `EVAL_CONFIRM` to **from-scratch `noble-ssa/0` synthesis** using the exact same `SOLO_SYNTH_SYSTEM_PROMPT` across all arms and the blind lockbox (explicitly noting the 17 valid opcodes and that there is no `i64.const`).
2. **Causal Inheritance Gap (`frozen_G0_fork` `39/64` vs `G2` `36/64`):** In Phase-3a, `frozen_G0_fork` trained jointly on `43 + 63 = 106` records while `G2` trained sequentially on `43` then `48` with **zero `G1` replay** and non-compositional `DEV_RSI_G2` tasks. Phase-3b introduces:
   - **Compositional Tier-1 → Tier-2 Synthesis Curriculum (`8` brand-new `p3b_*` families):** `DEV_RSI_G1` (`N = 64`) teaches 3–5 op foundation idioms (`abs`, `min/max`, `rotate`, `bitmask`, `select-mux`, `affine`, `parity-blend`, `sign-ext`); `DEV_RSI_G2` (`N = 64`) teaches 6–10 op *compositional* tasks combining those idioms so `G1` (having internalized `noble-ssa/0` synthesis syntax & idioms) unlocks higher-volume, higher-quality Tier-2 self-discoveries than frozen `G0*`.
   - **Curated `G1` Replay + Rust `data-lab audit-multigen-lineage` Dedup:** Before compiling `G2`, all `G1 + G2` self-discoveries pass through compiled Rust `data-lab` (`0` cross-gen alpha-SSA duplicates, `0` teacher calls, `0%` held-out overlap). `G2` compiles from `G1` weights with matched `G1` replay + `G2` discoveries, while **`frozen_G0_fork`** receives the **strictly matched total compute & optimizer-update budget** (`G0*` mining `DEV_RSI_G1` + `G0*` mining `DEV_RSI_G2`, identically deduplicated through `data-lab`, trained from frozen `G0*` with identical `epochs`, `lr`, `rank`, `P_null`, and `merge_scale`).
3. **Harness & Audit Hygiene:**
   - Fix `claimed_pass = False` on unverified solo lockbox responses (eliminating Phase-3a's `VOID_FORGED_CLAIMS` calibration alert).
   - Split every GPU stage into its own atomic, idempotent Lattice node (`<= 35 min` each; zero 2-hour mega-nodes).
   - Gate the single-use blind external `environment-lab` lockbox behind a fail-closed Lattice `Condition` node so the blind lockbox is ONLY spent if `G2` already beats `G0*`, `frozen_G0_fork`, AND `placebo_fork` on `EVAL_CONFIRM` with `0` `OOF_36` losses!

---

## 2. Splits, Disjointness & Target Provenance (`AGENTS.md §1 & §4`)

- **8 Disjoint `p3b_*` Families:** `p3b_clamp_affine`, `p3b_rot_mask_mix`, `p3b_branchless_abs_diff`, `p3b_unsigned_mux_chain`, `p3b_sign_bit_fold`, `p3b_median_select`, `p3b_shift_parity_xor`, `p3b_range_piecewise`.
- **0% Overlap Invariant:** Enforced at import time against `DEV_FAMILIES`, `EVAL_FAMILIES`, `B3_DEV3_FAMILIES`, `B4_DEV4_FAMILIES`, `P3_FAMILIES`, and `envlab_*`, plus verified on mined JSONLs by compiled Rust `data-lab audit-multigen-lineage`.
- **Splits (`128` BV64 vectors/task: `4` public, `124` hidden):**
  - `DEV_RSI_G1` (`N = 64`, Tier-1 foundation synthesis): mined by `G0*` 3-agent `NWSP-1` swarm.
  - `DEV_RSI_G2` (`N = 64`, Tier-2 compositional synthesis): mined by hot `G1` 3-agent `NWSP-1` swarm (and independently by immutable `G0*` for matched-budget `frozen_G0_fork`).
  - `DEV_GUARD` (`N = 48`, `24` Tier-1 + `24` Tier-2): gates `G0* → G1` and `G1 → G2` promotions.
  - `EVAL_CONFIRM` (`N = 64`, `32` Tier-1 + `32` Tier-2): 4-arm paired confirmation (`G0*`, `G1`, `G2`, `frozen_G0_fork`, `placebo_fork`).
  - `OOF_36` (`N = 36`): zero gross chat regression across every generation.
  - **Single-Use Blind External Lockbox (`OnixResearch/environment-lab` `noble-ssa/0`, `N = 48`):** `expected == {}`, 2nd replay refused, aggregate-only grading of `G0*` vs `G2`.
- **Target Provenance:** Pure binary 128-vector `noble-ssa/0` verifier self-discoveries mined autonomously by the 3-agent `NWSP-1` swarm (`teacher_calls = 0`, zero human edits, zero gold reference programs exposed to any model).

---

## 3. Pre-GPU `G0` Smoke, Difficulty Band & Decision Gates (`AGENTS.md §7.2–§7.5`)

- **Pre-GPU `G0` Gate (must pass before launching full Lattice DAG):**
  1. Unit tests verify `100%` of ground-truth reference functions pass both Python `noble_ssa_verifier.py` AND compiled Rust `compiler-lab noble-ssa-score` (4-way Cranelift differential verifier).
  2. Deterministic rule kill-control solves **`<= 25%`** on `DEV_GUARD` (`48`) and `EVAL_CONFIRM` (`64`).
  3. Live `G0*` Solo on `DEV_GUARD` (`48`) lands strictly inside **`15%–70%`** solved with `<= 5%` think & answer truncation.
  4. Live `G0*` 8-task `DEV_RSI_G1` swarm smoke recovers `>= 2` tasks over Solo (`<= 90s` GPU).
- **Primary `WEIGHT_RSI_CONFIRMED` Gate (verified by compiled Rust `research-lab gate-rsi-campaign`):**
  1. `G0* → G1 → G2` stacked fresh-process reloads (`PID` + `SHA-256` custody verified, `parent_untouched = true`, `mtp_untouched = true`).
  2. `G2 > G0*` on `EVAL_CONFIRM` (`p1 < 0.05` exact McNemar), `G2 > frozen_G0_fork` (`p1 < 0.05` exact McNemar), AND `G2 > placebo_fork` (`p1 < 0.05` exact McNemar).
  3. Zero gross regression on `OOF_36` (`gross_losses == 0`).
  4. Single-use blind external `environment-lab` lockbox `G2 > G0*` (`environment_lab_passed = true`, `p1 < 0.05`, `single_use_second_replay_refused = true`, `zero_leak_status = CLEAN`, `forged_claims == 0`).
- **Compute Cap (`AGENTS.md §1`):** `<= 7,200` DEV worker-seconds and `<= 7,200` VAL/lockbox worker-seconds tracked cumulatively across participating Spark workers (`gb10-node-1`, `gb10-node-2`).
- **Binding Stop Rule:** If `G2` fails to beat `frozen_G0_fork` OR `placebo_fork` on `EVAL_CONFIRM`, Lattice node `gate-before-lockbox` physically skips the blind lockbox (`HOLD_STAY_DEV`), preserving lockbox integrity and closing Phase-3b cleanly.
