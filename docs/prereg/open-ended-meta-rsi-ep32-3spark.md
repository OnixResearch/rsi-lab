# Stage-0 Preregistration: Mneme-Guided Closed-Loop Epistemic Meta-RSI (`meta_epoch_032 → meta_epoch_033`)

- **Date:** 2026-12-29
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`) + live Mneme Epistemic Loop (`workflows/mneme-epistemic-audit.ncl`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) followed automatically by 8-node [`workflows/mneme-epistemic-audit.ncl`](../../workflows/mneme-epistemic-audit.ncl) (`lattice lint --strict: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`, `ChampionState.load(verify_files=True) == OK`, `history_len = 28`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap across all `61` prior exposed manifests by `data-lab audit-frontier-novelty`, expanded into `3` domain-diverse Noble families (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` (`use_meta=True`) and matched-budget `frozen_G0` (`use_meta=False`).

## Delta From `meta_epoch_030 → meta_epoch_031` (`acd6dc8d`, Driven by Live Mneme VOI `#1 + #2` & ALBI Rules)

1. **Fix `G_next` Turn-1 Blind-Patch Omission (`tools/nemotron-rsi/open_ended_rsi_stage.py`):**
   - Previously, `if turn > 1:` skipped `meta_sb.build_repair_feedback` and `Latest verifier error (turn 0)` on Turn 1, causing `G_next` (`use_meta=True`) in `patch` mode to miss Turn-0's compiler/verifier error while `frozen_G0` (`use_meta=False`) received the full error on Turn 1.
   - Now `G_next` receives `Latest verifier error (turn {turn - 1}): {last_err[:360]}` + `meta_sb.build_repair_feedback(...)` on **every** turn (`turn >= 1`, bounded `[:4000]` chars). Zero human edits to `M_3`!
2. **Symmetric Pure Single-Cluster Specialist Mode (`tools/nemotron-rsi/open_ended_rsi_stage.py`, Mneme ALBI Rule #1):**
   - Mneme ALBI induced `beats_frozen(X) :- has_cluster_specialist(X)` (`0` falsifications across 12 epochs) and `ep30` exposed cross-cluster row pollution when `len(g_slot_buckets) == 1` fell back to training a shared adapter on all mixed rows (4 Slot-8 + 2 orphan rows) while `frozen_s8` trained purely on Slot-8 rows.
   - Now BOTH `G_next` and `frozen_G0` symmetrically enter per-cluster specialist mode whenever `>= 1` new slot qualifies (`>= 2` rows) on pure-Noble frontiers (`>= 2` in multidomain mode), eliminating cross-cluster orphan contamination identically for both arms.
3. **Closed-Loop Read-Only Mneme Epistemic Brief Fed Into `M_t` (`open_ended_meta_stage.py` + `mneme_epistemic_bridge.py`, Mneme VOI `#2`):**
   - Injects compact, strictly aggregate `mneme_epistemic_brief` (ALBI Horn rules, Pearl causal confound notes, VOI `#1` intervention — ZERO VAL/EVAL trajectory rows) into `dev_diag` during `propose-meta-mutation`, and automatically executes `workflows/mneme-epistemic-audit.ncl` after `ep32 → ep33` completes so `M_3 → M_4` learns directly from live Mneme epistemic memory.

## Frozen Runtime Parameters & Compute Caps (`AGENTS.md §1`)

- Identical to `ep28..ep31`: `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=2`, `RSI_META_CANDIDATES=1`, `RSI_META_SCREEN_TASKS=0`, `RSI_META_VAL_TASKS=6`, `RSI_META_KERNEL_REPAIR_TURNS=3`, `RSI_LOCKBOX_COHORTS=4`.
- **Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL + conditional blind Tier-3 lockbox (`open-ended-meta-ep-5+`) per epoch (verified `ep28..ep30`: `4,771–6,002s` DEV, `1,242–1,457s` VAL).

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.
- **Post-Run Audit:** Execute `workflows/mneme-epistemic-audit.ncl` (`lab ingest`, `check-bounds`, `causal-audit`, `induce-rules`, `plan-experiments`) strictly on aggregate receipts.

`Upstream Friction: OnixResearch/lattice: InvalidExpressionSyntax lint/import mismatch -> FIXED in 917db0ba14e2; OnixResearch/cairn: cairn validate --help omits --mneme-check -> FIXED in d6ab58ae5852; OnixResearch/noble-lang: tools/noble-rust-to-nssa pruned in 09a813ea (existing binary preserved), local commits 627fc295..a5a50e32 unpushed awaiting explicit user permission; OnixResearch/mantle@f272cd97: mantle-build-contract defaults to tigerstyle & wrapper bypasses Nix-store rustc; kiln: aspen3 503 fleet_cluster_not_leader (expired britton-desktop Tailscale node key)`
