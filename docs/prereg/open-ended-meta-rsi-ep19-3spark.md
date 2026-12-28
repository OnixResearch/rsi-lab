# Stage-0 Preregistration: Full Self-Hosted 3-Spark Parallel Open-Ended Meta-RSI (`meta_epoch_019` → `meta_epoch_020`)

- **Date:** 2026-12-28
- **Regime:** `regime = "sleep_consolidation"` (authorized 2026-11-27; `teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched).
- **Workflow DAG:** `workflows/open_ended_meta_rsi_3spark.ncl` (23-node typed Lattice Nickel DAG powered by upstream `OnixResearch/lattice@5decafba` true parallel branch-frontier + `202b72c9` `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restore).
- **Backbone & Lineage:** `nemotron-3.5-lightning-30b-a3b-bf16` starting directly from `data/evidence/open_ended_rsi_v58/champion_state.json`:
  - Weight champion: `G2` (`v58` `WEIGHT_RSI_CONFIRMED` + blind lockbox)
  - Meta-program champion: **`M_3`** (`de1d5625…`, `meta_generation = 3`, promoted `+3W:0L` in `ep17`, defended `5 vs 4` OOS in `ep18`)
  - Noble runtime kernel champion: `skill_router_dot` Gen-1 (`37` NSSA stmts, ELF `53a5fdbc…`, `ce4e20b6…`)
  - Verified Mantle CA Store roots: `3,691`.

## 1. Root-Cause Fixes Unlocked From `ep17 → ep18` (Vault 203)

1. **Exact Train/Eval System-Prompt Parity (`open_ended_rsi_stage.py`):** Fixed `train_epoch_manifest.json` from Python-only `SS_SYSTEM_PROMPT` to `nv3.NOBLE_V3_SYSTEM_PROMPT` on Noble v3 SFT rows (matching `eval-epoch` and `v58`/`v59` bit-for-bit, unit-tested).
2. **100% Pure Parameterized Noble v3 Frontier (`RSI_MULTIDOMAIN=0`, up to `8` Noble families -> `24` DEV + `24` EVAL + `8` anchor_next):** Eliminates underspecified Qwen-3B Colab Python families (`0/12` unsolvable noise in `ep18`) while keeping `P_A`/`P_B` parameterization always active on Noble v3 families — doubling real solvable signal (`24/24` Noble tasks) and aligning 100% with the Noble v3 blind external `environment-lab` lockbox.
3. **Consolidation Convergence Floors (`v58`/`v59` parity):** Preserves `M_3`'s `plan_training_recipe` AST compatibility while enforcing proven convergence floors (`lr >= 1.8e-4`, `steps >= 7`, `epochs >= 3.0`, `grad_accum >= 2`) so conservative self-authored meta-programs cannot undertrain (`loss > 1.0`).
4. **Expanded AST Cap (`1,200 → 1,600`) & Targeted NSSA Compiler Hints:** Gives `M_3 → M_4` headroom for all 6 hooks (`ep18` had a `1,244`-node candidate rejected) and states exact baseline NSSA statement counts (`paired_gate: 73`, `evidence_tlv_crc: 75`, `skill_router_dot: 37`) to help `G_2` unlock Gen-1/Gen-2 compiled Noble runtime kernel promotions.

## 2. Controls, Caps, & Fail-Closed Stop Rules

- **Target Provenance:** `teacher_calls = 0`; strictly learner-generated + `noble-rust-to-nssa`-verified DEV trajectories (`0%` overlap with all prior exposed manifests & anchors).
- **Unified Decode Cap (`AGENTS.md §6.2c`):** `4096` tokens enforced uniformly across `open_ended_meta_stage.py` & `open_ended_rsi_stage.py` (`ep18` verified `0.0%` truncation).
- **Controls & Promotion Gates:** Identical to `ep17–ep18` (`G0_raw`, `G_parent`, `G_next`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`, rolling anchors `anchor_gen1_tier1` & `anchor_gen2_tier2`, Lean-4 CA `rsi_paired_gate`, conditional single-use blind external `environment-lab noble-nssa-t3-epoch` lockbox with 2nd-replay refusal).
- **Compute Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative worker-seconds per epoch; unattended 2-epoch zero-human-edit execution (`ep19` with `RSI_KEEP_FLEET_WARM=1` -> `ep20` with `RSI_KEEP_FLEET_WARM=0`) + unconditional `Merge("settled")` 3-Spark `vllm_dsv41` restoration.

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) verified live across 46/46 nodes in ep17->ep18; kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
