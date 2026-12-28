# Stage-0 Preregistration: Unattended 2-Epoch 3-Spark Parallel Self-Hosted Meta-RSI (`meta_epoch_023 → meta_epoch_024`)

- **Date:** 2026-12-28
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) (`lattice lint: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap by `data-lab audit-frontier-novelty`, expanded into disjoint parameterized variants (`3 DEV / 5 EVAL / 1 ANCHOR`), and solved strictly on `DEV` via `G_t` (`use_meta=True`) and matched-budget `frozen_G0` (`use_meta=False`).

## Delta From `meta_epoch_021 → meta_epoch_022` (`77a67fc4`)

1. **Powered Pure-Noble Held-Out EVAL (`RSI_EVAL_PER_FAMILY=5`):** Expands each of the `8` novel Noble v3 families into `9` deduplicated `(P_A, P_B)` variants (`3 DEV / 5 EVAL / 1 ANCHOR`), growing held-out `EVAL` from `n = 24` to **`n = 40`** (`<= 64` for certified Lean-4 CA `rsi_paired_gate`) with zero increase in DEV compute. Converts `ep21`-level per-slot lifts (`+2W:0L`, `p = 0.25`) into promotion-powered `+4W:0L..+6W:0L` (`p <= 0.031 < 0.05`).
2. **Native Lattice `Condition` Early-Exit Gate (`STOP_DEV_NO_REPAIR_GAIN`):** After `search-frontier`, if post-curation `g_next_fix_rows < 1` or `g_next_sft_rows < 2`, branch cleanly via native Lattice `Condition` (`search-repair-gate`) to `skip-train-no-repair-gain` (`val_gpu_secs = 0.0`, stale `train_epoch_receipt.json` & `blind_t3_lockbox_receipt.json` cleared, `eval_skipped = True`, `anchors_evaluated = 0`), STILL persisting promoted `M_{t+1}` / `K_{t+1}` and exposed frontier manifests in `ChampionState`.
   - *Cross-Epoch Reporting Disclosure:* Any pooled multi-epoch `G_next vs frozen_G0` tally MUST explicitly report `STOP_DEV_NO_REPAIR_GAIN` epochs alongside evaluated epochs rather than omitting them.
3. **Strict Pre-Lockbox `PROMOTE` Gate (`ready_for_lockbox`):** `eval-lockbox-gate` invokes single-use blind external Tier-3 lockbox (`open-ended-meta-ep-5+`) ONLY when `evaluate_cross_run_promotion_gate(..., lockbox_replay_refused=None).verdict == "PROMOTE"` (all `5/5` Berger IUT contrasts `p < 0.05`, `0` anchor losses, `0` think hits, `max_trunc_rate <= 0.05`, `new_adapters` non-empty).
4. **Budget-Safe Cluster-Specialist Cap (`max_sp <= 2`, max `5` LoRA jobs) & Honest Lockbox Timing:** Caps per-cluster specialists at `2` (`<= 5` LoRA jobs total: `<= 2 G_next + <= 2 frozen + 1 placebo`), keeping worst-case DEV strictly `<= 7,200s`, and records `elapsed_secs` on `blind_t3_lockbox_receipt.json` summed into `val_gpu_secs`.

## Frozen Runtime Parameters & Worst-Case Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_EVAL_PER_FAMILY=5`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=4`, `RSI_META_CANDIDATES=2`, `RSI_META_SCREEN_TASKS=4`, `RSI_META_VAL_TASKS=12`, `RSI_META_KERNEL_REPAIR_TURNS=5`, `RSI_LOCKBOX_COHORTS=4`, unified decode cap `4096`.
- **DEV Cap (`<= 7,200s` per epoch):** Non-train DEV (`4,160–5,006s` measured in `ep21–22`) + max `5` LoRA jobs (`~1,950s`) = **`6,110–6,956s <= 7,200s`**.
- **VAL + Lockbox Cap (`<= 7,200s` per epoch):** `n = 40` EVAL (`~2,120–2,540s`) + conditional T3 lockbox (`~1,800s`) = **`3,920–4,340s <= 7,200s`**.

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` anchor losses + `0` coding/chat regressions + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use Tier-3 lockbox `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.
- **Meta-Level `PROMOTE_META` (`M_3 → M_4`):** Fail-closed AST + sandbox + `>= +2W:0L` (`0` losses, `0` anchor regressions) on alternating-order `B = 1` paired DEV-Meta gate.
- **Kernel-Level Promotion (`K_t → K_{t+1}`):** `16/16` native CPU parity + formal `@pre`/`@post`/`@ct` verification + strict Pareto reduction in NSSA statements/branches/frame size via `rsi-noble-ca evolve-kernel`.

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) verified live across 138/138 nodes (ep17..ep22); kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
