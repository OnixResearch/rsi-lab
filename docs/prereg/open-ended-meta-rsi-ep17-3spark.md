# Stage-0 Preregistration: Full Self-Hosted 3-Spark Parallel Open-Ended Meta-RSI (`meta_epoch_017` → `meta_epoch_018`)

- **Date:** 2026-12-27
- **Regime:** `regime = "sleep_consolidation"` (authorized 2026-11-27; `teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched).
- **Workflow DAG:** `workflows/open_ended_meta_rsi_3spark.ncl` (23-node typed Lattice Nickel DAG powered by upstream `OnixResearch/lattice@5decafba` true parallel branch-frontier + `202b72c9` `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restore).
- **Backbone & Lineage:** `nemotron-3.5-lightning-30b-a3b-bf16` starting directly from `data/evidence/open_ended_rsi_v58/champion_state.json`:
  - Weight champion: `G2` (`v58` `WEIGHT_RSI_CONFIRMED` + blind lockbox)
  - Meta-program champion: `M_2` (`80f45dfd…`, `meta_generation = 2`, defended `5 vs 1` OOS in `ep16`)
  - Noble runtime kernel champion: `skill_router_dot` Gen-1 (`37` NSSA stmts, ELF `53a5fdbc…`, `ce4e20b6…`)
  - Autonomous frontier lineage: `302` cumulative verified families (`3,323+` Noble Mantle CA Store roots, `16` fresh Colab Pro families queued).

## 1. Evolving Self-Hosted Artifacts (All 3 Levels Simultaneously)

1. **Self-Hosted Meta-Code (`M_2 → M_3 → M_4`):** AST-sandboxed pure-Python `MetaImproverProgram` now governing **6 hooks**:
   - `propose_frontier_strategy(epoch_ctx)`
   - `build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)`
   - `select_and_weight_sft(solved_rows, turn0_rows, policy_ctx)`
   - `select_warmstart_parent(cluster_id, lineage_ctx)`
   - `plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls)` (now executed live inside `search-frontier` as well as DEV-Meta!)
   - **NEW:** `plan_training_recipe(train_ctx)` (bounded fail-closed consolidation hyperparameters: `lr in [5e-5, 3e-4]`, `steps in [4, 16]`, `kl_beta in [0.01, 0.15]`, `lora_rank == 16` / `lora_alpha == 32.0` pinned for rank-16 parent warm-start & daemon parity, `grad_accum in {1, 2, 4}`, `max_epochs in [1.0, 4.0]`).
2. **Self-Hosted Compiled Noble Runtime Kernels (`K_t → K_{t+1}` across ALL 4 kernels in parallel):**
   - `skill_router_dot`: stacked **Gen-1 (`37` stmts, `300B` text) → Gen-2** loaded directly from live Noble Mantle CA Store `rs_blob_blake3` (`K_1 → K_2`).
   - `paired_gate` (`@ct` constant-time statistical promotion gate): Gen-0 → Gen-1 (`0` secret branches enforced).
   - `q16_gemv_relu` (fixed-point INT4/Q16 GEMV+ReLU): Gen-0 → Gen-1.
   - `evidence_tlv_crc` (TLV evidence CRC): Gen-0 → Gen-1.
   - Every kernel candidate runs 8-turn scratch-CA Pareto repair in parallel (`Merge("all")`), then commits sequentially via `rsi-noble-ca evolve-kernel` requiring **100% native x86-64 ELF64 CPU differential parity + formal `@pre`/`@post`/`@ct` verification + strict Pareto dominance**.
3. **Self-Hosted Model Weights (`G_2 → G_3 → G_4`):**
   - Multi-domain autonomous frontier proposal (`54` attempts across Sparks 1 & 3 + Colab Pro Iroh CA gossip pool) gated by `data-lab audit-frontier-novelty` (`0%` overlap with all prior exposed specs & anchors).
   - Multi-turn self-repair search executed by `M_{t+1}` with unified decode cap (`4096` tokens, resolving `ep16`'s `2048`-token `max_trunc_rate = 0.125` defect), linted by `data-lab lint-noble-sft`, consolidated offline (`--network none`) on Spark 2 `nemotron-trainer-daemon` using `M_{t+1}.plan_training_recipe` + `select_warmstart_parent`.

## 2. Controls, Caps, & Fail-Closed Stop Rules

- **Target Provenance:** `teacher_calls = 0`; strictly learner-generated + compiler/sandbox-verified DEV trajectories (`noble-rust-to-nssa` + AST-sandboxed Python verifier).
- **Unified Decode Cap (`AGENTS.md §6.2c`):** `4096` tokens enforced by single-source-of-truth `resolve_open_ended_max_tokens()` across `propose-frontier`, `search-frontier`, `eval-epoch`, `CaEvalMemoKey`, and `eval-t3-lockbox` (unit-tested).
- **Mandatory Controls (Evaluated Same-Process via Hot-LoRA + Phase-2 CA Eval Memoization):**
  - `G0_raw` (untouched base), `G_parent` (`G2` champion), `G_next` (warm-started candidate), `frozen_G0` (matched-budget cold-start fork), `placebo_shuffled` (strictly cross-family deranged targets), `placebo_wrong_route` (strictly disjoint adapter routing), plus rolling prior-epoch anchors (`anchor_gen1_tier1`, `anchor_gen2_tier2`).
- **Meta-Promotion Gate:** `M_{t+1}` promotes (`PROMOTE_META`) ONLY on `>= +2W:0L` (`p <= 0.25`, `0` losses) on `20` disjoint DEV-Meta Noble v3 repair tasks + AST/sandbox determinism + Lean-4 CA `rsi_paired_gate`.
- **Object-Level Promotion Gate:** `G_{t+1}` promotes (`PROMOTE`) ONLY when `max_trunc_rate <= 0.05`, `think_hits == 0`, `0` anchor regressions, strict paired wins on all `5/5` contrasts, AND single-use blind external `environment-lab noble-nssa-t3-epoch` lockbox (`expected == {}`, 2nd replay refused) passes. Otherwise fail-closed `HOLD` (`0` blind lockbox calls wasted when `vs_parent` or `vs_frozen` or `max_trunc_rate` fails).
- **Compute Caps (Sprint 22+ 3-Spark GB10):** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative worker-seconds per epoch. Unconditional `Merge("settled")` 3-Spark `vllm_dsv41` restoration on completion or failure.
- **Zero-Human Multi-Epoch Chaining:** Run `meta_epoch_017` -> `meta_epoch_018` sequentially with zero human code edits between epochs (using `RSI_KEEP_FLEET_WARM=1` on `ep17` and `RSI_KEEP_FLEET_WARM=0` on `ep18` so `vllm_dsv41` always restores unconditionally after `ep18` or on any `ep17` failure!).

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) landed & verified live; kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
