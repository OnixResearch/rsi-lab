# Stage-0 Preregistration: Full Self-Hosted 3-Spark Parallel Open-Ended Meta-RSI (`meta_epoch_021` → `meta_epoch_022`)

- **Date:** 2026-12-28
- **Regime:** `regime = "sleep_consolidation"` (authorized 2026-11-27; `teacher_calls = 0`, `optimizer_updates >= 0` logged explicitly, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched).
- **Workflow DAG:** `workflows/open_ended_meta_rsi_3spark.ncl` (23-node typed Lattice Nickel DAG powered by upstream `OnixResearch/lattice@5decafba` true parallel branch-frontier + `202b72c9` `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restore).
- **Backbone & Lineage:** `nemotron-3.5-lightning-30b-a3b-bf16` starting directly from `data/evidence/open_ended_rsi_v58/champion_state.json`:
  - Weight champion: `G2` (`v58` `WEIGHT_RSI_CONFIRMED` + blind lockbox)
  - Meta-program champion: **`M_3`** (`de1d5625…`, `meta_generation = 3`, undefeated across `ep17–ep20`)
  - Noble runtime kernel champion: `skill_router_dot` Gen-1 (`37` NSSA stmts, ELF `53a5fdbc…`, `ce4e20b6…`)
  - Verified Mantle CA Store roots: `3,973`.

## 1. Root-Cause Fixes Unlocked From `ep19 → ep20` (Vault 204)

1. **Per-Cluster Specialist LoRAs (`open_ended_rsi_stage.py`, matching `v58`/`v59`):** Routes DEV SFT rows through `router_expanded_prelim.json` using exact raw DEV prompts (`raw_prompt_by_tid`, 100% train/eval routing parity) and trains dedicated per-cluster specialist LoRAs (`g{next_gen}_{epoch_id}_s{slot}` warm-started via `M_t.select_warmstart_parent`, and matched cold-start `frozen_{epoch_id}_s{slot}`) for up to `max_specialists = max(1, min(3, (16 - len(adapter_registry) - 1) // 2))` qualified new slots (`>= 2` rows each). Bounds total loaded adapters strictly `<= 12 <= 16` in `ep21` and `<= 15 <= 16` in `ep22` even if `ep21` promotes all `3` specialists! Eliminates cross-cluster interference across unrelated novel Noble families.
2. **100% Symmetric DEV Slot Preflight (`G_next` AND `frozen_G0`) + Non-Aliasing `CaEvalMemoCache` Digests:** Applies the exact same `select_admitted_slots_from_dev_preflight` strictly on `frontier_dev.jsonl` (`0%` EVAL peeking) to BOTH `G_next` (vs `G_parent`) AND `frozen_G0` (vs `G0_raw`), logs both `dev_slot_preflight`, `frozen_dev_slot_preflight`, and honest `dev_preflight_gpu_secs` (summed into `dev_gpu_secs_total`), and binds every served adapter's `CaEvalMemoKey` to its verified `adapter_model.safetensors` SHA-256 (namespaced fallback `adapter_name:manifest_sha256`) so distinct parent/specialist adapters never alias!
3. **Strict `<= 7,200s` DEV Budget Headroom:** Trims DEV stage overhead (`RSI_META_ATTEMPTS=4`, `RSI_META_CANDIDATES=2`, `RSI_META_SCREEN_TASKS=4`, `RSI_META_VAL_TASKS=12`, `RSI_META_KERNEL_REPAIR_TURNS=5`, `RSI_FRONTIER_ATTEMPTS=36`) saving `~1,750s` DEV per epoch while preserving exact `+3W:0L` (`p = 0.125`) zero-loss meta-gate power and `8`-family Noble expansion, keeping honest cumulative `dev_gpu_secs` (including `dev_preflight_gpu_secs` and up to `7` specialist training jobs) comfortably `<= 6,000s <= 7,200s`!

## 2. Controls, Caps, & Fail-Closed Stop Rules (`AGENTS.md §6`)

- **Target Provenance:** `teacher_calls = 0`; 100% pure parameterized Noble v3 (`RSI_MULTIDOMAIN=0`, up to `8` Noble families -> `24` DEV + `24` EVAL + `8` anchor_next), `NOBLE_V3_SYSTEM_PROMPT` exact parity, unified `4096` decode cap.
- **Controls & Fail-Closed Stop Rules:** `G0_raw`, `G_parent`, `G_next`, `frozen_G0`, `placebo_shuffled`, `placebo_wrong_route`, rolling anchors (`anchor_gen1_tier1`, `anchor_gen2_tier2`), Lean-4 CA `rsi_paired_gate`, conditional single-use blind external `environment-lab noble-nssa-t3-epoch` lockbox with 2nd-replay refusal. Promotion requires `max_trunc_rate <= 0.05`, `think_hits == 0`, `0` anchor losses, strict paired wins on all `5/5` contrasts, and blind lockbox pass; `0` positive passes triggers `VOID_HARNESS_DEFECT`. Pre-VAL Freeze committed on `main` strictly before GPU launch.
- **Compute Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL/lockbox cumulative worker-seconds per epoch; unattended 2-epoch zero-human-edit execution (`ep21` `RSI_KEEP_FLEET_WARM=1` -> `ep22` `RSI_KEEP_FLEET_WARM=0`) + unconditional `Merge("settled")` 3-Spark `vllm_dsv41` restoration.

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) verified live across 92/92 nodes (ep17..ep20); kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
