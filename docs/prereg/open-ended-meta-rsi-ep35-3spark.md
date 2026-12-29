# Stage-0 Preregistration: Symmetric Annealed Repair Parity & 6-Turn `M_3 → M_4` Meta-Gate (`meta_epoch_035 → meta_epoch_036`)

- **Date:** 2026-12-29
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels + live inter-epoch Mneme Epistemic Audit (`workflows/mneme-epistemic-audit.ncl`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) chained with 8-node [`workflows/mneme-epistemic-audit.ncl`](../../workflows/mneme-epistemic-audit.ncl) (`lattice lint --strict: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`, `ChampionState.load(verify_files=True) == OK`, `history_len = 29`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap across all `63` prior exposed manifests by `data-lab audit-frontier-novelty`, expanded into `3` domain-diverse Noble families (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` and matched-budget `frozen_G0`.

## Delta From `meta_epoch_034` (`383b802f`, Driven Directly by Live Mneme ALBI Falsification)

1. **Symmetric Annealed-Repair Parity Gate (`RSI_META_REPAIR_MIN_GEN=4` in `open_ended_rsi_stage.py`):**
   - Live Mneme ALBI (`Vault 211`) falsified `has_cluster_specialist(X)` as a standalone cause and isolated `beats_frozen(X) :- repair_yield_at_least_frozen(X)` (`0` falsifications across 13 epochs), exposing that `M_3` (`meta_generation = 3`, promoted on the legacy 3-turn `meta_eval`) runs 6 identical `temp = 0.95` `rewrite_from_spec` turns on `E_EVAL_WRONG_RETURN`, yielding only `28` vs `41` (`-32%`) DEV repairs across `ep28..ep34`.
   - Without any human edits to `M_3`, `plan_repair_schedule` execution inside `search-frontier` is gated on `active_meta_gen >= RSI_META_REPAIR_MIN_GEN` (default `4`):
     - Under `M_3`, `G_next` uses the **exact symmetric annealed `(0.25, 0.65, 0.95, 1.08, 0.35, 1.08)` patch/rewrite schedule** as `frozen_G0` while keeping `M_3` active for `propose_frontier_strategy`, `select_and_weight_sft`, `select_warmstart_parent`, and `plan_training_recipe` — isolating the pure causal `G2 → G3` warm-start effect!
     - As soon as Nemotron autonomously evolves **`M_4` (`meta_generation_after >= 4`)** on the upgraded 6-turn `meta_eval`, `M_4`'s `plan_repair_schedule` activates automatically in the very same epoch.
2. **Upgraded 6-Turn `meta_eval` (`RSI_META_BUDGET_CALLS=6`) + DEV Repair Yield Context in `mneme_epistemic_brief` (`open_ended_meta_stage.py`):**
   - Aligns `meta_eval` (`propose-meta-mutation` & `eval-and-gate-meta`) to the real 6-turn repair budget (`RSI_META_BUDGET_CALLS=6`, keeping `RSI_META_VAL_TASKS=6` so runtime stays `<= ~650s`) and injects the strictly DEV-only aggregate 5-epoch repair yield (`g_next` vs `frozen_G0` fixes from `search_frontier_summary.json`, ZERO VAL/EVAL trajectories) into `dev_diag["mneme_epistemic_brief"]`.
3. **Deterministic Per-Epoch Mneme Audit Idempotency (`7063e0f8`):**
   - Inter-epoch `mneme-epistemic-audit.ncl` uses `--target-rev auto` and unique per-epoch cassette directories (`cassette_ep35`, `cassette_ep36`) so `ep35 → audit → ep36 → audit` executes cleanly unattended.

## Frozen Runtime Parameters & Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=2`, `RSI_META_CANDIDATES=1`, `RSI_META_SCREEN_TASKS=0`, `RSI_META_VAL_TASKS=6`, **`RSI_META_BUDGET_CALLS=6`**, **`RSI_META_REPAIR_MIN_GEN=4`**, `RSI_META_KERNEL_REPAIR_TURNS=3`, `RSI_LOCKBOX_COHORTS=4`.
- **Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL + conditional blind Tier-3 lockbox (`open-ended-meta-ep-5+`) per epoch (`ep34` DEV `4,578.6s`, VAL `1,083.5s` — `~2,600s` DEV headroom easily covers `+200s` for `RSI_META_BUDGET_CALLS=6`).

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.

`Upstream Friction: OnixResearch/lattice: InvalidExpressionSyntax lint/import mismatch -> FIXED in 917db0ba14e2; OnixResearch/cairn: cairn validate --help omits --mneme-check -> FIXED in d6ab58ae5852; OnixResearch/noble-lang: tools/noble-rust-to-nssa pruned in 09a813ea (existing binary preserved), local commits 627fc295..a5a50e32 unpushed awaiting explicit user permission; OnixResearch/mantle@f272cd97: mantle-build-contract defaults to tigerstyle & wrapper bypasses Nix-store rustc; kiln: aspen3 503 fleet_cluster_not_leader (expired britton-desktop Tailscale node key)`
