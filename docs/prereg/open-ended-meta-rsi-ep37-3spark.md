# Stage-0 Preregistration: Compositional Tier-3 Frontier Stacking & Similarity-Gated Warm-Start (`meta_epoch_037 → meta_epoch_038`)

- **Date:** 2026-12-30
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels + live inter-epoch Mneme Epistemic Audit (`workflows/mneme-epistemic-audit.ncl`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) chained with 8-node [`workflows/mneme-epistemic-audit.ncl`](../../workflows/mneme-epistemic-audit.ncl) (`lattice lint --strict: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`, `ChampionState.load(verify_files=True) == OK`, `history_len = 31`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap across all `67` prior exposed manifests by `data-lab audit-frontier-novelty`, expanded into `3` domain-diverse Noble families (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` and matched-budget `frozen_G0` under symmetric annealed repair parity (`RSI_META_REPAIR_MIN_GEN=4`).

## Delta From `meta_epoch_035 → meta_epoch_036` (`c94608dc`, Driven Directly by `ep35–ep36` Controlled Isolation)

1. **Compositional Tier-3 Frontier Synthesis (`RSI_COMPOSITIONAL_TIER3=1` in `open_ended_frontier.py` + `open_ended_rsi_stage.py`):**
   - `ep35–ep36` proved that randomly sampled standalone kernels yield `G_parent == G0_raw` (`1/36` vs `1/36` in `ep35`; `21/36` vs `21/36` in `ep36`) and allow cold `frozen_G0` to saturate `24/24 (100%)` on simple families (`0W:0L` ceiling tie).
   - `COMPOSITIONAL_TIER3_HINTS` directs `propose-frontier` to synthesize 2-stage compositional Noble v3 kernels combining our verified `G1`/`G2` primitives (constant-time `/// @ct` branchless tag-selection + 2-pass framed TLV validation with negative error codes + Q8.8/Q16.16 fixed-point dot-product/ReLU + atomic 2-pass mutable slab commits) — mirroring `v58`/`v59`'s compositional Tier-2 over Tier-1 structure while still passing live `noble-rust-to-nssa`, stub-kill, and `data-lab` `0%`-overlap novelty gates.
2. **Similarity-Gated Warm-Start Parent Selection (`RSI_WARMSTART_MIN_COS=0.20` in `open_ended_rsi_stage.py`):**
   - Replaces blind fallback to `g2_c0` across all domains (which caused negative KL transfer on orthogonal `fixed_point_dsp` in `ep35`: `0/12` vs `6/12`!) with `select_similarity_gated_warmstart_parent`:
     - Computes mean cosine similarity between each new cluster's DEV rows and every trained prior slot (`0..router_k - 1`) in `exp_router`.
     - Warm-starts from the **exact highest-similarity prior specialist** (`g1_c1`, `g1_c2`, `g1_c3`, `g2_c0`, or `g2_c2`) whenever `best_cos >= RSI_WARMSTART_MIN_COS` (`0.20`), and initializes cleanly from `G0_raw` (`kl_anchor = G0_raw`) only when all prior specialists are orthogonal (`best_cos < 0.20`).
   - Records `slot_warmstart_diagnostics` transparently in `train_epoch_manifest.json`; `placebo_shuffled` retains its full warm-start from `parent_init` as the strictest possible causal control.

## Frozen Runtime Parameters & Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=2`, `RSI_META_CANDIDATES=1`, `RSI_META_SCREEN_TASKS=0`, `RSI_META_VAL_TASKS=6`, `RSI_META_BUDGET_CALLS=6`, `RSI_META_REPAIR_MIN_GEN=4`, **`RSI_COMPOSITIONAL_TIER3=1`**, **`RSI_WARMSTART_MIN_COS=0.20`**, `RSI_META_KERNEL_REPAIR_TURNS=3`, `RSI_LOCKBOX_COHORTS=4`.
- **Caps:** `<= 7,200s` DEV and `<= 7,200s` VAL + conditional blind Tier-3 lockbox (`open-ended-meta-ep-5+`) per epoch (`ep35–ep36` empirical: `4,903–5,849s` DEV, `1,101–1,283s` VAL).

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.

## Pre-VAL Amendment (`meta_epoch_037` DEV Proposer Catch → `meta_epoch_038 → meta_epoch_039`)

- `meta_epoch_037` exited cleanly at Node 9 (`09-propose`, `0` VAL/EVAL/lockbox touched) with `3/36` verified proposals (`E_PROP_REF_STATIC_OR_RUNTIME_FAIL: 13`, `E_PROP_FORBIDDEN_LOOP: 8`, `E_PROP_NO_RUST_BLOCK: 7`, `E_PROP_TRIVIAL_CONST_OUTPUT: 3`) because the initial 100%-rate 2-pass/negative-error-code `COMPOSITIONAL_TIER3_HINTS` triggered `while` loops and constant `-1` early returns on random byte buffers.
- Preserving `meta_epoch_037` untouched as a DEV proposer record, `COMPOSITIONAL_TIER3_HINTS` is tightened strictly to **single-pass bounded `for i in 0u64..n` 2-stage compositions** (no `while`, no early `return -1` validation traps) blended 50/50 (`idx % 2 == 0`) with classic domain prompts for `meta_epoch_038 → meta_epoch_039`. `select_similarity_gated_warmstart_parent` (`RSI_WARMSTART_MIN_COS=0.20`) and all evaluation/promotion rules remain unchanged.

`Upstream Friction: OnixResearch/lattice: InvalidExpressionSyntax lint/import mismatch -> FIXED in 917db0ba14e2; OnixResearch/cairn: cairn validate --help omits --mneme-check -> FIXED in d6ab58ae5852; OnixResearch/noble-lang: tools/noble-rust-to-nssa pruned in 09a813ea (existing binary preserved), local commits 627fc295..a5a50e32 unpushed awaiting explicit user permission; OnixResearch/mantle@f272cd97: mantle-build-contract defaults to tigerstyle & wrapper bypasses Nix-store rustc; kiln: aspen3 503 fleet_cluster_not_leader (expired britton-desktop Tailscale node key)`
