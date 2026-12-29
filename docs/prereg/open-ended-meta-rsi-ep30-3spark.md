# Stage-0 Preregistration: Zero-Delta Upgraded-Stack Replication (`meta_epoch_030 → meta_epoch_031`)

- **Date:** 2026-12-29
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) (`lattice lint --strict: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`, `ChampionState.load(verify_files=True) == OK`, `history_len = 26`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap across all `56` prior exposed manifests by `data-lab audit-frontier-novelty`, selected domain-diversely (`3` distinct Noble domains), expanded into disjoint parameterized variants (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` (`use_meta=True`) and matched-budget `frozen_G0` (`use_meta=False`).

## Delta From `meta_epoch_028 → meta_epoch_029` (`71c4da5e`)

- **Zero algorithmic delta in object-level or meta-level RSI code:** Pure replication of our winning `meta_epoch_029` configuration (`22/36 = 61.1%`, `+19W:1L p = 0.00002` vs `G_parent`/`G0_raw`, `+22W:0L p = 2.4e-7` vs `placebo_shuffled`, `+20W:0L p = 9.5e-7` vs `placebo_wrong_route`, `+3W:1L` vs symmetric `frozen_G0`, `5/5` Lean-4 CA admitted, `0.0%` truncation, `0/16` anchor losses) to test formal **`PROMOTE (G2 → G3)` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5`)**.
- **Upgraded OnixResearch Stack Verified Under Full 3-Spark Load (`3c1e74cf..2b09a4fd`):** `iroh 1.5.0`, unified `irpc 1.0.0`, rebuilt `noble@a5a50e32` (`noble-iroh-store.service` restarted cleanly, `rsi-noble-ca store-info` verified `mantle_store_ready`), `lattice@ac8b8e40+`, and live `.git/hooks/pre-commit` Lattice V5 DAG.

## Frozen Runtime Parameters & Worst-Case Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=2`, `RSI_META_CANDIDATES=1`, `RSI_META_SCREEN_TASKS=0`, `RSI_META_VAL_TASKS=6`, `RSI_META_KERNEL_REPAIR_TURNS=3`, `RSI_LOCKBOX_COHORTS=4`.
- **Empirical Timing Anchor (`ep28` & `ep29`):** `ep28` `DEV = 4,771.0s / VAL = 1,448.3s`; `ep29` `DEV = 5,121.6s / VAL = 1,456.9s` — both `~2,100–2,400s` under the `7,200s` DEV cap and `> 5,700s` under the `7,200s` VAL + conditional Tier-3 lockbox cap (`~1,500–2,000s` lockbox fits comfortably inside `<= 7,200s`).

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.
- **Statistical Disclosure:** `K_fam = 3` (`n = 12` EVAL variants per family); Vault Note 210 will report both `n = 36` counts and per-family breakdowns, plus any `STOP_DEV_NO_REPAIR_GAIN` epochs honestly.

`Upstream Friction: OnixResearch/noble-lang: tools/noble-rust-to-nssa pruned in 09a813ea (existing binary preserved), tools/noble-pack/Cargo.lock stale vs Cargo.toml, 7c8bad81 removed noble-witness-check export-option-b-ssa, local commits 627fc295..a5a50e32 unpushed awaiting explicit user permission; OnixResearch/lattice@ac8b8e40: src/shift_left/lint.rs filters InvalidExpressionSyntax out of diagnostics (Rising-Tide worker launching); OnixResearch/cairn@d2723533: cairn validate --help omits --mneme-check (Rising-Tide worker launching); OnixResearch/mantle@f272cd97: mantle-build-contract defaults to tigerstyle (RUSTC_BOOTSTRAP=1) and mantle-rustc-wrapper bypasses Nix-store rustc; kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host)`
