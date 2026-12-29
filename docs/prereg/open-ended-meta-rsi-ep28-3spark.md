# Stage-0 Preregistration: Multi-Slot Converged Deep-Family 3-Spark Meta-RSI (`meta_epoch_028 → meta_epoch_029`)

- **Date:** 2026-12-29
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) (`lattice lint: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap by `data-lab audit-frontier-novelty`, selected domain-diversely (`3` distinct Noble domains), expanded into disjoint parameterized variants (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` (`use_meta=True`) and matched-budget `frozen_G0` (`use_meta=False`).

## Delta From `meta_epoch_026 → meta_epoch_027` (`8c3420cb`)

1. **Symmetric Multi-Slot Strong-Winner Preflight (`open_ended_multidomain.py`):**
   - Updates `select_admitted_slots_from_dev_preflight` (applied identically to BOTH `G_next` and `frozen_G0`) to co-admit `(wins > 0 and losses == 0)` OR high-ratio winners `(wins >= 3 and wins >= 3 * losses)` (e.g., `ep27`'s `+5W:1L` `g3_s8` alongside `+4W:0L` `g3_s10`), while still rejecting noisy (`+2W:1L`) and regressing (`wins <= losses`) slots.
2. **Symmetric `9`-Step Deep-Cluster Convergence (`RSI_MIN_TRAIN_STEPS=9`):**
   - Applies a symmetric `9`-step consolidation floor to ALL LoRA jobs (`G_next`, `frozen_G0`, and `placebo_shuffled`) — matching `6`-row and `8`-row dynamic step caps identically (`ceil(3.0 * 6 / 2) = 9`) so deep Noble specialists converge cleanly (`final_loss ~0.15–0.30` instead of `ep27`'s `g3_s10 loss = 0.661`) while staying safely under Node 15's `3600s` timeout and the `7,200s` DEV cap.
3. **Final Unified Decode Cap (`6144 → 8192`) + Bounded Repair Prompts + Early-Break Meta-Proposer:**
   - Raises `DEFAULT_OPEN_ENDED_MAX_TOKENS = DEFAULT_META_MAX_TOKENS = 8192` (`max_seq_len = 10240`, well inside vLLM `--max-model-len 16384`) and caps spliced prior code & feedback in multi-turn repair loops to `4,000` chars (`<= ~3,200` prompt tokens + `8,192` max output `<< 16,384`) to prevent vLLM HTTP 400 overflows while eliminating `ep27`'s `2/36 (5.56%)` tail cutoffs. `CaEvalMemoCache` hashes `max_tokens` (zero aliasing).
   - Fixes `open_ended_meta_stage.py` to break once `len(valid_cands) >= want_cands` when `--target-kernel ''` (parallel kernel nodes 3–6 handle all 4 kernels), saving `~450s` wasted DEV generation time.

## Statistical Disclosure: Within-Family Correlation (`K_fam = 3`)

- As in `ep26–27`, the `12` EVAL variants per family share the same specification and vary `(P_A, P_B)` parameters. `epoch_eval_receipt.json` logs aggregate `per_family_contrasts` (`wins`/`losses` per family, zero task rows); Vault Note 208 will report both `n = 36` counts and per-family breakdowns. Single-epoch `EVAL` `5/5` passage (`p < 0.05`) gates the blind single-use external `environment-lab` Tier-3 lockbox (`open-ended-meta-ep-5+`).

## Frozen Runtime Parameters & Worst-Case Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=8192`, `RSI_MIN_TRAIN_STEPS=9`, `RSI_FRONTIER_ATTEMPTS=36`, **`RSI_META_ATTEMPTS=2`**, **`RSI_META_CANDIDATES=1`**, **`RSI_META_SCREEN_TASKS=0`**, **`RSI_META_VAL_TASKS=6`**, `RSI_META_KERNEL_REPAIR_TURNS=3`, `RSI_LOCKBOX_COHORTS=4`.
- **DEV Cap (`<= 7,200s` per epoch):** Non-train DEV trimmed (`~180s` meta_prop + `~650s` meta_eval + `~314s` 4 kernels + `~350s` propose + `~1,100s` search + `~730s` preflight ≈ `~3,324–3,700s` incl. `8192` tail) + max `5` LoRA jobs × `9` steps (`~2,692s` at `ep27` speed / `~3,051s` at `ep26` speed) = **`~6,016–6,751s <= 7,200s`** (safely under Node 15 `3600s` timeout and `7,200s` DEV cap).
- **VAL + Lockbox Cap (`<= 7,200s` per epoch):** `n = 36` EVAL at `8192` tokens (`~2,400–2,700s` with `2` admitted slots + 1-time `ep28` `8192`-cap anchor memo population) + conditional T3 lockbox (`~1,500–2,000s`) = **`~4,000–4,700s <= 7,200s`**.

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`.
- **Cross-Epoch Reporting:** Any `STOP_DEV_NO_REPAIR_GAIN` early-stop epochs are explicitly reported in pooled multi-epoch scoreboards alongside evaluated epochs.

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) verified live across 242/242 nodes (ep17..ep27); kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
