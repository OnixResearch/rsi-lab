# Stage-0 Preregistration: Deep-Family 3-Spark Parallel Self-Hosted Meta-RSI (`meta_epoch_026 → meta_epoch_027`)

- **Date:** 2026-12-29
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, pure `DEV` self-discovered trajectories) + self-hosted executable `MetaImproverProgram` (`M_3 → M_4`) + 4 parallel Noble runtime kernels (`skill_router_dot`, `paired_gate`, `q16_gemv_relu`, `evidence_tlv_crc`).
- **Orchestrator:** Typed 26-node Lattice Nickel DAG [`workflows/open_ended_meta_rsi_3spark.ncl`](../../workflows/open_ended_meta_rsi_3spark.ncl) (`lattice lint: PASS`, `Merge("settled")` unconditional 3-Spark `vllm_dsv41` restoration).
- **Target Provenance:** `G_t` (`v58` `G2` champion + `M_3` `de1d5625…`) autonomous Noble v3 frontier proposals compiled and verified by live `noble-rust-to-nssa`, audited for `0%` prior overlap by `data-lab audit-frontier-novelty`, selected domain-diversely (`3` distinct Noble domains), expanded into disjoint parameterized variants (`8 DEV / 12 EVAL / 2 ANCHOR`), and solved strictly on `DEV` via `G_t` (`use_meta=True`) and matched-budget `frozen_G0` (`use_meta=False`).

## Delta From `meta_epoch_024 → meta_epoch_025` (`d5eddc3b`)

1. **Deep Domain-Diverse Autonomous Skill Families (`3` Families × `8 DEV / 12 EVAL / 2 ANCHOR` = `24 DEV / 36 EVAL / 6 ANCHOR`):**
   - Replaces `8` shallow families (`3 DEV` each, starving each cluster LoRA to `0–2` repaired fixes) with **`3` deep domain-diverse novel Noble families** (`8 DEV` each = **`2.7×` higher verified training density per autonomous skill cluster at ZERO extra DEV search cost**, matching `v58`/`v59`'s winning per-cluster density!).
   - Router expansion aligns `k_new = 3` 1-to-1 with the `3` deep families (`Slots 8, 9, 10`), and each admitted cluster specialist (`max_sp <= 2`, max `5` LoRA jobs) is tested on `12` disjoint held-out EVAL variants (`36 <= 64` for certified Lean-4 CA `rsi_paired_gate`).
2. **Stage-0 Symmetry & Placebo Control Fixes:**
   - Fixed `build_cross_family_deranged_placebo` to emit `"placebo_deranged": True` (preventing `routed_skill_trainer.py` double-shift leakage on family boundaries) and accept strictly-DEV `fallback_donors` from other proposed frontier families so `donor_family_id != family_id` holds on `100%` of rows even when only `1` of `3` families solves on DEV.
   - Fixed `r_pl_shuf` slot-mounting symmetry in `cmd_eval_epoch` so `G_next`, `placebo_shuffled`, and `placebo_wrong_route` all activate strictly on `admitted_new_slots` (zero free wins on unadmitted slots).
3. **Unified Open-Ended Decode Cap Raised `4096 → 6144` (`DEFAULT_OPEN_ENDED_MAX_TOKENS = DEFAULT_META_MAX_TOKENS = 6144`):**
   - Eliminates `ep25`'s `4/40 (10.0%)` length cutoffs on hard autonomous Noble kernels while staying well inside `--max-model-len 16384`; trainer `max_seq_len` scales to `6144 + 2048 = 8192`, and raw-token length checking (`len(gen.token_ids) >= eval_max_tok`) is enforced alongside `finish_reason == "length"`. `CaEvalMemoCache` keys explicitly hash `max_tokens`, guaranteeing zero aliasing with prior `4096` entries.

## Statistical Disclosure: Within-Family Correlation (`K_fam = 3`)

- The `12` EVAL variants per family share the same algorithmic specification and vary `(P_A, P_B)` parameters, so outcomes within a family are positively correlated rather than strictly independent.
- Accordingly:
  1. `epoch_eval_receipt.json` logs aggregate **`per_family_contrasts`** (`wins`/`losses` per family, zero task rows), and Vault Note 207 will report both pooled `n = 36` counts AND per-family breakdowns.
  2. Single-epoch `EVAL` `5/5` sign-test passage (`p < 0.05`) is a **pre-lockbox screen**; independent cross-family generalization is adjudicated by the **blind single-use external `environment-lab` Tier-3 lockbox (`open-ended-meta-ep-5+`)** (and any `G2 → G3` promotion claim will explicitly state how many of the `3` families contributed wins).

## Frozen Runtime Parameters & Worst-Case Compute Caps (`AGENTS.md §1`)

- `RSI_MULTIDOMAIN=0`, `RSI_MAX_NOBLE_FAMILIES=3`, `RSI_DEV_PER_FAMILY=8`, `RSI_EVAL_PER_FAMILY=12`, `RSI_ANCHOR_PER_FAMILY=2`, `RSI_OPEN_ENDED_MAX_TOKENS=6144`, `RSI_FRONTIER_ATTEMPTS=36`, `RSI_META_ATTEMPTS=4`, `RSI_META_CANDIDATES=2`, `RSI_META_SCREEN_TASKS=4`, **`RSI_META_VAL_TASKS=8`**, **`RSI_META_KERNEL_REPAIR_TURNS=3`**, `RSI_LOCKBOX_COHORTS=4`.
- **DEV Cap (`<= 7,200s` per epoch):** Trimming `RSI_META_VAL_TASKS` (`12 → 8`) and `RSI_META_KERNEL_REPAIR_TURNS` (`5 → 3`) saves `~600–900s` cumulative worker-seconds, offsetting `+50%` decode headroom on long tails: `~3,500–4,200s` non-train DEV + max `5` LoRA jobs (`max_sp = 2`, `~2,000s`) = **`~5,500–6,400s <= 7,200s`**.
- **VAL + Lockbox Cap (`<= 7,200s` per epoch):** `n = 36` EVAL at `6144` tokens (plus 1-time `ep26` `6144`-cap anchor memo population) + conditional T3 lockbox (`~1,800s`) = **`~4,500–6,000s <= 7,200s`**.

## Promotion & Stop Rules

- **Object-Level `PROMOTE` (`G2 → G3`):** ALL `5/5` Berger IUT contrasts (`vs_parent`, `vs_g0`, `vs_frozen`, `vs_pl_shuf`, `vs_pl_wrong`) `wins > losses` & exact one-sided `p < 0.05` + `0` rolling Noble anchor losses (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 8/8`) + `max_trunc_rate <= 0.05` + `think_hits == 0` + blind single-use external Tier-3 lockbox (`open-ended-meta-ep-5+`) `replay_refused == True`, `in_family_net_vs_parent >= 0`, `ood_net_vs_g0 >= 0`. *(Note: live retention gating in open-ended epochs is rolling Noble anchors + blind T3 lockbox; `ret_coding_losses` and `oof_chat_losses` are not re-evaluated live in open-ended epochs.)*
- **Cross-Epoch Reporting:** Any `STOP_DEV_NO_REPAIR_GAIN` early-stop epochs are explicitly reported in pooled multi-epoch scoreboards alongside evaluated epochs.

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled (202b72c9) and true parallel branch-frontier/sibling shell execution (5decafba) verified live across 190/190 nodes (ep17..ep25); kiln: aspen3 503 fleet_cluster_not_leader due to expired britton-desktop Tailscale node key (using spark-e442 jump host); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
