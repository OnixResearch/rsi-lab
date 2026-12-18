# Preregistration: `Nemotron-RepoFix-RSI-v3` (Sprint 75 Flagship Experiment — `v2`-Measured DEV Trim)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `gb10-node-1`, offline `--network none` `routed_skill_trainer.py` on `gb10-node-2`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v3.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/environment-lab`: native multi-file stateful Python repo blind lockbox `python-repo-t2` synced upstream at `cdd5880` (`c0808b8..cdd5880`, `46/46` lib tests, `0` clippy `-D warnings`).

## 1. Exact Motivation from `Nemotron-RepoFix-RSI-v2` (Vault Note `123`)

In `Nemotron-RepoFix-RSI-v2` (archived in `docs/vault/123-nemotron-repofix-rsi-v2-dev-gates-pass-budget-guard.adoc` and live Mneme `--scope project:rsi-lab`), **EVERY SINGLE DEV GATE PASSED END-TO-END**:
- **Stage A (`G0 → G1`):** `DEV_GUARD_32` jumped `18/32 (56.25%) → 26/32 (81.25%)` (**`+25.00 pp`, `9W:1L`, exact McNemar `p = 0.010742`**, `4/4` clusters admitted, `0.0%` truncations, `0` raw think hits, `0` chat/coding losses).
- **Stage B Search (`SAT_OK`):** `G1` jumped zero-shot `5/10 → 9/10 (+40 pp)` on unseen 2-file Tier-2 `quota_leases` and recovered `10/10 (100%)` on unseen 2-file `mvcc_compaction` (`23/40` total vs `20/40` `frozen_G0`).
- **Stage B Train + DEV Cluster Gate:** `g2_c0` (`loss = 0.0210`) and `g2_c3` (`loss = 0.0223`) both strictly upgraded on `DEV_CGATE_G2` (`g1_c1`, `g1_c2` retained).
- **Only Blocker:** Cumulative DEV stopped at `7,594.31s > 7,200.0s` (`+394.3s` over cap, failing closed cleanly with `0.0s` VAL spent and `0` lockbox consumed).

`v3` changes **ZERO Python or Rust code** and applies three exact `v2`-measured parameter trims saving `~1,050s` DEV (plus explicit `--exclude-manifest` exclusion of `v1` and `v2` EVAL splits on fresh `--base-seed 2027121888`):
1. `--g1-per-family 8 --g2-per-family 8` (`32` T1 + `32` T2 search tasks vs `40` + `40` -> saves `~480s` across `search_g1` + `search_stage_b`).
2. `--guard-max-workers 12` (vs `6` -> saves `~250s` in `gate_g1`, while `EVAL_CONFIRM` & `blind_lockbox` remain **100% bit-exact `B = 1`**).
3. `train-and-gate-g1 --max-steps 3 --lr 3.0e-4` (vs `4` steps -> saves `~250s` in `train_g1`).

## 2. Exact `v2`-Measured Budget Table (`DEV <= 7,200s`, `VAL + Lockbox <= 7,200s`)

| Pool / Stage | `v2` Measured | `v3` Parameter Change | `v3` Projected |
|---|---:|---|---:|
| DEV `search_g1` | `457.72s` | `10 → 8`/fam (`32` T1) | `~366s` |
| DEV `train_g1` | `1,433.08s` | `4 → 3` steps (`12` steps, `lr=3.0e-4`) | `~1,185s` |
| DEV `gate_g1` | `908.84s` | `guard_max_workers 6 → 12` | `~650s` |
| DEV `search_stage_b` | `1,951.85s` | `10 → 8`/fam (`32` T2 × `2` arms) | `~1,562s` |
| DEV `train_stage_b` | `2,365.79s` | Unchanged (`3` steps, `<= 8` jobs) | `~2,300s` |
| DEV `gate_stage_b` | `477.03s` | Unchanged (`w = 12`) | `~475s` |
| **DEV Total** | `7,594.31s` | **Total Trim: `-1,056s`** | **`~6,538s <= 7,200s`** |
| VAL `eval_stage_b` (`B = 1`) | *(unspent)* | `EVAL_TIER2_24` (dedup un-upgraded `c1,c2`) + `EVAL_TIER1_16` + probes | `~3,870–4,250s` |
| VAL `blind_lockbox` (`B = 1`) | *(unspent)* | `4` cohorts (`16` blind repos = `96` hidden scenarios/arm × `6` arms) | `~1,850–2,334s` |
| **VAL + Lockbox Total** | `0.0s` | **Hard cap `<= 7,200s`** | **`~5,720–6,584s <= 7,200s`** |

## 3. Binding Gates & Stop Rules

Identical to `docs/prereg/nemotron-repofix-rsi-v2.md` (zero gate changes): Stage-A `DEV_GUARD_32` (`p <= 0.05`, `>= +8.0 pp`, `>= 2` admitted clusters, `0` chat losses, `<= 1` coding loss, `trunc <= 5%`, `think == 0`), Stage-B `SAT_OK` (`G1` T2 Turn-0 `<= 0.70`, `>= 2` clusters with sufficient fixes), Stage-B `PROMOTE` (`G2` beats ALL `5/5` comparators on `EVAL_TIER2_24` at one-sided exact paired `p <= 0.05` with zero T1/OOD/chat/coding regression), and external **`WEIGHT_RSI_CONFIRMED`** on blind single-use `OnixResearch/environment-lab @ cdd5880` `python-repo-t2` (`0` forged claims, `0` leaked fields, verified `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
