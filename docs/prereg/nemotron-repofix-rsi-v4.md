# Preregistration: `Nemotron-RepoFix-RSI-v4` (Sprint 75 — `v2` Winning Stage-A + `v3` Measured DEV Trims)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent`, offline `--network none` `routed_skill_trainer.py`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v4.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ cdd5880` clean on `main`).

## 1. Exact Delta vs `v2` (Vault Note `123`) & `v3` (Vault Note `124`)

- `v2` passed EVERY DEV gate (`+25.00 pp`, `p = 0.0107`, `4/4` clusters trained & admitted, `SAT_OK`, `g2_c0` & `g2_c3` strictly upgraded) at `7,594.31s` (`+394.3s` over `7,200s` DEV cap).
- `v3` proved `guard_max_workers = 12` (`788.5s`, `-120s`) and `train_g1 --max-steps 3 --lr 3.0e-4` (`61.0 s/step`, `-268s`), but trimming `g1-per-family` to `8` at `repair_temp = 0.55` under-mined `ledger_t1` (`1` row) and `mvcc_t1` (`2` rows) below `MIN_RECOVERED_MISSES_PER_CLUSTER = 3`, causing a clean Stage-A `STOP_DEV` (`0.0s` VAL).
- **`v4` (Zero Code Changes):** Restores `--g1-per-family 10` with Stage-A `search-g1 --repair-temp 0.80` (so all `4/4` clusters comfortably mine `>= 4` positives) while keeping `v3`'s three verified DEV trims (`--g2-per-family 8`, `--guard-max-workers 12`, `train_g1 --max-steps 3 --lr 3.0e-4`) and excluding `v1`, `v2`, `v3` EVAL manifests on fresh `--base-seed 2027121977`.

## 2. Exact `v2`/`v3`-Measured Budget Table (`DEV <= 7,200s`, `VAL + Lockbox <= 7,200s`)

| Pool / Stage | Measured Anchor | `v4` Projected |
|---|---|---:|
| DEV `search_g1` (`10`/fam, `temp=0.80`) | `v2`: `457.72s` | `~458s` |
| DEV `train_g1` (`4` × `3` steps, `lr=3.0e-4`) | `v3`: `433s + 12 × 61s` | `~1,165s` |
| DEV `gate_g1` (`guard_max_workers=12`) | `v3`: `788.50s` | `~788s` |
| DEV `search_stage_b` (`8`/fam T2, `temp=0.55`) | `0.80 × v2 (1,951.85s)` | `~1,562s` |
| DEV `train_stage_b` (`<= 8` jobs × `3` steps) | `v2`: `2,365.79s` | `~2,340s` |
| DEV `gate_stage_b` (`w=12`) | `v2`: `477.03s` | `~477s` |
| **DEV Total** | **`+410s` measured margin** | **`~6,790s <= 7,200s`** |
| VAL `eval_stage_b` (`B=1`, `EVAL_TIER2_24` + `EVAL_TIER1_16`) + `blind_lockbox --cohorts 4` | Live `24s`/T2, `16s`/T1 | **`~5,720–6,584s <= 7,200s`** |

## 3. Binding Gates & Stop Rules

Identical to `docs/prereg/nemotron-repofix-rsi-v2.md` / `v3.md` (zero gate changes): Stage-A `DEV_GUARD_32` (`p <= 0.05`, `>= +8.0 pp`, `>= 2` admitted, `0` chat / `<= 1` coding loss), Stage-B `SAT_OK`, Stage-B `PROMOTE` (`5/5` IUT `p <= 0.05` on `EVAL_TIER2_24`), and blind single-use external `OnixResearch/environment-lab @ cdd5880` `python-repo-t2` **`WEIGHT_RSI_CONFIRMED`**.
