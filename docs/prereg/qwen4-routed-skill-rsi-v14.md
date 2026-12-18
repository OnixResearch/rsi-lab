# Preregistration — `Qwen4-RoutedSkill-RSI-v14` (Sprint 73: Final Time-Boxed Qwen4 Shot — `--repair-temp 0.95` + `DEV_GUARD_40` + `pos_all_solved` C1 Parity + Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v14`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v14.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Fleet:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules) across the 3-Spark DGX GB10 parallel fleet (`gb10-node-1` + `gb10-node-3` serving, `gb10-node-2` offline trainer; incumbent `vllm_dsv41` paused with explicit user authorization and to be restored immediately upon completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`, standard unified decode `rep_pen = 1.0`) for all Turn-0/guard/EVAL/lockbox scoring, `--repair-temp 0.95` strictly for multi-turn DEV repair search, `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) strictly untouched.
- **Time-Boxed Pivot Clause (binding):** This is the **final Qwen4 shot** before pivoting back to Nemotron (`G0 → G1 → G2 → G3` / frontier domains), win (`WEIGHT_RSI_CONFIRMED`) or hold.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a` [`python-algo-t4`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation & Exact Delta from `v13` (`a86482ed`)

Both `v12` (Vault Note `118`, `HOLD_STAY_DEV` on small `DEV_GUARD_32` `+7W:3L`) and `v13` (Vault Note `119`, Node-1 `VOID_HARNESS_DEFECT` `6/116 = 5.17%` trunc at `repair_temp = 1.25`) stopped cleanly in Stage A DEV with **`0.0s` VAL** and **`0` lockbox spend**, leaving our Cluster-1 parity fix (`e0d42bfc`) completely untested in Stage B.

**Single strictly-DEV search-temperature delta in `v14` (zero code changes, zero `VAL` changes):**
- Lower `--repair-temp 1.25 -> 0.95` identically across `prepare-corpus`, `search-g1`, and `search-stage-b` (keeping standard unified decode `rep_pen = 1.0`), curbing Qwen4 FP8 MoE's `temp = 1.25` runaway-loop truncation spikes while keeping `distinct_ratio >= 0.90` (`search_g1` and `search_stage_b` still hard-gate `trunc_rate <= 0.05` and `distinct_ratio >= 0.90`).
- Fresh `base_seed = 2027031400`, excluding all **`48`** prior EVAL manifests (including `v12` and `v13`'s untouched manifests for strict zero-overlap hygiene).
- Every `DEV_GUARD_40` (`--guard-per-family 10`), Stage-B (`--repair-turns 4`, `--stage-b-pos-all-solved` with `pos_all_solved=True` C1 parity, symmetric `15` steps / `lr = 2.6e-4` / `kl = 0.035`), `EVAL_TIER4_24`, and `6`-cohort `python-algo-t4` blind lockbox parameter remains byte-for-byte identical to `v13`.

## 2. Empirical `v11`/`v12`-Anchored Budget Table & Stop Rules

| Pool / Stage | `v11` / `v12` Actual | `v14` Sizing | Projected `v14` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `802.3s` (`v11`) / `628.0s` (`v12`) | `48` T3 (`12/fam`), `temp=0.95` | `~650–750s` | — |
| `DEV: train_g1` | `695.9s` (`v11`) / `785.2s` (`v12`) | `3` × 8 steps | `~740s` | — |
| `DEV: gate_g1` | `1,299.1s` (`v11`) / `1,185.1s` (`v12`) | `40` gd (`10/fam`) + `20` CG1 | `~1,420s` | — |
| `DEV: search_stage_b` | `1,399.8s` (`v11`) | `40` T4, 4 turns, `temp=0.95` | `~1,300–1,400s` | — |
| `DEV: train_stage_b` | `2,084.6s` (`v11`, `16` st) | `8–10` jobs × `<=15` st | `~2,090–2,180s` | — |
| `DEV: gate_stage_b` | `317.7s` (`v11`) | `16` CG2 | `~320s` | — |
| **Total `DEV`** | **`6,599.4s` (`v11`)** | — | **`~6,520–6,810s` (`~390–680s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `4,357.1s` (`v11`) | `EVAL_TIER4_24 + T3_16 + OOD_16` | `~4,100–4,550s` | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T4 tasks) | `~2,150–2,400s` | — |
| **Total `VAL + Lockbox`** | **`4,357.1s` (`v11`)** | — | **`~6,250–6,950s` (`~250–950s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v11–v13` (`VOID_HARNESS_DEFECT` on `trunc > 5%`, `think > 0`, or `distinct < 0.90`; `HOLD_STAY_DEV` on Stage-A/B saturation fail; `HOLD` with `0` lockbox spend if any of the 5 Berger IUT contrasts `p > 0.05`, Tier-3/OOD/chat/coding regresses, or instrument gates fail; `WEIGHT_RSI_CONFIRMED` requires `PROMOTE` on `EVAL_CONFIRM_56` AND blind single-use `environment-lab python-algo-t4` [`6`-cohort / `24`-task / `384`-hidden-test] lockbox passing all 5 Berger IUT contrasts at `p <= 0.05`).
