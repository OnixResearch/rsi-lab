# Preregistration — `Qwen4-RoutedSkill-RSI-v13` (Sprint 72b: `v12` + `DEV_GUARD_40` Power Restoration + `pos_all_solved` C1 Parity + Blind `python-algo-t4` Lockbox)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v13`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v13.ncl` (16-node typed Lattice Nickel DAG, native `Condition` + `Merge(First)` gates)
- **Model & Fleet:** `Qwen/Qwen4-35B-A3B-FP8` (`model_arch = "qwen4_moe_fp8"`, 68 locked BF16 PEFT modules) across the 3-Spark DGX GB10 parallel fleet (`gb10-node-1` + `gb10-node-3` serving, `gb10-node-2` offline trainer; incumbent `vllm_dsv41` remains cleanly paused under active claim and will be restored immediately upon `v13` completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`temperature = 0.0`, `B = 1`, standard unified decode `rep_pen = 1.0`), `optimizer_updates >= 0` logged explicitly per adapter. Production Harbor/Rust bundle (`5c2461cf…`) strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a` [`python-algo-t4`], `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Motivation & Exact Delta from `v12` (`e0d42bfc`)

`Qwen4-RoutedSkill-RSI-v12` (Vault Note `118`) halted cleanly in Stage A DEV (`HOLD_STAY_DEV`, `DEV = 2,598.33s`, **`VAL = 0.0s`**, **`0` lockbox**, `instrument_ok = true`, `trunc = 0.0%`, `admitted_clusters = [1, 2, 3]`) before Stage B could even execute our `pos_all_solved = true` Cluster-1 qualification parity fix (`e0d42bfc`). Across all `52` DEV Tier-3 tasks (`dev_cgate_g1` + `dev_guard_32`), `v12`'s `G1` scored `+13W:4L (p1 = 0.0245)`, missing `p1 <= 0.05` strictly on the `24`-routed-task `DEV_GUARD_32` slice (`+7W:3L, p1 = 0.172`, with `C0` saturated at `8/8`).

**Single strictly-DEV sizing delta in `v13` (zero code changes, zero `VAL` changes):**
- Restore `--guard-per-family 8 -> 10` (`DEV_GUARD_40`: `30` routed tasks instead of `24`, matching `v10c` which passed `+18W:0L, p1 = 4e-6`), adding only `~+220s` DEV (`0.0s` added to VAL).
- Fresh `base_seed = 2027031300`, excluding all **`47`** prior EVAL manifests (including `v12`'s untouched manifest for strict zero-overlap hygiene).
- Every Stage-B, `EVAL_CONFIRM_56`, and `6`-cohort `python-algo-t4` blind lockbox parameter remains byte-for-byte identical to `v12` (`--repair-turns 4`, `--stage-b-pos-all-solved` with `pos_all_solved=True` C1 parity, symmetric `15` steps / `lr = 2.6e-4` / `kl = 0.035`, `EVAL_TIER4_24`).

## 2. Empirical `v11`/`v12`-Anchored Budget Table & Stop Rules

| Pool / Stage | `v11` / `v12` Actual | `v13` Sizing | Projected `v13` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_g1` | `802.3s` (`v11`) / `628.0s` (`v12`) | `48` T3 (`12/fam`) | `~700s` | — |
| `DEV: train_g1` | `695.9s` (`v11`) / `785.2s` (`v12`) | `3` × 8 steps | `~740s` | — |
| `DEV: gate_g1` | `1,299.1s` (`v11`) / `1,185.1s` (`v12`) | **`40` gd (`10/fam`)** + `20` CG1 | `~1,420s` | — |
| `DEV: search_stage_b` | `1,399.8s` (`v11`) | `40` T4, 4 turns | `~1,400s` | — |
| `DEV: train_stage_b` | `2,084.6s` (`v11`, `16` st) | `8–10` jobs × `<=15` st | `~2,090–2,180s` | — |
| `DEV: gate_stage_b` | `317.7s` (`v11`) | `16` CG2 | `~320s` | — |
| **Total `DEV`** | **`6,599.4s` (`v11`)** | — | **`~6,670–6,760s` (`~440–530s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_b` | `4,357.1s` (`v11`) | `EVAL_TIER4_24 + T3_16 + OOD_16` | `~4,100–4,550s` | **`<= 4,700s`** |
| `VAL: blind_lockbox` | `0.0s` (held) | `6` cohorts (`24` blind T4 tasks) | `~2,150–2,400s` | — |
| **Total `VAL + Lockbox`** | **`4,357.1s` (`v11`)** | — | **`~6,250–6,950s` (`~250–950s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v11`/`v12` (`HOLD_STAY_DEV` on Stage-A/B saturation fail; `HOLD` with `0` lockbox spend if any of the 5 Berger IUT contrasts `p > 0.05`, Tier-3/OOD/chat/coding regresses, or instrument gates fail; `WEIGHT_RSI_CONFIRMED` requires `PROMOTE` on `EVAL_CONFIRM_56` AND blind single-use `environment-lab python-algo-t4` [`6`-cohort / `24`-task / `384`-hidden-test] lockbox passing all 5 Berger IUT contrasts at `p <= 0.05`).
