# Preregistration: `Nemotron-NobleV3-RSI-v2` (Sprint 76 v2 — Chat-Template-Aligned Noble v3 Verified Systems Kernel RSI)

- **Date:** 2026-12-18
- **Status:** `STAGE0_APPROVED_FROZEN`
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `spark-6d1b`, offline `--network none` `routed_skill_trainer.py` on `spark-a0a0`)
- **Orchestrator:** Typed 16-node Lattice Nickel DAG (`workflows/nemotron-noblev3-rsi-v2.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/noble-lang: added eval-json CLI, structured early return, if-expressions, lexical shadowing, and fixed Rust unary ! bitwise-NOT miscompilation on integers -> aa3eb9c5, c0974be9, 0a4f5b67, 65aab001, 4a8db495 (26/26 tests pass); OnixResearch/environment-lab: added native blind single-use noble-nssa-t2 lockbox, prompt footer sync, and synced 2-vault atomic StoreWorld noble_slab_batch -> ed919ef, 5165938, 435938f (47/47 unit + all integration tests pass)`.

## 1. Scientific Hypothesis & Targeted Upgrades Over `v1` (Vault Note `128`)

`Nemotron-NobleV3-RSI-v1` (Vault Note `128`, Mneme seq `352`) passed Stage A cleanly on real Noble v3 kernels (`DEV_GUARD_32: 12/32 → 17/32, +15.63 pp, 5W:0L, p1 = 0.03125`, `0` chat/retention losses) and stopped cleanly at `cluster_gate_g2` (`HOLD_STAY_DEV`, `0` held-out VAL calls, `0` lockbox calls). DEV-only probing isolated three exact root causes that `v2` fixes prospectively:

1. **Exact Nemotron Train/Serve Chat-Template Alignment (`tools/nemotron-rsi/routed_skill_trainer.py` & `routed_skill_v4_stage.py`):**
   - `v1` logged `"chat_template_applied": false` for `nemotron_moe_surgical`, training LoRA weights on raw `p_text + "\n" + c_text` without `<|im_start|>system\nNOBLE_V3_SYSTEM_PROMPT...<|im_start|>assistant\n<think></think>` or `<|im_end|>`.
   - `v2` sets `"use_chat_template": true` in both Stage-A and Stage-B manifests, verified byte-exact against vLLM serving (`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False) + c_text + "<|im_end|>"`, unit-tested in `tests/test_noble_v3_rsi.py`), and trains for `5` Stage-A steps / `4` Stage-B steps (`grad_accum = 2`, `lr = 2.4e-4`, `kl_beta = 0.05`, `--replay-t1-ratio 1` → `1.0–1.6` realized epochs on `5–10` per-cluster solves).
2. **Concise 2-Vault Atomic StoreWorld `state_ledger` (`noble_t1_slab_op` → `noble_t2_slab_batch`, synced upstream to `OnixResearch/environment-lab @ 435938f`):**
   - Keeps exact StoreWorld `&mut [u8]` atomic rollback semantics (credit, debit+fee, cross-vault transfer, `seq`, `fee_pool`, `applied`, `checksum`) in a 48-byte 2-vault state buffer (`b0@0, b1@8, seq@16, fee_pool@24, applied@32, checksum@40`) instead of 4-way unrolled branches (`0/38` solves in `v1`).
   - Live smoke (`task-4005`): `noble_t2_slab_batch` jumped from `0/12 (0%)` in `v1` to **`2/2 (100%)` on Turn 1** (`18/18` vectors each, `69.4s` wall).
3. **Budget-Hardened DEV (`<= 7,200.0s`) & Early Fail-Closed Guards (`_enforce_dev_budget_cap`):**
   - `--g1-per-family 10 --g2-per-family 8 --guard-per-family 6 --repair-turns 2 --repair-temp 0.80` + 100% exclusion of all `v1` exposed tasks (`prior_eval_excluded_count = 512`).
   - Added fail-closed `_enforce_dev_budget_cap(ws)` immediately after `_track_budget(ws, pool="DEV", ...)` in `cmd_search_stage_b`, `cmd_train_stage_b`, and `gate_stage_b` (strictly BEFORE `STOP_DEV` early return).

## 2. Pre-GPU Instrument, Lineage & Smoke Verification (`AGENTS.md §6.2–§6.3`)

- **Unit & Red-Team Suite (`tests/test_noble_v3_rsi.py` + `tests/test_agents_md_size_cap.py`):** `7/7 PASS` (positive control `100%`, stub kill `0%`, `E_R2N_CT_SECRET_BRANCH`, `E_R2N_SIGNED_SHR_UNSUPPORTED`, `E_EVAL_WRONG_BUFFER` + `failing_case_args=`, `blind-lockbox --lockbox-prefix noble-nssa-t2`, Nemotron `use_chat_template=True` alignment).
- **Zero-Overlap & Lineage Audit (`data-lab audit-multigen-lineage`):** `Verdict: PASS`, `prior_eval_excluded_count = 512` (100% `v1` exclusion), `0` held-out leaks, `0` cross-gen overlaps, `0` within-gen `alpha_ssa_sha256` duplicates, `0` teacher contamination, `0` family imbalance flags.
- **Zero-Label Router Alignment:** `purity = 1.0`, `R1/R2 agreement = 1.0`, `align_cos = 0.8935 >= 0.85`, `OOD/chat false-route = 0.0%`.
- **Live `G0` Difficulty Band & Repair Headroom:** Tier-1 `G0_T0 = 37.5%–42.9%` (`15%–70%` band) with `100%` recovery on `ct_fold`, `tlv_frame`, `q4_dot`; Tier-2 `G0_T0 = 12.5%` with `100%` Turn-1 recovery on both `noble_t2_tlv_stream` (`12/12` in `v1`) and 2-vault `noble_t2_slab_batch` (`2/2` in `task-4005`) plus live solves on `noble_t2_ct_tag_select` (`2/4` on `DEV_CG2` even before chat-template alignment).

## 3. Controls, Promotion Gates, Blind External Lockbox & Compute Caps

- **Causal Controls (Matched Compute, Bit-Exact `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`<= 5%` exec pass).
- **Stage-A DEV Gate:** `>= 2` admitted clusters, `G1` lifts `DEV_GUARD_24` (`p1 < 0.05` one-sided exact McNemar), `0` chat/coding retention losses, `trunc <= 5%`, `raw_think_hits == 0`, `distinct >= 0.90`.
- **Stage-B Held-Out Confirmation (`EVAL_TIER2_24`, `B = 1`):** All `5/5` Berger IUT exact one-sided McNemar contrasts (`p1 < 0.05` vs `G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`), continual `EVAL_TIER1_16` retention, `EVAL_OOD_16` non-regression, `0` chat/coding gross losses.
- **Blind Single-Use External Lockbox (`OnixResearch/environment-lab @ 435938f` `noble-nssa-t2`):** Invoked ONLY if Stage-B returns `PROMOTE`. `5` cohorts × `4` families = **`20` blind Tier-2 Noble v3 kernels × `20` hidden formal+execution vectors = `400` hidden tests/arm** (`expected == {}`, `hidden_tests == []`, 2nd replay refused `E_LOCKBOX_REPLAY_REFUSED`).
- **Hard Compute Caps (`<= 7,200.0s` DEV, `<= 7,200.0s` VAL + Blind Lockbox; `v1`-anchored at `400s` trainer load + `32s/step`, fail-closed `_enforce_dev_budget_cap` after every Stage-B DEV step):**

| Budget Bucket | Stage | Planned Work (`spark-6d1b` warm + `spark-a0a0` trainer) | Projected Worker-Secs (`3–4` Clusters) | Hard Cap |
| --- | --- | --- | ---: | ---: |
| **DEV** | `search-g1` | `40` Tier-1 tasks (`10`/family) × `<= 2` repair turns (`workers=12`) | `~750s` | — |
| **DEV** | `train-g1` | `3–4` clusters × `5` steps (`402s` load + `15–20 × 32s`) | `~882–1,042s` | — |
| **DEV** | `gate-g1` | `DEV_CLUSTER_GATE_G1` + `DEV_GUARD_24` + chat/ret parity | `~1,050s` | — |
| **DEV** | `search-stage-b` | `64` Tier-2 tasks (`32` `G1` + `32` `frozen_G0`) × `<= 2` repair turns | `~1,500s` | — |
| **DEV** | `train-stage-b` | `3–4` clusters (`9–12` jobs × `4` steps = `36–48` steps: `397s` load + `36–48 × 32s`) | `~1,549–1,933s` | — |
| **DEV** | `gate-stage-b` | `DEV_CLUSTER_GATE_G2` (`G2` + `frozen_G0`) | `~520s` | — |
| **DEV Total** | — | — | **`~6,251–6,795s`** | **`<= 7,200.0s`** |
| **VAL** | `eval-stage-b` | `EVAL_TIER2_24` (`144`) + `EVAL_TIER1_16` (`48`) + `EVAL_OOD_16` (`32`) + `CHAT_24` (`48`) + `RET_32` (`64`) = `336` `B=1` calls | `~3,100s` (`<= 5,637.5s` pre-seal) | — |
| **Lockbox** | `blind-lockbox` | `5` cohorts (`20` blind Tier-2 kernels × `6` arms = `120` `B=1` calls) + `environment-lab` live grade | `~1,150s` (`1,562.5s` reserve) | — |
| **VAL + Lockbox Total** | — | — | **`~4,250s`** | **`<= 7,200.0s`** |

- **Stop Rules:** Binding `STOP_DEV` at Stage A, Stage B saturation, or `cluster_gate_g2`, `HOLD` at `eval-stage-b` (`0` lockbox calls), `0.0` existing-campaign `α` spent.
