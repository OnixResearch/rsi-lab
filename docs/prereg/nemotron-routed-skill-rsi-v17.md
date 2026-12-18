# Preregistration: `Nemotron-RoutedSkill-RSI-v17` (Sprint 50, Rev 2 — Stage-0 Reconciled)

- **Date:** 2026-12-07
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Serving & Training Topology (Option 2 — Native vLLM Runtime LoRA Hot-Swapping):**
  - `gb10-node-1:8101` (`nemotron-parent`): always-warm `--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16 --gpu-memory-utilization 0.72` server with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `VLLM_SERVER_DEV_MODE=1` (enabling `POST /reset_prefix_cache`), and `/workspace/nemotron-rsi-work` mounted read-only.
  - `gb10-node-2`: isolated `--network none` PyTorch LoRA trainer (`train_g1`, `train_stage_b`).
  - **Strict Unload-First → Clean SHA-256 Sync → Hot-Load → Prefix Cache Reset Ordering (`vllm_hot_lora.sync_and_hot_swap`):**
    1. Pre-validate paths & `--max-loras` capacity (`E_VLLM_HOT_LORA_CAPACITY` fail-closed).
    2. Unload all stale LoRAs FIRST via `/v1/unload_lora_adapter` so no live-loaded adapter file is ever overwritten on `gb10-node-1`.
    3. Clean target dir (`rm -rf` + `tar -xf`) streaming `~6.5 MB` adapters from `gb10-node-2` → `gb10-node-1` and fail-closed SHA-256 verify `adapter_config.json` & `adapter_model.safetensors` (`E_LORA_SYNC_SHA_MISMATCH`).
    4. Hot-load via `/v1/load_lora_adapter` (`load_inplace: false`), assert exact `/v1/models` match (`E_VLLM_HOT_LORA_VERIFY_FAIL`), and call `POST /reset_prefix_cache`.
    5. Unload cleanly on every terminal path (`STOP_DEV`, `HOLD`, `blind-lockbox` completion, and fatal exceptions — zero silent error swallowing).
  - Eliminates **`~1,460s` (`24.3 min`)** of cold vLLM reboots per 2-generation wave (`cold_boot_secs == 0.0`) while guaranteeing 100% same-server `--enable-lora` `B = 1` bit-exact paired parity across all 6 arms.
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG `workflows/nemotron-routed-skill-rsi-v17.ncl` executed via **`OnixResearch/lattice @ e25965be`** (`--data-dir`, native `ne:PROMOTE`, live `--progress jsonl` stderr streaming), invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 63e9b8c`** (6-arm 30-pair blind single-use `python-algo` lockbox), and **`OnixResearch/mneme @ 15eb7283`** (`--from-file`).
- **Upstream Friction:** `none` (all upstream repos clean on `main`).

## 1. Motivation from 10-Wave Meta-Synthesis (`v6–v16`)
- Across 10 pooled Tier-1 waves (`v6–v15`), `G0 → G1` discordant outcomes are **`47W : 16L` (`+31` net, ~3:1 ratio, exact binomial `p < 0.0001`)** with `0` chat/coding losses. Balanced **`grad_accum = 2`** + `kl_beta = 0.08` + `--max-train-loss 0.25` stabilized training convergence (`c0: 0.062–0.077`, `c1: 0.128–0.142`, `c3: 0.102`, zero collapses in `v14b–v16`).
- Single-wave failures in `v11`, `v15`, and `v16` traced to paying **`~1,460s` (`24.3 min`)** of cold vLLM reboots inside the `7,200s` DEV cap, forcing `DEV_GUARD_32` (`8`/fam) and pushing `v11` (which passed both Stage A `11W:1L` and Stage B `G2` upgrade) `234.8s` over `7,200s`.
- Option 2 eliminates both vLLM cold boots (`~1,460s → ~6s`), allowing `v17` to restore full **`DEV_GUARD_64` (`16`/fam, Tier-1, 2× `v15`'s sample size)** + **`g1_per_family = 20` (`80` search tasks)** + **`cg1_per_family = 6` (`24` gate tasks)** comfortably inside `7,200s` DEV.

## 2. Pre-Wave Live Hot-LoRA Smoke & Cross-Adapter Isolation Gate (`AGENTS.md §6.2`)
Before launching `v17`, execute a live pre-wave smoke test on `gb10-node-1:8101` verifying:
1. Direct SSH sync + SHA-256 verification of two real `v16` adapters (`g1_c0` and `g1_c1`, `6.5 MB` each) from `gb10-node-2` → `gb10-node-1`.
2. Hot-load (`< 10s`), `POST /reset_prefix_cache` (`200 OK`), and `/v1/models` exact match.
3. **Base-model bit-exact invariance:** 2 greedy `B = 1` fixed-seed prompts on `base_model` BEFORE load, WHILE `g1_c0` + `g1_c1` are loaded, and AFTER unload produce **100% bit-exact identical output**.
4. **Identical-prompt cross-adapter isolation:** Exact same prompt queried against `base_model`, `g1_c0`, and `g1_c1` shows zero prefix/SSM cache bleed and `0` raw think hits.
5. **Same-name unload + mutated-weights reload:** Unload `g1_c1`, reload `g1_c0`'s safetensors under the name `g1_c1` (`load_inplace: false`), and assert its output on the same prompt is **bit-exact identical to `g1_c0`** (proving zero stale LoRA cache reuse!).

## 3. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027010800`):**
  - Cross-wave exclusion: Python `build_routed_skill_v4_corpus` excludes all **`1,256` unique prior `v1–v16` `EVAL_CONFIRM` semantic fingerprints** (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v16`).
  - Within-`v17` split disjointness: `data-lab @ 2cb1f15` audits `0` overlap across all `v17` splits (`G1`, `G2`, `frozen_G0`, `DEV_GUARD_ALL`, `EVAL_CONFIRM`, `RET_CODING`).
  - Splits: `DEV_SEARCH_G1` (`80 = 20/fam`, `repair_turns = 3`, `repair_temp = 1.15`), `DEV_CLUSTER_GATE_G1` (`24 = 6/fam`), `DEV_CLUSTER_GATE_G2` (`16 = 4/fam`), **`DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`)**, `DEV_SEARCH_G2` (`40 = 10/fam`, `v7` Tier-2 set, `repair_turns = 2`, `repair_temp = 1.15`, sequential single-Spark execution on warm `gb10-node-1`).
  - **`EVAL_CONFIRM_72`:** `40` Tier-2 (`EVAL_TIER2_40 = 10/fam`) + `16` Tier-1 (`4/fam`) + `16` OOD (`8/fam`) = **`72` tasks**, plus `OOF_CHAT_64` and `RET_CODING_48`.
- **Training Hyperparameters (Frozen):**
  - `train_g1`: `6` steps × `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`, `lora_rank = 16`, `lora_alpha = 32.0`.
  - `train_stage_b`: `g2_steps = 3` (`lr = 2.6e-4`), `frozen_steps = 4` (`lr = 2.6e-4`), `grad_accum = 2`, `kl_beta = 0.08`, `lora_rank = 16`, `lora_alpha = 32.0`.
- **Six Mandatory Arms (Same-Server Warm `--enable-lora` `B = 1`):** `G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled` (`exec_pass_rate == 0.0`).
- **Blind Single-Use External Lockbox (`environment-lab @ 63e9b8c`):** Executed iff `eval-stage-b` emits `PROMOTE` and `val_secs + 1800s <= 7,200s`; grades all 6 arms atomically on 48 stripped (`expected == {}`) unseen `python-algo` tasks (deduplicating unrouted `base_model` calls against `G0_raw` with up to `4` fail-closed `E_SAME_SERVER_PARITY_DRIFT` exact-text parity probes per arm; `verdict_digest_sha256` covering all `30` ordered exact one-sided McNemar comparisons; `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay; post-lockbox `val_secs <= 7,200s` enforced fail-closed before emitting `WEIGHT_RSI_CONFIRMED`).
- **Hard Compute Caps & Binding Stop Rules:**
  - `DEV <= 7,200.0s` (empirically calibrated from `v11`/`v15`/`v16` mtimes with `cold_boot_secs == 0.0`: `~5,818–5,957s` for 3 clusters / `~6,212–6,366s` for 4 clusters, `~834–1,382s` headroom).
  - `VAL + 6-arm lockbox <= 7,200.0s` (empirically calibrated: `~4,451–4,637s` `EVAL_CONFIRM_72` + retention + `~1,200–1,900s` deduplicated 6-arm lockbox = `~5,650–6,537s <= 7,200s`).
  - Stage-A `g1-dev-gate`: `G0_raw` trunc `<= 5%` & `raw_think_hits == 0` fail-closed (`VOID_HARNESS_DEFECT`), `G0` difficulty in `[0.15, 0.70]`, `>= 2` admitted clusters (`net >= 0` on `CG1` and `final_loss <= 0.25`), `DEV_GUARD_64` gain `>= +6.0 pp` AND exact one-sided McNemar `p1 <= 0.10`, full-`64` trunc `<= 5%`, `raw_think_hits == 0`, distinctness `>= 90%`, `reload_max_diff == 0.0` (verified by SHA-256 sync), fail-closed `E_SAME_SERVER_PARITY_DRIFT` on unrouted guard/chat/ret probes, `0` chat gross losses, `<= 1` coding gross loss.
  - Stage-B Pre-VAL & `EVAL_CONFIRM`: `>= 2` strictly upgraded `G2` clusters, `placebo_shuffled exec_pass_rate <= 0.05`, 5-contrast Berger IUT `PROMOTE` gate before spending the blind lockbox.

## 4. Pre-Train Amendment (`v17b`, 2026-12-07)
- Initial `routed_skill_rsi_v17/` halted cleanly pre-train (`0` training steps, `0` eval/VAL/lockbox calls) at `search_g1` (`802.72s`, `34/80` Turn-0 solves, `25` recovered fixes, `0.0%` trunc, `0` think hits) with fail-closed `VOID_HARNESS_DEFECT` because `distinct_ratio = 0.870056 < 0.90` at `repair_temp = 1.15` over `3` repair turns.
- **Amendment:** Raise `repair_temp` `1.15 -> 1.25` in `workflows/nemotron-routed-skill-rsi-v17.ncl` and run in fresh workspace `routed_skill_rsi_v17b/` (preserving `routed_skill_rsi_v17/` intact for full auditability). All other splits, controls, caps, and stop rules remain unchanged.

## 5. Pre-Eval Infrastructure Bugfix Amendment (`v17c`, 2026-12-07)
- `routed_skill_rsi_v17b/` completed `search_g1` cleanly (`813.7s`, `39/80` Turn-0 solves, `30` recovered fixes across all `4/4` clusters, `distinct_ratio = 0.9739`, `0.0065` trunc, `0` think hits), then crashed inside `train_g1` on `g1_c3` (`0` eval/VAL/lockbox calls) due to a unified-cap mismatch bug: `SS_UNIFIED_MAX_TOKENS = 4096` (completion only) while `routed_skill_v4_stage.py` hardcoded trainer `max_seq_len = 4096` (prompt + completion), triggering spurious `VOID_TRAJ_TRUNCATED` on a valid `~4,200`-token `g1_c3` fix.
- **Fix:** Set `TRAINER_MAX_SEQ_LEN = SS_UNIFIED_MAX_TOKENS + 2048` (`6144`, keeping `fail_on_truncate = True`) in `routed_skill_v4_stage.py` with unit-test guard (`test_trainer_max_seq_len_exceeds_unified_completion_cap_plus_prompt`), and run fresh workspace `routed_skill_rsi_v17c/` preserving `v17/` and `v17b/` intact.
