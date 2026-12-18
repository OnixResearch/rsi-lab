# Preregistration: `Qwen4-RoutedSkill-RSI-v1` (Sprint 67)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model:** `Qwen/Qwen4-35B-A3B-FP8` (`Qwen4MoeForConditionalGeneration`, 40 layers = `10 × (3× GatedDeltaNet + 1× QSA full attention)`, 256 routed FP8 experts + 1 BF16 shared expert, 20B layer-2 PLE n-gram table; Apache-2.0)
- **Serving & Training Fleet:**
  - `gb10-node-1:8101`: always-warm `vllm/vllm-openai:qwen4` (`--language-model-only --trust-remote-code --enable-lora --max-loras 8 --max-cpu-loras 24 --max-lora-rank 16 --gpu-memory-utilization 0.88 --max-model-len 8192 --max-num-seqs 12`, CUDA graphs enabled, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`, `VLLM_SERVER_DEV_MODE=1`, Option-2 runtime hot-LoRA swap).
  - `gb10-node-2`: isolated `--network none` `HF_HUB_OFFLINE=1` PyTorch trainer (`qwen4-rsi-trainer:5.27.0` built on `vllm/vllm-openai:qwen4` + `transformers==5.27.0` + baked `/opt/hf_cache` `kernels-community/finegrained-fp8` kernel).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v1.ncl`](../../workflows/qwen4-routed-skill-rsi-v1.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (`python-algo-t2` blind single-use Path-A `K = 4` Tier-2 lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 77fc1a0`, `mneme @ 15eb7283` all clean on `main`; `inference-lab @ e751978` already supports `Qwen4KvCacheDtype::Auto` and `lora_requested`/`lora_supported` contracts).

## 1. Motivation: Cross-Architecture Blind-Lockbox Replication of Proven `v32` Weight-RSI
- In Sprint 65 (`Nemotron-RoutedSkill-RSI-v32`, Vault Note 110), our routed-skill `G0 → G1 → G2` sleep-consolidation pipeline achieved our first blind external `WEIGHT_RSI_CONFIRMED` verdict (`G2 = 19/32 [59.4%]` vs `G0_raw = 11/32 [34.4%]`, `9W:1L`, `net = +8`, `p = 0.010742`; `G2 vs frozen_G0 = 9W:0L`, `p = 0.001953`; also beating `G1`, `placebo_wrong_route`, and `placebo_shuffled`) on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (Mamba2 + Attention + MoE).
- **Sprint 67 tests whether the exact same zero-teacher routed-skill weight-consolidation mechanism replicates across a completely different model family, architecture, and precision regime:** `Qwen/Qwen4-35B-A3B-FP8` (GatedDeltaNet + Qwen Sparse Attention + FP8 fine-grained MoE + PLE n-gram table).

## 2. Phase-0 Live Qualification & Positive-Control Gate (`AGENTS.md §6.2–§6.3`)
1. **Locked Upper Native-BF16 LoRA Surface (`68` modules, `3,686,400` trainable params at `r = 16`, `lora_alpha = 32`):**
   - Full-attention QSA layers `{23, 27, 31, 35, 39}`: `model.language_model.layers.{L}.self_attn.{q,k,v,o}_proj` (`20` BF16 modules).
   - Upper shared experts `{24..39}`: `model.language_model.layers.{L}.mlp.shared_expert.{gate,up,down}_proj` (`48` BF16 modules).
   - Zero updates to lower layers (`0..22`), GatedDeltaNet linear attention, frozen FP8 routed experts, PLE n-gram table, or vision encoder.
2. **Offline `--network none` PyTorch FP8-Frozen Backward Smoke (`gb10-node-2`, `qwen4-rsi-trainer:5.27.0`):**
   - Full 35B+20B PLE FP8 checkpoint loaded in `387.04s` (`59.24 GB` CUDA alloc).
   - **`STEP0_MAX_LP_DIFF = 0.00000000e+00`** (`< 1e-3`).
   - 2-step SFT+KL (`kl_beta = 0.08`, `lr = 2.6e-4`) loss decreased cleanly `0.5465 → 0.4722` (`gnorm = 0.5998 → 0.4224`), steady-state **`3.239 s/step`**, peak VRAM **`60.59 GB`** out of `121 GiB`.
   - Exported standard 2-file PEFT adapter (`7,393,968` bytes, `136` BF16 tensors, `frob = 0.69756`, `sha = e12de57cb8e5aba8`).
3. **Live vLLM `--enable-lora` + CUDA-Graph Hot-LoRA & `<think>` Suppression (`enable_thinking=False` + `logit_bias: {"248068": -100.0, "248069": -100.0}`):**
   - CUDA-graph boot (`--max-loras 8 --max-cpu-loras 24 --gpu-memory-utilization 0.88 --max-num-seqs 12`) ready in `341.2s` (`gb10-node-2`) / `389.5s` (`gb10-node-1:8101`); `POST /reset_prefix_cache` returned `200 {"success":true}`.
   - End-to-end Option-2 `vllm_hot_lora.sync_and_hot_swap` across `gb10-node-2 → gb10-node-1:8101` verified in `0.451s` (`cold_boot_secs = 0.0`, `sha256_all_verified = true`, `prefix_cache_reset = ok`, `load_secs = 0.089s`).
   - Zero-LoRA parity verified (`match = True`, `0.088s` hot-load, `think = 0/0`).
   - **Real PyTorch-trained `trained_2step` PEFT adapter** hot-loaded in **`0.089–0.123s`** (`200`), confirmed genuine live weight effect (`LORA_LOGPROB_CHECK: max_diff = 0.000805`, `mean_diff = 0.000074`, NOT a no-op), and unloaded cleanly (`live_models = ['qwen4-35b-a3b-fp8']`).
   - **Live `gb10-node-1:8101` `B = 1` Tier-2 Latency Calibration (4 tasks, 1/fam, disjoint seed `2027099900`):**
     - `BASE_B1` (`qwen4-35b-a3b-fp8`): **`11.34 s/task`** (`mean_toks = 326.0`, `27.6–31.1 tok/s`, `fin = stop` 4/4).
     - `LORA_B1` (`trained_2step`): **`12.42 s/task`** (`mean_toks = 321.8`, `23.9–27.9 tok/s`, `fin = stop` 4/4).
   - **Live Qwen4 `G0_raw` DEV Difficulty Band & 3-Turn Repair Calibration (disjoint seed `2027099900`, strictly within `[15%, 70%]`):**
     - `T1_CAL_16` (`16` tasks, `4/fam`, `B = 8`): **`7/16 (43.8%)`**, `trunc = 0.0`, `think = 0`, `50.5s` (`bitpack = 4/4, dp = 1/4, parity = 0/4, sliding = 2/4`).
     - `T2_CAL_16` (`16` tasks, `4/fam`, `B = 8`): **`5/16 (31.2%)`**, `trunc = 0.0`, `think = 0`, `41.8s` (`bitpack = 1/4, dp = 2/4, parity = 0/4, sliding = 2/4` — headroom on ALL 4 families!).
     - 3-turn repair calibration (`repair_temp = 1.25`, `n = 4` Tier-2): `turn0 = 1/4 → recovered = 3/3 (100%) → total = 4/4`, `trunc = 0.0`, `think = 0`, `distinct = 1.0`.
   - **Corpus Node-0 Dry-Run (`base_seed = 2027030100`):** `2,472` prior `v1..v33_g3` EVAL fingerprints excluded, positive control **`100.0%`**, rule-kill **`4.69% <= 25%`**, wrapper parity `true`, zero-label router purity **`100.0%`** across `DEV_GUARD_64`, `DEV_SEARCH_G2`, and joint Tier-1+Tier-2 (`R1/R2` agreement `100.0%`, `alignment_mean_cos = 0.9666`), `data-lab audit-multigen-lineage` **`PASS` (`0` violations across `360` records)**.

## 3. Empirical `DEV` & `VAL + Lockbox` Budget Projection (`<= 7,200s` Caps)
Using live `gb10-node-1:8101` `B = 1` Tier-2 measurements (`11.34 s/task` base, `12.42 s/task` LoRA) and live `gb10-node-2` trainer throughput (`387s` load + `3.24 s/step`), plus `LOCKBOX_RESERVE_SECS = 2500.0s`:

| Scenario | `DEV` Projected | `eval_stage_b` (`VAL`) | `blind_lockbox` (`VAL`) | Total `VAL + Lockbox` | Cap (`7,200s`) Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3 Admitted Clusters** (expected) | `~3,800s` | `~3,275s` | `~1,966s` | **`~5,241s`** | **`+1,959s` (`PASS`)** |
| **4 Admitted Clusters** (max calls) | `~3,950s` | `~3,836s` | `~2,350s` | **`~6,186s`** | **`+1,014s` (`PASS`)** |

## 4. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Corpus (`base_seed = 2027030100`):** Excludes all **`2,472`** unique prior `v1–v33_g3` `EVAL_CONFIRM` semantic fingerprints (`v1–v3` built-in + explicit `--exclude-manifest` for `v4–v33_g3`), with within-wave split disjointness audited by `data-lab @ 2cb1f15` before GPU spend and after every search stage.
- **Splits:** `DEV_SEARCH_G1` (`88 = 22/fam`, `repair_turns = 3`, `repair_temp = 1.25`), `CG1` (`24 = 6/fam`), `CG2` (`16 = 4/fam`, warm `g0_cg2` reuse), `DEV_GUARD_64` (`64 = 16/fam`, Tier-1, `B = 1`), `DEV_SEARCH_G2` (`48 = 12/fam`, `v7` Tier-2, `repair_turns = 3`, `repair_temp = 1.25`), `EVAL_CONFIRM_72` (`40` Tier-2 [`10/fam`] + `16` Tier-1 [`4/fam`] + `16` OOD [`8/fam`]) + `OOF_CHAT_64` + `RET_CODING_48`.
- **Evolving Artifact & Causal Controls:** Persistent LoRA skill-adapter bank (`G0_raw` → `G1` → `G2`, SHA-256 hashed and reloaded with zero human edits), tested at bit-exact `B = 1` against `frozen_G0`, `placebo_shuffled` (cross-cluster deranged, CPU `exec_pass_rate <= 5%`), and `placebo_wrong_route` (cyclic shift across admitted clusters) under the 5-contrast Berger IUT (`α = 0.05` per contrast) + `EVAL_TIER1_16` continual-retention guard + `EVAL_OOD_16` (`ood_32_net >= 0`) + `0` chat gross losses and `<= 1` coding gross loss.
- **Blind Single-Use External Lockbox (`environment-lab @ 77fc1a0`, `python-algo-t2`):** `32` independently-seeded blind Tier-2 tasks (`512` hidden tests/arm, `expected == {}`, `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay). Emits `WEIGHT_RSI_CONFIRMED` iff all preregistered blind paired gates, replay refusal, truncation `<= 5%`, raw `<think>` IDs `248068`/`248069 == 0`, and `val_total_secs <= 7,200.0s` pass.
- **Training Hyperparameters (Frozen from `v32`):**
  - `train_g1`: `--max-steps 7`, `grad_accum = 2`, `lr = 2.6e-4`, `kl_beta = 0.08`, `--max-train-loss 0.25`.
  - `train_stage_b`: `--g2-steps 4 --g2-lr 2.6e-4 --frozen-steps 4 --frozen-lr 2.6e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 2`.
- **Unified Decode & Prompt-Length Contract:** `max_tokens = 4096`, `enable_thinking = False`, `logit_bias = {"248068": -100.0, "248069": -100.0}`, `return_token_ids = True`, `<= 5%` length-stop rate, `0` raw think token IDs. All eval calls run strictly greedy (`temperature = 0.0`); repair search runs at `repair_temp = 1.25` (inheriting model `generation_config.json` `top_k = 20, top_p = 0.95` under `temperature > 0`). Helper snippets in `format_prompt` are capped at `SS_MAX_HELPER_SNIPPET_CHARS = 1800` chars (`<= 3,600` chars for `2` helpers + `<= 4,000` prior code + `<= 1,200` feedback), guaranteeing `prompt_tokens + 4096 <= 8192` unconditionally.
- **Hard Compute Caps & Binding Stop Rules:** `DEV <= 7,200.0s`, `VAL + lockbox <= 7,200.0s` (with `LOCKBOX_RESERVE_SECS = 2,500.0s` pre-lockbox guard); any `STOP_DEV`, `HOLD`, or exception cleanly unloads hot-LoRAs and spends `0` blind lockbox calls.
