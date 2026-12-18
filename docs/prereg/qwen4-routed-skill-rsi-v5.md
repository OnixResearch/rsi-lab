# Preregistration: `Qwen4-RoutedSkill-RSI-v5` (Sprint 67e)

- **Date:** 2026-12-10
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at eval, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` untouched)
- **Base Model & 3-Spark Fleet:** `Qwen/Qwen4-35B-A3B-FP8` served on **two identical always-warm CUDA-graph hot-LoRA DGX GB10 nodes** (`gb10-node-1:8101` + `gb10-node-3:8101`, `deepseek-mesh-llm.service` removed with explicit user authorization on 2026-12-10), paired with `gb10-node-2` offline `--network none` `qwen4-rsi-trainer:5.27.0` (`68` upper native-BF16 LoRA modules, `3,686,400` params).
- **Orchestration & Labs:** 16-node native Lattice Nickel DAG [`workflows/qwen4-routed-skill-rsi-v5.ncl`](../../workflows/qwen4-routed-skill-rsi-v5.ncl) executed via **`OnixResearch/lattice @ e25965be`** under persistent `systemd-run --user` custody, invoking **`OnixResearch/data-lab @ 2cb1f15`**, **`OnixResearch/environment-lab @ 77fc1a0`** (`python-algo-t2` blind single-use lockbox), and **`OnixResearch/mneme @ 15eb7283`**.
- **Upstream Friction:** `none` (`lattice @ e25965be`, `data-lab @ 2cb1f15`, `environment-lab @ 77fc1a0`, `mneme @ 15eb7283`, `inference-lab @ e751978` all clean on `main`).

## 1. Root-Cause Fix After `v4` (`STOP_DEV`, `0.0s` VAL Spent): Exact Train/Eval Chat-Template & EOS Parity + 3-Spark Parallel Execution
- `Qwen4-RoutedSkill-RSI-v4` (`b979fbef`) ran `16/16` Lattice nodes cleanly (`dev_worker_secs = 2,257.98s`, `val_worker_secs = 0.0s`, `eval_confirm_peeked = false`, `lockbox_calls = 0`), but live DEV diagnosis of `g1_c3` (`dp_forbid_run`, collapsing `8/16 → 0/16` on `DEV_GUARD_64`) uncovered a severe **train/eval formatting bug** in `tools/nemotron-rsi/routed_skill_trainer.py`:
  - Previously, `routed_skill_trainer.py` tokenized raw `p_text + "\n" + c_text` **without** `tokenizer.apply_chat_template(...)` and **without** Qwen4's EOS token `<|im_end|>` (`248046`).
  - Meanwhile, live vLLM (`_vllm_generate` with `chat_template_kwargs={"enable_thinking": False}`) feeds Qwen4:
    `'<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n{SS_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{p_text}<|im_end|>\n<|im_start|>assistant\n<think></think>'`
  - Because Qwen4's layer-2 20B PLE n-gram table and 30 GatedDeltaNet layers depend sensitively on exact prefix tokens, training without `apply_chat_template` anchored the `KL` penalty in the wrong activation subspace.
- **Fix landed & unit-tested in `v5`:**
  1. `tokenize_training_pair(...)` in `tools/nemotron-rsi/routed_skill_trainer.py` applies exact `tokenizer.apply_chat_template([system, user], tokenize=False, add_generation_prompt=True, enable_thinking=False)` + `c_text + "<|im_end|>"` with `add_special_tokens=False` for `MODEL_ARCH_QWEN4` (verified `PREFIX_MATCH: True` inside `qwen4-rsi-trainer:5.27.0`), while keeping Nemotron 100% backward-compatible.
  2. `tools/nemotron-rsi/routed_skill_v4_stage.py` threads `sst.SS_SYSTEM_PROMPT` into both `train_G1` and `train_StageB` manifests.
  3. **3-Spark Parallel Fleet (`tools/nemotron-rsi/multi_spark_eval.py`):** Syncs & hot-loads identical SHA-256-verified PEFT LoRAs onto both `gb10-node-1:8101` and `gb10-node-3:8101`, asserts **fail-closed `B = 1` cross-host bit-exact token-ID parity (`E_CROSS_HOST_PARITY_DRIFT`)** before every parallel `B = 1` eval/lockbox phase, shards `search_g1`, `search_stage_b`, and `G0_raw` + fans out independent LoRA arms in parallel across both serving Sparks (~2× wall-clock speedup), and accounts **honest cumulative worker-seconds** (`wall + extra_worker_secs`) against the unchanged `DEV <= 7,200s` & `VAL + lockbox <= 7,200s` caps.
- **Frozen Schedule:**
  - `train_g1`: `--max-steps 6 --grad-accum 2 --lr 2.0e-4 --kl-beta 0.08 --max-train-loss 0.35` (with `--canonicalize-sft-code` + exact chat-template parity).
  - `train_stage_b`: `--g2-steps 4 --g2-lr 1.6e-4 --frozen-steps 4 --frozen-lr 2.2e-4 --grad-accum 2 --kl-beta 0.08 --replay-t1-ratio 2` (gentle warm-start `G1 → G2` vs un-handicapped `frozen_G0`).

## 2. Frozen Splits, Controls, Caps & Stop Rules
- **Fresh Disjoint Seed (`base_seed = 2027030500`):** Excludes `100%` of prior `v1..v33_g3` + `qwen4_v1..v4` `EVAL_CONFIRM` manifests (`2,760` excluded fingerprints, audited `0`-leak by `data-lab @ 2cb1f15`).
- **All splits, Berger IUT 5-contrast gates, retention gates, `DEV <= 7,200s` & `VAL + lockbox <= 7,200s` (`LOCKBOX_RESERVE_SECS = 2,500s`) caps, and blind `environment-lab @ 77fc1a0` `python-algo-t2` lockbox contract remain identical to `qwen4-routed-skill-rsi-v1.md`.**
