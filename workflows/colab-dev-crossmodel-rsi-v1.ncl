# `colab-dev-crossmodel-rsi-v1`: 3-GPU Concurrent Google Colab DEV-Only Cross-Model & Surprise-Weighting Ablation
#
# Strictly DEV-only external compute (`DataClassification::AnonymizedExternalOk`, `0%` VAL/lockbox overlap,
# `0.0` existing-campaign `α` spent, `teacher_calls = 0`), running concurrently across ALL 3 enrolled Google Colab
# profiles via `colab-gpu-pool` (`gpu-pool-daemon.service`) + `tools/nemotron-rsi/colab_pool_stage.py`:
#   1. `colab-primary` (`A100-40G`): `Qwen/Qwen2.5-Coder-14B-Instruct` (uniform KL-anchored LoRA `G0 -> G1`)
#   2. `colab-account-2` (`L4-24G`): `Qwen/Qwen2.5-Coder-7B-Instruct` (uniform KL-anchored LoRA `G0 -> G1`)
#   3. `colab-account-3` (`L4-24G`): `Qwen/Qwen2.5-Coder-7B-Instruct` (calibrated 16x G0-surprise LoRA `G0 -> G1`)

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "colab-dev-crossmodel-rsi-v1",
    description = "3-GPU concurrent Google Colab DEV-only cross-model (Qwen2.5-Coder-14B A100 + 2x Qwen2.5-Coder-7B L4 uniform vs 16x surprise-weighted) sleep-consolidation ablation via colab-gpu-pool",
    created = "2026-12-19T02:10:00Z",
    modified = "2026-12-19T02:10:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-colab-ws" 0 0 1,
    L.shell_node 1 "arm-a100-qwen14b" 4 1 0,
    L.shell_node 2 "arm-l4-qwen7b-uniform" 8 1 1,
    L.shell_node 3 "arm-l4-qwen7b-surprise" 12 1 2,
    L.merge_node 4 "join-colab-arms" 16 ["a100_14b", "l4_7b_uniform", "l4_7b_surprise"] 2 1,
    L.shell_node 5 "summarize-colab-ablation" 20 3 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 1, target = 12 },
    { source = 5, target = 16 },
    { source = 9, target = 17 },
    { source = 13, target = 18 },
    { source = 19, target = 20 },
  ],
  configs = [
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_COLAB_DEV_WS_DIR:-$PWD/data/evidence/colab_dev_crossmodel_rsi_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_dev_bundle/dev_rsi_ablation.py\" --self-test "
      ++ "> \"$W/logs/00-selftest.out\" 2> \"$W/logs/00-selftest.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_dev_bundle\" --entrypoint dev_rsi_ablation.py "
      ++ "--preferred-profile colab-primary --caller-owner brittonr "
      ++ "--tiers a100_40g,a100_80g,l4_24g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_a100_qwen14b_uniform --out-receipt \"$W/arm_a100_qwen14b.json\" "
      ++ "-- --arm a100_qwen14b_uniform --model Qwen/Qwen2.5-Coder-14B-Instruct "
      ++ "--seed 2029010101 --n-search-per-family 4 --n-guard-per-family 6 "
      ++ "--max-steps 6 --grad-accum 2 --lr 1.5e-4 --kl-beta 0.03 --surprise-alpha 0.0 --eval-batch-size 4 "
      ++ "> \"$W/logs/01-a100-qwen14b.out\" 2> \"$W/logs/01-a100-qwen14b.err\"; "
      ++ "printf '%s/arm_a100_qwen14b.json' \"$W\""
    ),
    L.shell 2 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_dev_bundle\" --entrypoint dev_rsi_ablation.py "
      ++ "--preferred-profile colab-account-2 --caller-owner gemini@robitzs.ch "
      ++ "--tiers l4_24g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_l4_qwen7b_uniform --out-receipt \"$W/arm_l4_qwen7b_uniform.json\" "
      ++ "-- --arm l4_qwen7b_uniform --model Qwen/Qwen2.5-Coder-7B-Instruct "
      ++ "--seed 2029010101 --n-search-per-family 4 --n-guard-per-family 6 "
      ++ "--max-steps 6 --grad-accum 2 --lr 1.5e-4 --kl-beta 0.03 --surprise-alpha 0.0 --eval-batch-size 4 "
      ++ "> \"$W/logs/02-l4-qwen7b-uniform.out\" 2> \"$W/logs/02-l4-qwen7b-uniform.err\"; "
      ++ "printf '%s/arm_l4_qwen7b_uniform.json' \"$W\""
    ),
    L.shell 3 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_dev_bundle\" --entrypoint dev_rsi_ablation.py "
      ++ "--preferred-profile colab-account-3 --caller-owner gemini2@robitzs.ch "
      ++ "--tiers l4_24g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_l4_qwen7b_surprise --out-receipt \"$W/arm_l4_qwen7b_surprise.json\" "
      ++ "-- --arm l4_qwen7b_surprise16x --model Qwen/Qwen2.5-Coder-7B-Instruct "
      ++ "--seed 2029010101 --n-search-per-family 4 --n-guard-per-family 6 "
      ++ "--max-steps 6 --grad-accum 2 --lr 1.5e-4 --kl-beta 0.03 --surprise-alpha 1.0 --surprise-floor 0.25 --surprise-cap 4.0 --eval-batch-size 4 "
      ++ "> \"$W/logs/03-l4-qwen7b-surprise.out\" 2> \"$W/logs/03-l4-qwen7b-surprise.err\"; "
      ++ "printf '%s/arm_l4_qwen7b_surprise.json' \"$W\""
    ),
    L.merge 4 "all" ["a100_14b", "l4_7b_uniform", "l4_7b_surprise"],
    L.shell 5 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -c 'import json, pathlib, sys; w=pathlib.Path(sys.argv[1]); arms=[json.loads((w/f).read_text()) for f in (\"arm_a100_qwen14b.json\",\"arm_l4_qwen7b_uniform.json\",\"arm_l4_qwen7b_surprise.json\")]; out={\"schema\":\"rsi_lab.colab_dev_summary.v1\",\"arms\":arms}; (w/\"summary.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
      ++ "> \"$W/logs/05-summary.out\" 2> \"$W/logs/05-summary.err\"; "
      ++ "printf 'colab-ablation-done'"
    ),
  ],
}
) | L.Workflow
