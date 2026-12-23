# `colab-nextlevel-rsi-v5`: Sprint 77 Pillar 2 (Autonomous Self-Play Curriculum with `inspect.signature` Single-Arg Unwrap)
#
# Runs strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `human_training_tasks = 0`)
# on Google Colab Pro (`colab-account-2`, NVIDIA L4 / T4 / A100) in parallel with Spark Sprint 76 v30.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "colab-nextlevel-rsi-v5",
    description = "Sprint 77 v5: Pillar 2 autonomous self-play curriculum with inspect.signature single-arg list normalization (zero human training tasks)",
    created = "2026-12-23T01:05:00Z",
    modified = "2026-12-23T01:05:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-and-selftest-v5" 0 0 0,
    L.shell_node 1 "arm2-selfplay-curriculum-colab" 4 1 0,
    L.shell_node 2 "summarize-v5" 8 2 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
  ],
  configs = [
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_COLAB_NEXTLEVEL_V5_WS_DIR:-$PWD/data/evidence/colab_nextlevel_rsi_v5}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_rsi_core.py\" > \"$W/logs/00-selftest-core.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_selfplay_curriculum.py\" --self-test > \"$W/logs/00-selftest-p2.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_selfplay_curriculum.py "
      ++ "--preferred-profile colab-account-2 --caller-owner gemini@robitzs.ch "
      ++ "--tiers l4_24g,t4_16g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar2_selfplay_curriculum_v5 --out-receipt \"$W/arm2_pillar2_selfplay.json\" "
      ++ "-- --model auto --seed 2029070204 --proposals-per-domain 5 --n-guard-per-family 5 "
      ++ "--max-steps 6 --lr 1.5e-4 --kl-beta 0.04 --eval-batch-size 4 "
      ++ "> \"$W/logs/01-pillar2-selfplay.out\" 2> \"$W/logs/01-pillar2-selfplay.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 -c 'import json, pathlib, sys; w=pathlib.Path(sys.argv[1]); arm=json.loads((w/\"arm2_pillar2_selfplay.json\").read_text()); out={\"schema\":\"rsi_lab.colab_nextlevel_summary.v5\",\"arms\":[arm]}; (w/\"summary.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
      ++ "> \"$W/logs/02-summary.out\" 2> \"$W/logs/02-summary.err\"; "
      ++ "printf 'colab-nextlevel-v5-done'"
    ),
  ],
}
) | L.Workflow
