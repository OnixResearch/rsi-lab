# `colab-nextlevel-rsi-v6`: Sprint 77 7B BF16 Upgrade on Google Colab Pro L4/A100 (`Qwen/Qwen2.5-Coder-7B-Instruct`)
#
# Runs BOTH Pillar 1 (G0 -> G1 -> G2 -> G3 continual stacking) on `colab-primary` AND Pillar 2 (Autonomous Self-Play
# Curriculum, 0 human training tasks) on `colab-account-2` in parallel on 24GB+ L4/A100 GPUs (strictly DEV-only).

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "colab-nextlevel-rsi-v6",
    description = "Sprint 77 v6: Qwen2.5-Coder-7B-Instruct BF16 on L4/A100 for Pillar 1 (G0->G1->G2->G3) + Pillar 2 (Autonomous Self-Play, 0 human tasks)",
    created = "2026-12-23T01:15:00Z",
    modified = "2026-12-23T01:15:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-and-selftest-v6" 0 0 1,
    L.shell_node 1 "arm1-g3-continual-7b-colab" 4 1 0,
    L.shell_node 2 "arm2-selfplay-7b-colab" 8 1 1,
    L.merge_node 3 "join-v6-arms" 12 ["pillar1_g3_7b", "pillar2_selfplay_7b"] 2 1,
    L.shell_node 4 "summarize-v6" 15 3 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 5, target = 12 },
    { source = 9, target = 13 },
    { source = 14, target = 15 },
  ],
  configs = [
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_COLAB_NEXTLEVEL_V6_WS_DIR:-$PWD/data/evidence/colab_nextlevel_rsi_v6}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_rsi_core.py\" > \"$W/logs/00-selftest-core.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_g3_continual_rsi.py\" --self-test > \"$W/logs/00-selftest-p1.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_selfplay_curriculum.py\" --self-test > \"$W/logs/00-selftest-p2.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_g3_continual_rsi.py "
      ++ "--preferred-profile colab-primary --caller-owner brittonr "
      ++ "--tiers l4_24g,a100_40g --ttl-secs 2700 --timeout-secs 2400 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar1_g3_continual_7b_v6 --out-receipt \"$W/arm1_pillar1_g3_7b.json\" "
      ++ "-- --model Qwen/Qwen2.5-Coder-7B-Instruct --seed 2029070106 --n-search-per-family 3 --n-guard-per-family 4 "
      ++ "--repair-turns 2 --max-steps 4 --max-new-tokens 512 --lr 1.6e-4 --kl-beta 0.03 --eval-batch-size 2 "
      ++ "> \"$W/logs/01-pillar1-g3-7b.out\" 2> \"$W/logs/01-pillar1-g3-7b.err\"; "
      ++ "printf '%s/arm1_pillar1_g3_7b.json' \"$W\""
    ),
    L.shell 2 3000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_selfplay_curriculum.py "
      ++ "--preferred-profile colab-account-2 --caller-owner gemini@robitzs.ch "
      ++ "--tiers l4_24g,a100_40g --ttl-secs 2700 --timeout-secs 2400 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar2_selfplay_7b_v6 --out-receipt \"$W/arm2_pillar2_selfplay_7b.json\" "
      ++ "-- --model Qwen/Qwen2.5-Coder-7B-Instruct --seed 2029070206 --proposals-per-domain 5 --n-guard-per-family 5 "
      ++ "--max-steps 6 --lr 1.5e-4 --kl-beta 0.04 --eval-batch-size 2 "
      ++ "> \"$W/logs/02-pillar2-selfplay-7b.out\" 2> \"$W/logs/02-pillar2-selfplay-7b.err\"; "
      ++ "printf '%s/arm2_pillar2_selfplay_7b.json' \"$W\""
    ),
    L.merge 3 "all" ["pillar1_g3_7b", "pillar2_selfplay_7b"],
    L.shell 4 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -c 'import json, pathlib, sys; w=pathlib.Path(sys.argv[1]); arms=[json.loads((w/f).read_text()) for f in (\"arm1_pillar1_g3_7b.json\",\"arm2_pillar2_selfplay_7b.json\")]; out={\"schema\":\"rsi_lab.colab_nextlevel_summary.v6\",\"arms\":arms}; (w/\"summary.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
      ++ "> \"$W/logs/04-summary.out\" 2> \"$W/logs/04-summary.err\"; "
      ++ "printf 'colab-nextlevel-v6-done'"
    ),
  ],
}
) | L.Workflow
