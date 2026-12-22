# `colab-nextlevel-rsi-v3`: Sprint 77 Pillar 1 (`G0->G1->G2->G3` T4-Fast) + Pillar 2 (Fenced-Section Autonomous Self-Play)
#
# Pillar 3 (Second-Order Meta-RSI) is ALREADY independently verified across BOTH NVIDIA L4 BF16 (7.53x -> 29.69x)
# and Tesla T4 FP16 (7.33x -> 29.32x)! `v3` completes Pillars 1 & 2 cleanly inside T4/L4 lease budgets.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "colab-nextlevel-rsi-v3",
    description = "Sprint 77 v3: T4-fast Pillar 1 (G0->G1->G2->G3 continual stacking) + fenced-section Pillar 2 (autonomous self-play curriculum)",
    created = "2026-12-22T16:26:00Z",
    modified = "2026-12-22T16:26:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-and-selftest-v3" 0 0 1,
    L.shell_node 1 "arm1-g3-continual-colab" 4 1 0,
    L.shell_node 2 "arm2-selfplay-curriculum-colab" 8 1 1,
    L.merge_node 3 "join-v3-arms" 12 ["pillar1_g3", "pillar2_selfplay"] 2 1,
    L.shell_node 4 "summarize-v3" 15 3 1,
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
      ++ "W=\"${RSI_COLAB_NEXTLEVEL_V3_WS_DIR:-$PWD/data/evidence/colab_nextlevel_rsi_v3}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_rsi_core.py\" > \"$W/logs/00-selftest-core.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_g3_continual_rsi.py\" --self-test > \"$W/logs/00-selftest-p1.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_selfplay_curriculum.py\" --self-test > \"$W/logs/00-selftest-p2.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_g3_continual_rsi.py "
      ++ "--preferred-profile colab-primary --caller-owner brittonr "
      ++ "--tiers l4_24g,t4_16g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar1_g3_continual_v3 --out-receipt \"$W/arm1_pillar1_g3.json\" "
      ++ "-- --model auto --seed 2029070102 --n-search-per-family 3 --n-guard-per-family 4 "
      ++ "--repair-turns 1 --max-steps 5 --lr 1.8e-4 --kl-beta 0.03 --eval-batch-size 4 "
      ++ "> \"$W/logs/01-pillar1-g3.out\" 2> \"$W/logs/01-pillar1-g3.err\"; "
      ++ "printf '%s/arm1_pillar1_g3.json' \"$W\""
    ),
    L.shell 2 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_selfplay_curriculum.py "
      ++ "--preferred-profile colab-account-2 --caller-owner gemini@robitzs.ch "
      ++ "--tiers l4_24g,t4_16g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar2_selfplay_curriculum_v3 --out-receipt \"$W/arm2_pillar2_selfplay.json\" "
      ++ "-- --model auto --seed 2029070202 --proposals-per-domain 4 --n-guard-per-family 5 "
      ++ "--max-steps 6 --lr 1.5e-4 --kl-beta 0.04 --eval-batch-size 4 "
      ++ "> \"$W/logs/02-pillar2-selfplay.out\" 2> \"$W/logs/02-pillar2-selfplay.err\"; "
      ++ "printf '%s/arm2_pillar2_selfplay.json' \"$W\""
    ),
    L.merge 3 "all" ["pillar1_g3", "pillar2_selfplay"],
    L.shell 4 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -c 'import json, pathlib, sys; w=pathlib.Path(sys.argv[1]); arms=[json.loads((w/f).read_text()) for f in (\"arm1_pillar1_g3.json\",\"arm2_pillar2_selfplay.json\")]; out={\"schema\":\"rsi_lab.colab_nextlevel_summary.v3\",\"arms\":arms}; (w/\"summary.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
      ++ "> \"$W/logs/04-summary.out\" 2> \"$W/logs/04-summary.err\"; "
      ++ "printf 'colab-nextlevel-v3-done'"
    ),
  ],
}
) | L.Workflow
