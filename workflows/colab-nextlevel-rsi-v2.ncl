# `colab-nextlevel-rsi-v2`: Sprint 77 3-Colab Next-Level RSI Suite (`l4_24g,t4_16g,a100_40g` Fast-Acquire Order)
#
# Updates from `v1` (where Arm 3 Pillar 3 succeeded in 115s on NVIDIA L4, jumping geomean speedup 7.53x -> 29.69x,
# while Arms 1 & 2 spent retries on 503-exhausted A100 tiers without `t4_16g` fallback):
# - Orders `--tiers l4_24g,t4_16g,a100_40g` (fast L4 acquisition + T4 FP16 fallback, zero A100 503 stalls).
# - Adds automatic `bf16` (L4/A100) vs `fp16` (T4) dtype detection in `colab_rsi_core.py`.
# - Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap).

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "colab-nextlevel-rsi-v2",
    description = "Sprint 77 v2 3-Colab Next-Level RSI suite (l4_24g,t4_16g,a100_40g): G3 continual stacking + autonomous self-play curriculum + second-order code meta-RSI",
    created = "2026-12-22T05:18:00Z",
    modified = "2026-12-22T05:18:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-and-selftest-nextlevel" 0 0 1,
    L.shell_node 1 "arm1-g3-continual-colab" 4 1 0,
    L.shell_node 2 "arm2-selfplay-curriculum-colab" 8 1 1,
    L.shell_node 3 "arm3-meta-rsi-optimizer-colab" 12 1 2,
    L.merge_node 4 "join-nextlevel-arms" 16 ["pillar1_g3", "pillar2_selfplay", "pillar3_meta"] 2 1,
    L.shell_node 5 "summarize-nextlevel-suite" 20 3 1,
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
      ++ "W=\"${RSI_COLAB_NEXTLEVEL_V2_WS_DIR:-$PWD/data/evidence/colab_nextlevel_rsi_v2}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_rsi_core.py\" > \"$W/logs/00-selftest-core.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_g3_continual_rsi.py\" --self-test > \"$W/logs/00-selftest-p1.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_selfplay_curriculum.py\" --self-test > \"$W/logs/00-selftest-p2.out\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_meta_rsi_optimizer.py\" --self-test > \"$W/logs/00-selftest-p3.out\"; "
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
      ++ "--label dev_pillar1_g3_continual_v2 --out-receipt \"$W/arm1_pillar1_g3.json\" "
      ++ "-- --model auto --seed 2029070101 --n-search-per-family 4 --n-guard-per-family 6 "
      ++ "--repair-turns 2 --max-steps 6 --lr 1.8e-4 --kl-beta 0.03 --eval-batch-size 4 "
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
      ++ "--label dev_pillar2_selfplay_curriculum_v2 --out-receipt \"$W/arm2_pillar2_selfplay.json\" "
      ++ "-- --model auto --seed 2029070201 --proposals-per-domain 5 --n-guard-per-family 5 "
      ++ "--max-steps 6 --lr 1.5e-4 --kl-beta 0.04 --eval-batch-size 4 "
      ++ "> \"$W/logs/02-pillar2-selfplay.out\" 2> \"$W/logs/02-pillar2-selfplay.err\"; "
      ++ "printf '%s/arm2_pillar2_selfplay.json' \"$W\""
    ),
    L.shell 3 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_meta_rsi_optimizer.py "
      ++ "--preferred-profile colab-account-3 --caller-owner gemini2@robitzs.ch "
      ++ "--tiers l4_24g,t4_16g,a100_40g --ttl-secs 2100 --timeout-secs 1800 "
      ++ "--requirement peft --requirement accelerate "
      ++ "--label dev_pillar3_meta_rsi_optimizer_v2 --out-receipt \"$W/arm3_pillar3_meta.json\" "
      ++ "-- --model auto --seed 2029070302 --repair-turns 2 --max-steps 6 --lr 1.5e-4 --kl-beta 0.04 --eval-batch-size 4 "
      ++ "> \"$W/logs/03-pillar3-meta.out\" 2> \"$W/logs/03-pillar3-meta.err\"; "
      ++ "printf '%s/arm3_pillar3_meta.json' \"$W\""
    ),
    L.merge 4 "all" ["pillar1_g3", "pillar2_selfplay", "pillar3_meta"],
    L.shell 5 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -c 'import json, pathlib, sys; w=pathlib.Path(sys.argv[1]); arms=[json.loads((w/f).read_text()) for f in (\"arm1_pillar1_g3.json\",\"arm2_pillar2_selfplay.json\",\"arm3_pillar3_meta.json\")]; out={\"schema\":\"rsi_lab.colab_nextlevel_summary.v2\",\"arms\":arms}; (w/\"summary.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
      ++ "> \"$W/logs/05-summary.out\" 2> \"$W/logs/05-summary.err\"; "
      ++ "printf 'colab-nextlevel-v2-done'"
    ),
  ],
}
) | L.Workflow
