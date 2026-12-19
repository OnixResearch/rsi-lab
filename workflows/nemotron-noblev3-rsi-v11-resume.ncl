# `Nemotron-NobleV3-RSI-v11-Resume`: Event-driven Lattice resume for `v11` after idle SSH drop during `train-stage-b`.
#
# Reuses the exact `dd7320c3` Stage-A & Stage-B workspace (`val_secs = 0.0`, zero VAL/EVAL/lockbox touched),
# collects the in-flight `train_StageB_receipt.json` from `spark-a0a0`, tracks exact DEV worker-seconds
# against the `7,200.0s` cap, and runs the unchanged `eval-stage-b` -> `eval-gate` -> `blind-envlab-lockbox` DAG.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-noblev3-rsi-v11-resume",
    description = "Resume Sprint 76 v11 from Stage-B receipt collection through DEV_CG2, EVAL_TIER2_32, and 5-cohort blind noble-nssa-t2 lockbox",
    created = "2026-12-19T04:56:00Z",
    modified = "2026-12-19T04:56:00Z",
  },
  nodes = [
    L.shell_node 0 "collect-stage-b-receipt" 0 0 0,
    L.shell_node 1 "eval-stage-b" 4 1 0,
    L.condition_node 2 "eval-gate" 8 ["promote", "hold"] 2 0,
    L.shell_node 3 "blind-envlab-lockbox" 11 3 0,
    L.shell_node 4 "lockbox-held" 15 3 1,
    L.merge_node 5 "join-eval" 19 ["promote_branch", "held_branch"] 4 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 11 },
    { source = 10, target = 15 },
    { source = 12, target = 19 },
    { source = 16, target = 20 },
  ],
  configs = [
    L.shell 0 3600 (
      L.prologue
      ++ "W=\"${RSI_NOBLEV3_V11_WS_DIR:-$PWD/data/evidence/nemotron_noblev3_rsi_v11}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" collect-stage-b-receipt --ws-dir \"$W\" "
      ++ "> \"$W/logs/08b-collect-stage-b.out\" 2> \"$W/logs/08b-collect-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 9000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/09-eval-stage-b.out\" 2> \"$W/logs/09-eval-stage-b.err\"; "
      ++ "tail -n 1 \"$W/logs/09-eval-stage-b.out\" | tr -d '\\r\\n'"
    ),
    L.condition 2 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "ne:PROMOTE" },
    ],
    L.shell 3 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "--lockbox-prefix noble-nssa-t2 --cohorts 5 "
      ++ "> \"$W/logs/11-blind-lockbox.out\" 2> \"$W/logs/11-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 4 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" > \"$W/logs/12-lockbox-held.out\" 2> \"$W/logs/12-lockbox-held.err\"; fi; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 5 "first" ["promote_branch", "held_branch"],
  ],
}
) | L.Workflow
