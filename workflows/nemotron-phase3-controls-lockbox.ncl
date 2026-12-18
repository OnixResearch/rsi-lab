# Phase-3 Final Verification DAG: Matched-Budget Controls + Blind External environment-lab Lockbox
#
# Linear 3-node Lattice workflow (zero conditional-merge skip issues):
#   [0: matched-budget-controls] -> [1: envlab-blind-lockbox] -> [2: summary-report]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3-controls-lockbox",
    description = "Matched-budget frozen-G0 + shuffled placebo controls and single-use blind external environment-lab lockbox grading G0* vs G2",
    created = "2026-12-03T18:16:00Z",
    modified = "2026-12-03T18:16:00Z",
  },
  nodes = [
    L.shell_node 0 "matched-budget-controls" 0 0 1,
    L.shell_node 1 "envlab-blind-lockbox" 4 1 1,
    L.shell_node 2 "summary-report" 8 2 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
  ],
  configs = [
    L.shell 0 7200 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$ROOT/data/evidence/nemotron_rsi_phase3}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage controls "
      ++ "--ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" "
      ++ "--epochs \"${RSI_EPOCHS:-2}\" "
      ++ "--lr \"${RSI_LR:-8e-5}\" "
      ++ "> \"$W/logs/stage7-controls.out\" 2> \"$W/logs/stage7-controls.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "DEC=$(python3 -u \"$RSI/live_fork_rsi_runner.py\" stage decision-lockbox --ws-dir \"$W\"); "
      ++ "if [ \"$DEC\" = \"PROMOTE\" ]; then "
      ++ "  python3 -u \"$RSI/live_fork_rsi_runner.py\" stage lockbox --ws-dir \"$W\" "
      ++ "  > \"$W/logs/stage9-lockbox.out\" 2> \"$W/logs/stage9-lockbox.err\"; "
      ++ "else "
      ++ "  printf 'LOCKBOX_HELD' > \"$W/logs/stage9-lockbox.out\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage summary --ws-dir \"$W\""
    ),
  ],
}
) | L.Workflow
