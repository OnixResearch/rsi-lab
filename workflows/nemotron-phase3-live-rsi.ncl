# Live Phase-3 Autonomous Forked-Clone Self-RSI (G0* -> G1 -> G2, teacher_calls = 0)
#
# Full multi-stage Dual-Spark Lattice DAG with durable per-stage receipts, idempotent
# checkpoint resume, fail-closed promotion/lockbox condition gates, and blind external
# OnixResearch/environment-lab single-use lockbox grading:
#
#   [0: baseline-g0] -> [1: mine-g1] -> [2: compile-guard-g1]
#     -> [3: gate-g1]
#          |-- promote -> [4: mine-compile-guard-g2] --+
#          +-- hold    -> [5: g1-held] ----------------+-> [6: join-g2]
#     -> [7: matched-budget-controls]
#     -> [8: blind-lockbox-gate]
#          |-- promote -> [9: envlab-blind-lockbox] ---+
#          +-- hold    -> [10: lockbox-held] ----------+-> [11: join-lockbox]
#     -> [12: summary-report]
#
# Environment knobs:
#   RSI_LAB_ROOT    Repo root (default: $PWD)
#   RSI_WORKSPACE   Workspace dir for durable stage receipts (default: data/evidence/nemotron_rsi_phase3)
#   RSI_MERGE_SCALE WiSE-FT merge scale (default: 0.5)
#   RSI_EPOCHS      LoRA epochs per generation (default: 2)
#   RSI_LR          LoRA learning rate (default: 8e-5)

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3-live-rsi",
    description = "Live Dual-Spark Phase-3 autonomous forked-clone self-RSI (G0*->G1->G2, teacher_calls=0) + matched-budget controls + blind external environment-lab lockbox",
    created = "2026-12-03T14:50:00Z",
    modified = "2026-12-03T14:50:00Z",
  },
  nodes = [
    L.shell_node 0 "baseline-g0" 0 0 1,
    L.shell_node 1 "mine-g1" 4 1 1,
    L.shell_node 2 "compile-guard-g1" 8 2 1,
    L.condition_node 3 "gate-g1" 12 ["promote", "hold"] 3 1,
    L.shell_node 4 "mine-compile-guard-g2" 15 4 0,
    L.shell_node 5 "g1-held" 19 4 2,
    L.merge_node 6 "join-g2" 23 ["promote_branch", "hold_branch"] 5 1,
    L.shell_node 7 "matched-budget-controls" 26 6 1,
    L.condition_node 8 "blind-lockbox-gate" 30 ["promote", "hold"] 7 1,
    L.shell_node 9 "envlab-blind-lockbox" 33 8 0,
    L.shell_node 10 "lockbox-held" 37 8 2,
    L.merge_node 11 "join-lockbox" 41 ["promote_branch", "hold_branch"] 9 1,
    L.shell_node 12 "summary-report" 44 10 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 15 },
    { source = 14, target = 19 },
    { source = 16, target = 23 },
    { source = 20, target = 24 },
    { source = 25, target = 26 },
    { source = 27, target = 30 },
    { source = 31, target = 33 },
    { source = 32, target = 37 },
    { source = 34, target = 41 },
    { source = 38, target = 42 },
    { source = 43, target = 44 },
  ],
  configs = [
    L.shell 0 600 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$ROOT/data/evidence/nemotron_rsi_phase3}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/stage0-baseline.out\" 2> \"$W/logs/stage0-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage mine-g1 --ws-dir \"$W\" "
      ++ "> \"$W/logs/stage1-mine-g1.out\" 2> \"$W/logs/stage1-mine-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage compile-guard-g1 "
      ++ "--ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-0.5}\" "
      ++ "--epochs \"${RSI_EPOCHS:-2}\" "
      ++ "--lr \"${RSI_LR:-8e-5}\" "
      ++ "> \"$W/logs/stage2-compile-guard-g1.out\" 2> \"$W/logs/stage2-compile-guard-g1.err\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage decision-g1 --ws-dir \"$W\""
    ),
    L.condition 3 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 4 7200 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage gen2 "
      ++ "--ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-0.5}\" "
      ++ "--epochs \"${RSI_EPOCHS:-2}\" "
      ++ "--lr \"${RSI_LR:-8e-5}\" "
      ++ "> \"$W/logs/stage4-gen2.out\" 2> \"$W/logs/stage4-gen2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "printf 'G1_HELD' > \"$W/logs/stage5-g1-held.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge 6 "first" [],
    L.shell 7 7200 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage controls "
      ++ "--ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-0.5}\" "
      ++ "--epochs \"${RSI_EPOCHS:-2}\" "
      ++ "--lr \"${RSI_LR:-8e-5}\" "
      ++ "> \"$W/logs/stage7-controls.out\" 2> \"$W/logs/stage7-controls.err\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage decision-lockbox --ws-dir \"$W\""
    ),
    L.condition 8 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 9 900 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage lockbox --ws-dir \"$W\" "
      ++ "> \"$W/logs/stage9-lockbox.out\" 2> \"$W/logs/stage9-lockbox.err\"; "
      ++ "printf 'LOCKBOX_GRADED'"
    ),
    L.shell 10 60 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "printf 'LOCKBOX_HELD' > \"$W/logs/stage10-lockbox-held.out\"; "
      ++ "printf 'LOCKBOX_HELD'"
    ),
    L.merge 11 "first" [],
    L.shell 12 180 (
      L.prologue
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 -u \"$RSI/live_fork_rsi_runner.py\" stage summary --ws-dir \"$W\""
    ),
  ],
}
) | L.Workflow
