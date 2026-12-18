# "Lattice Fixes Lattice" Bounded Acyclic Self-Improvement Workflow (Host A -> Candidate B)
#
# Topology (12 nodes: intake -> triage -> 3-worker parallel fan-out -> merge(all)
#           -> candidate-build-and-gate -> condition(pass|fail) -> merge(first) -> final-summary):
#
#   [0: intake-and-worktree] -> [1: triage-planner]
#     |-> [2: worker-engine (slice_0)] --+
#     |-> [3: worker-cli    (slice_1)] --+-> [5: merge-workers (all)] -> [6: candidate-build-and-gate]
#     +-> [4: worker-dx     (slice_2)] --+
#                                          -> [7: self-improve-gate (pass: eq:PASS, fail: eq:FAIL)]
#                                               |-- pass -> [8: publish-pr-and-release] -----+
#                                               +-- fail -> [9: archive-failure-and-cleanup] +-> [10: merge-outcome (first)] -> [11: final-summary]
#
# Environment knobs:
#   RSI_LAB_ROOT              Repo root (default: $PWD)
#   RSI_WORKSPACE             Output directory for receipts (default: fresh /tmp dir)
#   LATTICE_SELF_IMPROVE_MODE dry_run (default, 0 external side effects) | live
#   LATTICE_ISSUE_REF         Target issue reference (default: OnixResearch/lattice#self-improve-dryrun)
#   LATTICE_FORCE_GATE_FAIL   Set to 1 to force candidate gate FAIL path (default: 0)
#   LATTICE_HOST_BIN          Host Lattice A binary path to verify untouched

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "lattice-self-improve",
    description = "Bounded Host Lattice A -> Candidate Lattice B acyclic self-improvement DAG with disjoint 3-worker swarm fan-out and fail-closed promotion gate",
    created = "2026-12-02T21:45:00Z",
    modified = "2026-12-02T21:45:00Z",
  },
  nodes = [
    L.shell_node 0 "intake-and-worktree" 0 0 1,
    L.shell_node 1 "triage-planner" 4 1 1,
    L.shell_node 2 "worker-engine" 8 2 0,
    L.shell_node 3 "worker-cli" 12 2 1,
    L.shell_node 4 "worker-dx" 16 2 2,
    L.merge_node 5 "merge-workers" 20 ["worker_engine", "worker_cli", "worker_dx"] 3 1,
    L.shell_node 6 "candidate-build-and-gate" 24 4 1,
    L.condition_node 7 "self-improve-gate" 28 ["pass", "fail"] 5 1,
    L.shell_node 8 "publish-pr-and-release" 31 6 0,
    L.shell_node 9 "archive-failure-and-cleanup" 35 6 2,
    L.merge_node 10 "merge-outcome" 39 ["pass_branch", "fail_branch"] 7 1,
    L.shell_node 11 "final-summary" 42 8 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 5, target = 12 },
    { source = 5, target = 16 },
    { source = 9, target = 20 },
    { source = 13, target = 21 },
    { source = 17, target = 22 },
    { source = 23, target = 24 },
    { source = 25, target = 28 },
    { source = 29, target = 31 },
    { source = 30, target = 35 },
    { source = 32, target = 39 },
    { source = 36, target = 40 },
    { source = 41, target = 42 },
  ],
  configs = [
    L.shell 0 180 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$(mktemp -d /tmp/lattice-self-improve.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$STEPS/lattice_self_improve.py\" intake --workspace \"$W\" "
      ++ "> \"$W/logs/intake.out\" 2> \"$W/logs/intake.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lattice_self_improve.py\" triage --workspace \"$W\" "
      ++ "> \"$W/logs/triage.out\" 2> \"$W/logs/triage.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lattice_self_improve.py\" worker --workspace \"$W\" "
      ++ "--worker worker-engine --slice slice_0"
    ),
    L.shell 3 600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lattice_self_improve.py\" worker --workspace \"$W\" "
      ++ "--worker worker-cli --slice slice_1"
    ),
    L.shell 4 600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lattice_self_improve.py\" worker --workspace \"$W\" "
      ++ "--worker worker-dx --slice slice_2"
    ),
    L.merge 5 "all" ["worker_engine", "worker_cli", "worker_dx"],
    L.shell 6 1200 (
      L.prologue
      ++ "python3 \"$STEPS/lattice_self_improve.py\" gate "
      ++ "--workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.condition 7 [
      { label = "pass", predicate = "eq:PASS" },
      { label = "fail", predicate = "eq:FAIL" },
    ],
    L.shell 8 300 (
      L.prologue
      ++ "python3 \"$STEPS/lattice_self_improve.py\" publish "
      ++ "--workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.shell 9 300 (
      L.prologue
      ++ "python3 \"$STEPS/lattice_self_improve.py\" cleanup-fail "
      ++ "--workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.merge 10 "first" ["pass_branch", "fail_branch"],
    L.shell 11 120 (
      L.prologue
      ++ "python3 \"$STEPS/lattice_self_improve.py\" summary "
      ++ "--workspace \"{{ node:0:port:1|trim }}\""
    ),
  ],
}
) | L.Workflow
