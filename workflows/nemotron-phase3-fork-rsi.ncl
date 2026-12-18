# Phase-3 Autonomous Forked-Clone Self-RSI (G0* -> G1 -> G2, teacher_calls = 0) DAG
#
# Topology (8 nodes, fail-closed condition gate + merge + expression dependency):
#
#   [0: preflight-readiness] -> [1: fork-rsi-loop] -> [2: audit-custody]
#     -> [3: blind-lockbox-gate]
#          |-- promote -> [4: envlab-blind-lockbox] --+
#          +-- hold    -> [5: lockbox-held] ----------+-> [6: join-lockbox] -> [7: summary-report]
#
# Environment knobs (all optional; offline CPU dry-run by default):
#   RSI_LAB_ROOT             Repo root (default: $PWD)
#   RSI_WORKSPACE            Output directory for receipts (default: fresh /tmp dir)
#   RSI_READINESS_RECEIPT    Signed Phase-2 readiness receipt (required when RSI_FORK_LIVE=1)
#   RSI_FORK_LIVE            Set to 1 for live Dual-Spark endpoints (default: 0 offline mock)
#   RSI_OFFLINE_SCENARIO     Offline mock scenario (default: standard_g0_g1_g2; try placebo_attempt to test HOLD)
#   RSI_GENERATIONS          Stacked generations (default: 2)
#   RSI_ROOT_CHECKPOINT_DIR  Immutable G0 checkpoint dir (required when RSI_FORK_LIVE=1)
#   RSI_PARENT_ENDPOINT / RSI_FORK_ENDPOINT  Live Dual-Spark vLLM endpoints
#   DATA_LAB_BIN / TRACE_LAB_BIN / ENVLAB_BIN / NOBLE_LOWER_BIN  Compiled binary overrides

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3-fork-rsi",
    description = "Phase-3 autonomous forked-clone self-RSI (G0*->G1->G2, teacher_calls=0) with fail-closed blind environment-lab lockbox gate",
    created = "2026-12-02T21:00:00Z",
    modified = "2026-12-02T21:00:00Z",
  },
  nodes = [
    L.shell_node 0 "preflight-readiness" 0 0 1,
    L.shell_node 1 "fork-rsi-loop" 4 1 1,
    L.shell_node 2 "audit-custody" 8 2 1,
    L.condition_node 3 "blind-lockbox-gate" 12 ["promote", "hold"] 3 1,
    L.shell_node 4 "envlab-blind-lockbox" 15 4 0,
    L.shell_node 5 "lockbox-held" 19 4 2,
    L.merge_node 6 "join-lockbox" 23 ["promote_branch", "hold_branch"] 5 1,
    L.shell_node 7 "summary-report" 26 6 1,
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
  ],
  configs = [
    L.shell 0 180 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$(mktemp -d /tmp/rsi-phase3.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "if [ -n \"${RSI_READINESS_RECEIPT:-}\" ]; then "
      ++ "  cp \"$RSI_READINESS_RECEIPT\" \"$W/readiness_receipt.json\"; "
      ++ "  printf 'provided' > \"$W/readiness_source.txt\"; "
      ++ "else "
      ++ "  python3 \"$RSI/readiness_gate.py\" --sample-pass "
      ++ "  --output \"$W/readiness_receipt.json\" "
      ++ "  > \"$W/logs/sample-readiness.out\" 2> \"$W/logs/sample-readiness.err\"; "
      ++ "  printf 'sample_pass_dry_run' > \"$W/readiness_source.txt\"; "
      ++ "fi; "
      ++ "python3 \"$STEPS/phase3_steps.py\" preflight --workspace \"$W\" "
      ++ "> \"$W/logs/preflight.out\" 2> \"$W/logs/preflight.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 7200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "GENS=\"${RSI_GENERATIONS:-2}\"; "
      ++ "if [ \"${RSI_FORK_LIVE:-0}\" = \"1\" ]; then "
      ++ "  python3 \"$RSI/fork_rsi_loop.py\" "
      ++ "  --workspace-dir \"$W/fork\" "
      ++ "  --root-checkpoint-dir \"$RSI_ROOT_CHECKPOINT_DIR\" "
      ++ "  --readiness-receipt \"$W/readiness_receipt.json\" "
      ++ "  --generations \"$GENS\" "
      ++ "  --parent-endpoint \"${RSI_PARENT_ENDPOINT:-http://gb10-node-1:8101/v1}\" "
      ++ "  --fork-endpoint \"${RSI_FORK_ENDPOINT:-http://gb10-node-2:8101/v1}\" "
      ++ "  > \"$W/campaign.json\" 2> \"$W/logs/fork-rsi-loop.err\"; "
      ++ "else "
      ++ "  python3 \"$RSI/fork_rsi_loop.py\" --dry-run-offline "
      ++ "  --offline-scenario \"${RSI_OFFLINE_SCENARIO:-standard_g0_g1_g2}\" "
      ++ "  --workspace-dir \"$W/fork\" "
      ++ "  --readiness-receipt \"$W/readiness_receipt.json\" "
      ++ "  --generations \"$GENS\" "
      ++ "  > \"$W/campaign.json\" 2> \"$W/logs/fork-rsi-loop.err\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/phase3_steps.py\" audit --workspace \"$W\" "
      ++ "> \"$W/logs/audit.out\" 2> \"$W/logs/audit.err\"; "
      ++ "python3 \"$STEPS/phase3_steps.py\" gate --workspace \"$W\""
    ),
    L.condition 3 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 4 600 (
      L.prologue
      ++ "DECISION=$(cat); "
      ++ "python3 \"$STEPS/phase3_steps.py\" lockbox "
      ++ "--workspace \"{{ node:0:port:1|trim }}\" --decision \"$DECISION\""
    ),
    L.shell 5 60 (
      L.prologue
      ++ "DECISION=$(cat); "
      ++ "python3 \"$STEPS/phase3_steps.py\" lockbox "
      ++ "--workspace \"{{ node:0:port:1|trim }}\" --decision \"$DECISION\" --hold-branch"
    ),
    L.merge 6 "first" ["promote_branch", "hold_branch"],
    L.shell 7 180 (
      L.prologue
      ++ "python3 \"$STEPS/phase3_steps.py\" summary --workspace \"{{ node:0:port:1|trim }}\""
    ),
  ],
}
) | L.Workflow
