# Phase-1 Nemotron-3.5-Lightning + noble-ssa/0 Bootstrap & Verification DAG
#
# Topology (6 nodes, fan-out / fan-in + expression dependency):
#
#                     +--> [1: data-lab-custody] ------+
#   [0: build-b2-data]+--> [2: eval-model] ------------+--> [4: fanin-checks] --> [5: readiness-gate-and-report]
#                     +--> [3: trace-and-noble-check] -+
#
# Environment knobs (all optional; offline CPU dry-run by default):
#   RSI_LAB_ROOT            Repo root (default: $PWD)
#   RSI_WORKSPACE           Output directory for receipts (default: fresh /tmp dir)
#   NEMOTRON_EVAL_ENDPOINT  If set, hits live Spark vLLM endpoint; if empty, uses --dry-run-mock
#   NEMOTRON_EVAL_LABEL     Checkpoint label (default: B2)
#   DATA_LAB_BIN / TRACE_LAB_BIN / NOBLE_LOWER_BIN  Explicit compiled binary paths

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase1-bootstrap",
    description = "Phase-1 Nemotron-3.5-Lightning + noble-ssa/0 bootstrap, custody, eval, trace/noble parity, and readiness gate DAG",
    created = "2026-12-02T21:00:00Z",
    modified = "2026-12-02T21:00:00Z",
  },
  nodes = [
    L.shell_node 0 "build-b2-data" 0 0 1,
    L.shell_node 1 "data-lab-custody" 4 1 0,
    L.shell_node 2 "eval-model" 8 1 1,
    L.shell_node 3 "trace-and-noble-check" 12 1 2,
    L.merge_node 4 "fanin-checks" 16 ["data_lab", "eval_model", "trace_noble"] 2 1,
    L.shell_node 5 "readiness-gate-and-report" 20 3 1,
  ],
  edges = [
    # Fan-out from build-b2-data stdout (port 1) to the three parallel checks
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 1, target = 12 },
    # Fan-in from the three check stdouts (ports 5, 9, 13) into merge node 4
    { source = 5, target = 16 },
    { source = 9, target = 17 },
    { source = 13, target = 18 },
    # Merge output (port 19) into readiness-gate-and-report stdin (port 20)
    { source = 19, target = 20 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$(mktemp -d /tmp/rsi-phase1.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/data\" \"$W/logs\"; "
      ++ "python3 \"$RSI/bootstrap_nemotron.py\" build-data "
      ++ "--curriculum-version b2 --out-dir \"$W/data\" "
      ++ "> \"$W/build_data.json\" 2> \"$W/logs/build-b2-data.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/lab_bridges/data_lab_bridge.py\" "
      ++ "--dev \"$W/data/unified_bootstrap_train.jsonl\" "
      ++ "--eval \"$W/data/eval_edit_probes.jsonl\" "
      ++ "--anchor \"$W/data/chat_anchors_36.jsonl\" "
      ++ "--out \"$W/datalab\" "
      ++ "> \"$W/datalab.json\" 2> \"$W/logs/data-lab-custody.err\"; "
      ++ "printf 'data-lab-pass'"
    ),
    L.shell 2 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "LABEL=\"${NEMOTRON_EVAL_LABEL:-B2}\"; "
      ++ "if [ -n \"${NEMOTRON_EVAL_ENDPOINT:-}\" ]; then "
      ++ "  python3 \"$RSI/bootstrap_nemotron.py\" eval-model "
      ++ "  --endpoint \"$NEMOTRON_EVAL_ENDPOINT\" --label \"$LABEL\" "
      ++ "  --out \"$W/eval.json\" --readiness-out \"$W/readiness.json\" --data-dir \"$W/data\" "
      ++ "  > \"$W/eval_scorecard.md\" 2> \"$W/logs/eval-model.err\"; "
      ++ "else "
      ++ "  python3 \"$RSI/bootstrap_nemotron.py\" eval-model "
      ++ "  --dry-run-mock --label \"$LABEL\" "
      ++ "  --out \"$W/eval.json\" --readiness-out \"$W/readiness.json\" --data-dir \"$W/data\" "
      ++ "  > \"$W/eval_scorecard.md\" 2> \"$W/logs/eval-model.err\"; "
      ++ "fi; "
      ++ "printf 'eval-pass'"
    ),
    L.shell 3 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/trace_noble_check.py\" --workspace \"$W\" "
      ++ "> \"$W/logs/trace-noble.out\" 2> \"$W/logs/trace-noble.err\"; "
      ++ "printf 'trace-noble-pass'"
    ),
    L.merge 4 "all" ["data_lab", "eval_model", "trace_noble"],
    L.shell 5 180 (
      L.prologue
      ++ "python3 \"$STEPS/phase1_report.py\" --workspace \"{{ node:0:port:1|trim }}\""
    ),
  ],
}
) | L.Workflow
