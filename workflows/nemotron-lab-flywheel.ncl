# Unified 8-Lab OnixResearch RSI Flywheel DAG (Lattice Nickel)
#
# Wires ALL 8 OnixResearch `*-lab` compiled Rust binaries into one typed
# parallel fan-out / fan-in + conditional Merge(First) Lattice workflow:
#
#   [0: prepare-flywheel]
#     |--+--> [1: data-lab-lineage]       (OnixResearch/data-lab)
#     |  +--> [2: trace-lab-diff]         (OnixResearch/trace-lab)
#     |  +--> [3: compiler-lab-fuzz]      (OnixResearch/compiler-lab)
#     |  +--> [4: memory-lab-ab]          (OnixResearch/memory-lab)
#     |  +--> [5: systems-lab-custody]    (OnixResearch/systems-lab)
#     |  +--> [6: inference-lab-ssm]      (OnixResearch/inference-lab)
#     |  +--> [7: env-lab-calibration]    (OnixResearch/environment-lab)
#     v
#   [8: join-seven-labs] (merge "all")
#     v
#   [9: research-lab-gate]                (OnixResearch/research-lab -> PROMOTE | HOLD)
#     v
#   [10: promotion-condition]
#     |-- promote --> [11: render-publish-receipts] --+
#     +-- hold    --> [12: record-hold-diagnostic]  --+-> [13: join-verdict] (merge "first")
#                                                           v
#                                                         [14: flywheel-summary]
#
# Environment knobs (all optional):
#   RSI_LAB_ROOT           Repo root (default: $PWD)
#   RSI_WORKSPACE          Output directory (default: fresh /tmp dir)
#   RSI_FLYWHEEL_SCENARIO  "promote" (default) or "hold" (tests physical branch skip + Merge(First))

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-lab-flywheel",
    description = "Unified 8-Lab OnixResearch RSI Flywheel DAG (data, trace, compiler, memory, systems, inference, environment, research) with conditional Merge(First) gating",
    created = "2026-12-03T19:45:00Z",
    modified = "2026-12-03T19:45:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-flywheel" 0 0 3,
    L.shell_node 1 "data-lab-lineage" 4 1 0,
    L.shell_node 2 "trace-lab-diff" 8 1 1,
    L.shell_node 3 "compiler-lab-fuzz" 12 1 2,
    L.shell_node 4 "memory-lab-ab" 16 1 3,
    L.shell_node 5 "systems-lab-custody" 20 1 4,
    L.shell_node 6 "inference-lab-ssm" 24 1 5,
    L.shell_node 7 "env-lab-calibration" 28 1 6,
    L.merge_node 8 "join-seven-labs" 32 ["data", "trace", "compiler", "memory", "systems", "inference", "env"] 2 3,
    L.shell_node 9 "research-lab-gate" 40 3 3,
    L.condition_node 10 "promotion-condition" 44 ["promote", "hold"] 4 3,
    L.shell_node 11 "render-publish-receipts" 47 5 2,
    L.shell_node 12 "record-hold-diagnostic" 51 5 4,
    L.merge_node 13 "join-verdict" 55 ["promote_branch", "hold_branch"] 6 3,
    L.shell_node 14 "flywheel-summary" 58 7 3,
  ],
  edges = [
    # Fan-out from prepare-flywheel stdout (port 1) to 7 parallel labs
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 1, target = 12 },
    { source = 1, target = 16 },
    { source = 1, target = 20 },
    { source = 1, target = 24 },
    { source = 1, target = 28 },
    # Fan-in from 7 parallel labs into merge node 8 (ports 32..38)
    { source = 5, target = 32 },
    { source = 9, target = 33 },
    { source = 13, target = 34 },
    { source = 17, target = 35 },
    { source = 21, target = 36 },
    { source = 25, target = 37 },
    { source = 29, target = 38 },
    # Merge output (port 39) -> research-lab-gate stdin (port 40)
    { source = 39, target = 40 },
    # research-lab-gate stdout (port 41) -> promotion-condition value (port 44)
    { source = 41, target = 44 },
    # promotion-condition promote (45) -> render-publish-receipts (47)
    # promotion-condition hold (46)    -> record-hold-diagnostic (51)
    { source = 45, target = 47 },
    { source = 46, target = 51 },
    # Branch outputs (48, 52) -> join-verdict merge "first" (55, 56)
    { source = 48, target = 55 },
    { source = 52, target = 56 },
    # join-verdict merged (57) -> flywheel-summary stdin (58)
    { source = 57, target = 58 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$(mktemp -d /tmp/rsi-flywheel.XXXXXX)}\"; "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" prepare --workspace \"$W\""
    ),
    L.shell 1 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" data-lab --workspace \"$W\""
    ),
    L.shell 2 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" trace-lab --workspace \"$W\""
    ),
    L.shell 3 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" compiler-lab --workspace \"$W\""
    ),
    L.shell 4 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" memory-lab --workspace \"$W\""
    ),
    L.shell 5 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" systems-lab --workspace \"$W\""
    ),
    L.shell 6 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" inference-lab --workspace \"$W\""
    ),
    L.shell 7 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" env-lab --workspace \"$W\""
    ),
    L.merge 8 "all" ["data", "trace", "compiler", "memory", "systems", "inference", "env"],
    L.shell 9 180 (
      L.prologue
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" research-gate --workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.condition 10 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 11 180 (
      L.prologue
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" render-publish --workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.shell 12 180 (
      L.prologue
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" record-hold --workspace \"{{ node:0:port:1|trim }}\""
    ),
    L.merge 13 "first" ["promote_branch", "hold_branch"],
    L.shell 14 180 (
      L.prologue
      ++ "python3 \"$STEPS/lab_flywheel_steps.py\" summary --workspace \"{{ node:0:port:1|trim }}\""
    ),
  ],
}
) | L.Workflow
