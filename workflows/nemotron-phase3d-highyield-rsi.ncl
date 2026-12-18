# Phase-3d High-Yield Untouched-Base Compositional Synthesis Self-RSI DAG (Lattice Nickel)
#
# 13 atomic, idempotent Lattice nodes (Stage-0 v2 post-Claude Opus 5.5 review `#531`),
# wiring compiled Rust `data-lab`, `environment-lab` (4-arm e2a873d), and single-load
# Stage-B batch training directly:
#
#   [0: baseline-g0-raw] -> [1: mine-g1 + data-lab] -> [2: train-eval-g1]
#     -> [3: mine-g2] -> [4: mine-frozen-g0-g2] -> [5: prepare-stage-b + data-lab]
#     -> [6: train-stage-b-batch (1 load for G2/frozen/placebo)] -> [7: eval-stage-b-arms]
#     -> [8: decision-lockbox] -> [9: lockbox-condition]
#          |-- promote -> [10: envlab-blind-lockbox (4-arm single-use)] --+
#          +-- hold    -> [11: lockbox-held] -----------------------------+-> [12: join-lockbox]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3d-highyield-rsi",
    description = "Phase-3d high-yield untouched-base synthesis RSI (G0_raw->G1->G2, single-load Stage-B batch, cross-family deranged placebo, N=128 eval incl. 32 OOF-transfer, 4-arm blind environment-lab lockbox)",
    created = "2026-12-04T10:36:00Z",
    modified = "2026-12-04T10:36:00Z",
  },
  nodes = [
    L.shell_node 0 "baseline-g0-raw" 0 0 1,
    L.shell_node 1 "mine-g1" 4 1 1,
    L.shell_node 2 "train-eval-g1" 8 2 1,
    L.shell_node 3 "mine-g2" 12 3 1,
    L.shell_node 4 "mine-frozen-g0-g2" 16 4 1,
    L.shell_node 5 "prepare-stage-b-and-datalab" 20 5 1,
    L.shell_node 6 "train-stage-b-batch" 24 6 1,
    L.shell_node 7 "eval-stage-b-arms" 28 7 1,
    L.shell_node 8 "decision-lockbox" 32 8 1,
    L.condition_node 9 "lockbox-condition" 36 ["promote", "hold"] 9 1,
    L.shell_node 10 "envlab-blind-lockbox" 39 10 0,
    L.shell_node 11 "lockbox-held" 43 10 2,
    L.merge_node 12 "join-lockbox" 47 ["promote_branch", "hold_branch"] 11 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 20 },
    { source = 21, target = 24 },
    { source = 25, target = 28 },
    { source = 29, target = 32 },
    { source = 33, target = 36 },
    { source = 37, target = 39 },
    { source = 38, target = 43 },
    { source = 40, target = 47 },
    { source = 44, target = 48 },
  ],
  configs = [
    L.shell 0 1800 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/nemotron_rsi_phase3d}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/phase3d_stage.py\" baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-baseline.out\" 2> \"$W/logs/00-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" mine-g1 --ws-dir \"$W\" "
      ++ "> \"$W/logs/01-mine-g1.out\" 2> \"$W/logs/01-mine-g1.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3d-g1 "
      ++ "  --out \"$W/data_lab_pre_g1\" "
      ++ ">> \"$W/logs/01-mine-g1.out\" 2>> \"$W/logs/01-mine-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" train-eval-g1 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G1_EPOCHS:-3}\" --lr \"${RSI_G1_LR:-1.5e-4}\" "
      ++ "> \"$W/logs/02-train-eval-g1.out\" 2> \"$W/logs/02-train-eval-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" mine-g2 --ws-dir \"$W\" "
      ++ "> \"$W/logs/03-mine-g2.out\" 2> \"$W/logs/03-mine-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" mine-frozen-g0-g2 --ws-dir \"$W\" "
      ++ "> \"$W/logs/04-mine-frozen-g0-g2.out\" 2> \"$W/logs/04-mine-frozen-g0-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" prepare-stage-b --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G2_EPOCHS:-3}\" "
      ++ "> \"$W/logs/05-prepare-stage-b.out\" 2> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g2\" \"$W/data_lab_pre_frozen\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --gen \"G2=$W/g2_self_discoveries_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3d-g2 "
      ++ "  --out \"$W/data_lab_pre_g2\" "
      ++ ">> \"$W/logs/05-prepare-stage-b.out\" 2>> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --gen \"G2=$W/frozen_g0_dev_g2_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3d-frozen "
      ++ "  --out \"$W/data_lab_pre_frozen\" "
      ++ ">> \"$W/logs/05-prepare-stage-b.out\" 2>> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 4500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" train-stage-b-batch --ws-dir \"$W\" "
      ++ "--lr \"${RSI_G2_LR:-1e-4}\" "
      ++ "> \"$W/logs/06-train-stage-b-batch.out\" 2> \"$W/logs/06-train-stage-b-batch.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" eval-stage-b-arms --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-eval-stage-b-arms.out\" 2> \"$W/logs/07-eval-stage-b-arms.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3d_stage.py\" decision-lockbox --ws-dir \"$W\""
    ),
    L.condition 9 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 10 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "python3 \"$RSI/phase3d_stage.py\" envlab-blind-lockbox --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/10-lockbox.out\" 2> \"{{ node:0:port:1|trim }}/logs/10-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 11 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/phase3d_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/11-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/11-lockbox-held.err\"; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 12 "first" ["promote_branch", "hold_branch"],
  ],
}
) | L.Workflow
