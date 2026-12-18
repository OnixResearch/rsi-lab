# Phase-3c Untouched-Base Verifier-Feedback Compositional Synthesis Self-RSI DAG (Lattice Nickel)
#
# 15 atomic, idempotent Lattice nodes wiring compiled Rust `data-lab`, `environment-lab`,
# and `research-lab` directly (Stage-0 v2 post-Claude Opus 5.5 review `#527`):
#
#   [0: baseline-g0-raw] -> [1: mine-g1] -> [2: train-eval-g1] -> [3: mine-g2]
#     -> [4: prepare-g2-replay] -> [5: data-lab-lineage-audit] (Rust `data-lab`)
#     -> [6: train-eval-g2] -> [7: mine-frozen-g0-g2] -> [8: train-eval-frozen-g0]
#     -> [9: train-eval-placebo] -> [10: decision-lockbox] -> [11: lockbox-condition]
#          |-- promote -> [12: envlab-blind-lockbox] (4-arm single-use Rust `environment-lab`) --+
#          +-- hold    -> [13: lockbox-held] ---------------------------------------------------+-> [14: join-lockbox] (Merge First)
#
# Followed immediately by `workflows/nemotron-phase3-seal-verdict.ncl` for final
# multi-lab sealing (`data-lab` + `environment-lab` + `research-lab`).

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3c-base-rsi",
    description = "Phase-3c untouched-base (G0_raw) verifier-feedback compositional synthesis self-RSI (G0_raw->G1->G2, teacher_calls=0, 2-stage exact-step frozen_G0_fork, disjoint HELD_OUT_RETENTION_24, 4-arm blind environment-lab lockbox)",
    created = "2026-12-03T22:11:00Z",
    modified = "2026-12-03T22:11:00Z",
  },
  nodes = [
    L.shell_node 0 "baseline-g0-raw" 0 0 1,
    L.shell_node 1 "mine-g1" 4 1 1,
    L.shell_node 2 "train-eval-g1" 8 2 1,
    L.shell_node 3 "mine-g2" 12 3 1,
    L.shell_node 4 "prepare-g2-replay" 16 4 1,
    L.shell_node 5 "data-lab-lineage-audit" 20 5 1,
    L.shell_node 6 "train-eval-g2" 24 6 1,
    L.shell_node 7 "mine-frozen-g0-g2" 28 7 1,
    L.shell_node 8 "train-eval-frozen-g0" 32 8 1,
    L.shell_node 9 "train-eval-placebo" 36 9 1,
    L.shell_node 10 "decision-lockbox" 40 10 1,
    L.condition_node 11 "lockbox-condition" 44 ["promote", "hold"] 11 1,
    L.shell_node 12 "envlab-blind-lockbox" 47 12 0,
    L.shell_node 13 "lockbox-held" 51 12 2,
    L.merge_node 14 "join-lockbox" 55 ["promote_branch", "hold_branch"] 13 1,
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
    { source = 37, target = 40 },
    { source = 41, target = 44 },
    { source = 45, target = 47 },
    { source = 46, target = 51 },
    { source = 48, target = 55 },
    { source = 52, target = 56 },
  ],
  configs = [
    L.shell 0 1800 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/nemotron_rsi_phase3c}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/phase3c_stage.py\" baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-baseline.out\" 2> \"$W/logs/00-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" mine-g1 --ws-dir \"$W\" "
      ++ "> \"$W/logs/01-mine-g1.out\" 2> \"$W/logs/01-mine-g1.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3c-g1 "
      ++ "  --out \"$W/data_lab_pre_g1\" "
      ++ ">> \"$W/logs/01-mine-g1.out\" 2>> \"$W/logs/01-mine-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" train-eval-g1 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G1_EPOCHS:-3}\" --lr \"${RSI_G1_LR:-1e-4}\" "
      ++ "> \"$W/logs/02-train-eval-g1.out\" 2> \"$W/logs/02-train-eval-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" mine-g2 --ws-dir \"$W\" "
      ++ "> \"$W/logs/03-mine-g2.out\" 2> \"$W/logs/03-mine-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" prepare-g2-replay --ws-dir \"$W\" "
      ++ "> \"$W/logs/04-prepare-g2-replay.out\" 2> \"$W/logs/04-prepare-g2-replay.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g2\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --gen \"G2=$W/g2_self_discoveries_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3c-synth "
      ++ "  --out \"$W/data_lab_pre_g2\" "
      ++ "> \"$W/logs/05-data-lab.out\" 2> \"$W/logs/05-data-lab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" train-eval-g2 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G2_EPOCHS:-3}\" --lr \"${RSI_G2_LR:-8e-5}\" "
      ++ "> \"$W/logs/06-train-eval-g2.out\" 2> \"$W/logs/06-train-eval-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" mine-frozen-g0-g2 --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-mine-frozen-g0-g2.out\" 2> \"$W/logs/07-mine-frozen-g0-g2.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_frozen\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_self_discoveries.jsonl\" "
      ++ "  --gen \"G2=$W/frozen_g0_dev_g2_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase3c-frozen "
      ++ "  --out \"$W/data_lab_pre_frozen\" "
      ++ ">> \"$W/logs/07-mine-frozen-g0-g2.out\" 2>> \"$W/logs/07-mine-frozen-g0-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" train-eval-frozen-g0 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G2_EPOCHS:-3}\" --lr \"${RSI_G2_LR:-8e-5}\" "
      ++ "> \"$W/logs/08-train-eval-frozen-g0.out\" 2> \"$W/logs/08-train-eval-frozen-g0.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" train-eval-placebo --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --epochs \"${RSI_G2_EPOCHS:-3}\" --lr \"${RSI_G2_LR:-8e-5}\" "
      ++ "> \"$W/logs/09-train-eval-placebo.out\" 2> \"$W/logs/09-train-eval-placebo.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 10 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase3c_stage.py\" decision-lockbox --ws-dir \"$W\""
    ),
    L.condition 11 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 12 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "python3 \"$RSI/phase3c_stage.py\" envlab-blind-lockbox --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/12-lockbox.out\" 2> \"{{ node:0:port:1|trim }}/logs/12-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 13 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/phase3c_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/13-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/13-lockbox-held.err\"; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 14 "first" ["promote_branch", "hold_branch"],
  ],
}
) | L.Workflow
