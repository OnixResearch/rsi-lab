# Phase-4 (`Nemotron-GRPO-v1`) Contrastive Binary-Verifier RLVR / GRPO Self-RSI DAG (Lattice Nickel)
#
# 13 atomic, idempotent Lattice nodes (Stage-0 v2 post-Claude Opus 5.5 review `#533` M1-M7):
# wiring compiled Rust `data-lab` and 4-arm single-use blind external `environment-lab @ e2a873d` directly:
#
#   [0: baseline-g0-raw] -> [1: rollout-g1 + data-lab] -> [2: train-eval-g1 (G0_raw -> G1_GRPO, S1=24)]
#     -> [3: rollout-g2] -> [4: rollout-frozen-g0] -> [5: prepare-stage-b + data-lab]
#     -> [6: train-stage-b-grpo-batch (1 load: G2_GRPO + decoupled-IS frozen_G0_GRPO + unbiased placebo, S2=20)]
#     -> [7: eval-stage-b-arms] -> [8: decision-lockbox] -> [9: lockbox-condition]
#          |-- promote -> [10: envlab-blind-lockbox (4-arm single-use)] --+
#          +-- hold    -> [11: lockbox-held] -----------------------------+-> [12: join-lockbox]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase4-grpo-rlvr",
    description = "Phase-4 Nemotron-GRPO-v1: On-policy & decoupled-IS binary-verifier RLVR/GRPO Self-RSI (G0_raw->G1_GRPO->G2_GRPO, Schulman KL beta=0.04, P_null+WiSE-FT, N=128 eval incl. 32 brand-new OOF, 4-arm blind environment-lab lockbox)",
    created = "2026-12-04T14:30:00Z",
    modified = "2026-12-04T14:30:00Z",
  },
  nodes = [
    L.shell_node 0 "baseline-g0-raw" 0 0 1,
    L.shell_node 1 "rollout-g1" 4 1 1,
    L.shell_node 2 "train-eval-g1" 8 2 1,
    L.shell_node 3 "rollout-g2" 12 3 1,
    L.shell_node 4 "rollout-frozen-g0" 16 4 1,
    L.shell_node 5 "prepare-stage-b-and-datalab" 20 5 1,
    L.shell_node 6 "train-stage-b-grpo-batch" 24 6 1,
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
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/nemotron_rsi_phase4_grpo}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-baseline.out\" 2> \"$W/logs/00-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" rollout-g1 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P4_TEMP:-1.1}\" "
      ++ "> \"$W/logs/01-rollout-g1.out\" 2> \"$W/logs/01-rollout-g1.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase4-grpo-g1 "
      ++ "  --out \"$W/data_lab_pre_g1\" "
      ++ ">> \"$W/logs/01-rollout-g1.out\" 2>> \"$W/logs/01-rollout-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 4500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" train-eval-g1 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --exact-steps \"${RSI_P4_S1:-24}\" "
      ++ "--lr \"${RSI_P4_G1_LR:-1.5e-4}\" --kl-beta \"${RSI_P4_KL_BETA:-0.04}\" "
      ++ "> \"$W/logs/02-train-eval-g1.out\" 2> \"$W/logs/02-train-eval-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" rollout-g2 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P4_TEMP:-1.1}\" "
      ++ "> \"$W/logs/03-rollout-g2.out\" 2> \"$W/logs/03-rollout-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" rollout-frozen-g0 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P4_TEMP:-1.1}\" "
      ++ "> \"$W/logs/04-rollout-frozen-g0.out\" 2> \"$W/logs/04-rollout-frozen-g0.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" prepare-stage-b --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --exact-steps \"${RSI_P4_S2:-20}\" "
      ++ "> \"$W/logs/05-prepare-stage-b.out\" 2> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g2\" \"$W/data_lab_pre_frozen\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/g2_positive_lineage_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase4-grpo-g2 "
      ++ "  --out \"$W/data_lab_pre_g2\" "
      ++ ">> \"$W/logs/05-prepare-stage-b.out\" 2>> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/frozen_g0_positive_lineage_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron35-phase4-grpo-frozen "
      ++ "  --out \"$W/data_lab_pre_frozen\" "
      ++ ">> \"$W/logs/05-prepare-stage-b.out\" 2>> \"$W/logs/05-prepare-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 4500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" train-stage-b-grpo-batch --ws-dir \"$W\" "
      ++ "--exact-steps \"${RSI_P4_S2:-20}\" --lr \"${RSI_P4_G2_LR:-1e-4}\" --kl-beta \"${RSI_P4_KL_BETA:-0.04}\" "
      ++ "> \"$W/logs/06-train-stage-b-grpo-batch.out\" 2> \"$W/logs/06-train-stage-b-grpo-batch.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" eval-stage-b-arms --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-eval-stage-b-arms.out\" 2> \"$W/logs/07-eval-stage-b-arms.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" decision-lockbox --ws-dir \"$W\""
    ),
    L.condition 9 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 10 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" envlab-blind-lockbox --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/10-lockbox.out\" 2> \"{{ node:0:port:1|trim }}/logs/10-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 11 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/phase4_grpo_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/11-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/11-lockbox-held.err\"; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 12 "first" ["promote_branch", "hold_branch"],
  ],
}
) | L.Workflow
