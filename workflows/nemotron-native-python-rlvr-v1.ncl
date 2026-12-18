# Phase-6 (`Nemotron-Native-Python-RLVR-v1`) Native-Syntax Python Algorithmic Dr. GRPO DAG (Lattice Nickel)
#
# 17 atomic, idempotent Lattice nodes (Wave 1 of 3 sequential flagship waves):
#   [0: baseline-g0-raw] -> [1: rollout-g1 + data-lab] -> [2: train-guard-g1 (G0->G1, DEV_GUARD only)]
#     -> [3: g1-dev-gate (CONTINUE vs STOP_DEV)]
#          |-- STOP_DEV -> [4: dev-hold-seal] -----------------------------------------------------------------------+
#          +-- CONTINUE -> [5: eval-g1-confirm (hot G1 on EVAL 96)] -> [6: rollout-g2] -> [7: rollout-frozen-g0]     |
#                            -> [8: prepare-stage-b + data-lab] -> [9: train-stage-b (1 load: G2/placebo/frozen)]    |
#                            -> [10: eval-stage-b (placebo -> frozen -> G2 hot)] -> [11: decision-lockbox]           |
#                            -> [12: lockbox-condition (PROMOTE vs HOLD)]                                            |
#                                 |-- PROMOTE -> [13: blind-python-lockbox (4-arm)] --+                              |
#                                 +-- HOLD    -> [14: lockbox-held] ------------------+-> [15: join-lockbox] --------+-> [16: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-native-python-rlvr-v1",
    description = "Phase-6 Nemotron-Native-Python-RLVR-v1: Native Python 3 algorithmic Dr. GRPO Self-RSI (G0->G1->G2, zero synthetic-DSL syntax tax, matched-denominator Dr. GRPO L=512, kl_beta=0.025, rank=32, early-stop DEV gate, 4-arm single-use blind Python lockbox)",
    created = "2026-12-05T03:18:00Z",
    modified = "2026-12-05T03:18:00Z",
  },
  nodes = [
    L.shell_node 0 "baseline-g0-raw" 0 0 1,
    L.shell_node 1 "rollout-g1-and-datalab" 4 1 1,
    L.shell_node 2 "train-guard-g1" 8 2 1,
    L.condition_node 3 "g1-dev-gate" 12 ["continue", "stop_dev"] 3 1,
    L.shell_node 4 "dev-hold-seal" 15 4 2,
    L.shell_node 5 "eval-g1-confirm" 19 4 0,
    L.shell_node 6 "rollout-g2" 23 5 0,
    L.shell_node 7 "rollout-frozen-g0" 27 6 0,
    L.shell_node 8 "prepare-stage-b-and-datalab" 31 7 0,
    L.shell_node 9 "train-stage-b" 35 8 0,
    L.shell_node 10 "eval-stage-b" 39 9 0,
    L.shell_node 11 "decision-lockbox" 43 10 0,
    L.condition_node 12 "lockbox-condition" 47 ["promote", "hold"] 11 0,
    L.shell_node 13 "blind-python-lockbox" 50 12 0,
    L.shell_node 14 "lockbox-held" 54 12 1,
    L.merge_node 15 "join-lockbox" 58 ["promote_branch", "hold_branch"] 13 0,
    L.merge_node 16 "join-final" 61 ["eval_branch", "dev_hold_branch"] 14 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 19 },
    { source = 14, target = 15 },
    { source = 20, target = 23 },
    { source = 24, target = 27 },
    { source = 28, target = 31 },
    { source = 32, target = 35 },
    { source = 36, target = 39 },
    { source = 40, target = 43 },
    { source = 44, target = 47 },
    { source = 48, target = 50 },
    { source = 49, target = 54 },
    { source = 51, target = 58 },
    { source = 55, target = 59 },
    { source = 60, target = 61 },
    { source = 16, target = 62 },
  ],
  configs = [
    L.shell 0 1800 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/nemotron_native_python_rlvr_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/phase6_python_stage.py\" baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-baseline.out\" 2> \"$W/logs/00-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" rollout-g1 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P6_TEMP:-1.05}\" "
      ++ "> \"$W/logs/01-rollout-g1.out\" 2> \"$W/logs/01-rollout-g1.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron-native-python-rlvr-v1-g1 "
      ++ "  --out \"$W/data_lab_pre_g1\" "
      ++ ">> \"$W/logs/01-rollout-g1.out\" 2>> \"$W/logs/01-rollout-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 4500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" train-guard-g1 --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --exact-steps \"${RSI_P6_S1:-16}\" "
      ++ "--lr \"${RSI_P6_G1_LR:-2.0e-4}\" --kl-beta \"${RSI_P6_KL_BETA:-0.025}\" "
      ++ "--lora-rank \"${RSI_P6_RANK:-32}\" --lora-alpha \"${RSI_P6_ALPHA:-64.0}\" "
      ++ "2> \"$W/logs/02-train-guard-g1.err\""
    ),
    L.condition 3 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 4 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "python3 \"$RSI/phase6_python_stage.py\" dev-hold-seal --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/04-dev-hold.out\" 2> \"{{ node:0:port:1|trim }}/logs/04-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 5 1800 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/phase6_python_stage.py\" eval-g1-confirm --ws-dir \"$W\" "
      ++ "> \"$W/logs/05-eval-g1-confirm.out\" 2> \"$W/logs/05-eval-g1-confirm.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" rollout-g2 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P6_TEMP:-1.05}\" "
      ++ "> \"$W/logs/06-rollout-g2.out\" 2> \"$W/logs/06-rollout-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" rollout-frozen-g0 --ws-dir \"$W\" "
      ++ "--sampling-temp \"${RSI_P6_TEMP:-1.05}\" "
      ++ "> \"$W/logs/07-rollout-frozen-g0.out\" 2> \"$W/logs/07-rollout-frozen-g0.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" prepare-stage-b --ws-dir \"$W\" "
      ++ "--merge-scale \"${RSI_MERGE_SCALE:-1.0}\" --lora-rank \"${RSI_P6_RANK:-32}\" --lora-alpha \"${RSI_P6_ALPHA:-64.0}\" "
      ++ "> \"$W/logs/08-prepare-stage-b.out\" 2> \"$W/logs/08-prepare-stage-b.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g2\" \"$W/data_lab_pre_frozen\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/g2_positive_lineage_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron-native-python-rlvr-v1-g2 "
      ++ "  --out \"$W/data_lab_pre_g2\" "
      ++ ">> \"$W/logs/08-prepare-stage-b.out\" 2>> \"$W/logs/08-prepare-stage-b.err\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/frozen_g0_positive_lineage_clean.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron-native-python-rlvr-v1-frozen "
      ++ "  --out \"$W/data_lab_pre_frozen\" "
      ++ ">> \"$W/logs/08-prepare-stage-b.out\" 2>> \"$W/logs/08-prepare-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 4500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--exact-steps \"${RSI_P6_S2:-14}\" --lr \"${RSI_P6_G2_LR:-1.8e-4}\" --kl-beta \"${RSI_P6_KL_BETA:-0.025}\" "
      ++ "> \"$W/logs/09-train-stage-b.out\" 2> \"$W/logs/09-train-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 10 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/10-eval-stage-b.out\" 2> \"$W/logs/10-eval-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 11 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/phase6_python_stage.py\" decision-lockbox --ws-dir \"$W\" "
      ++ "2> \"$W/logs/11-decision-lockbox.err\""
    ),
    L.condition 12 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 13 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "python3 \"$RSI/phase6_python_stage.py\" blind-lockbox --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/13-lockbox.out\" 2> \"{{ node:0:port:1|trim }}/logs/13-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 14 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/phase6_python_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/14-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/14-lockbox-held.err\"; "
      ++ "printf 'hold-done'"
    ),
    L.merge 15 "first" ["promote_branch", "hold_branch"],
    L.merge 16 "first" ["eval_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
