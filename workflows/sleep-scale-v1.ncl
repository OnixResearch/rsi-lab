# Pillar 2 (`Sleep-Scale-v1`): High-Volume System-2-to-System-1 Consolidation DAG on Nemotron-3.5 MoE (Lattice Nickel)
#
# 17 atomic, idempotent Lattice nodes (Stage-B split into 3 separate resumable arm nodes) wiring Rust `data-lab` & `environment-lab`:
#   [0: prepare-corpus-and-datalab] -> [1: baseline-g0-raw] -> [2: search-g1-and-datalab]
#     -> [3: consolidate-guard-g1 (200 steps, DEV_GUARD_64 only)]
#     -> [4: g1-dev-gate (CONTINUE vs STOP_DEV)]
#          |-- STOP_DEV -> [5: dev-hold-seal] -----------------------------------------------------------------------+
#          +-- CONTINUE -> [6: search-g2-and-frozen + data-lab]                                                      |
#                            -> [7: consolidate-g2] -> [8: consolidate-frozen-g0] -> [9: consolidate-placebo]        |
#                            -> [10: eval-stage-b (EVAL_CONFIRM_192 + OOF_CHAT_64 + RET_CODING_48)]                  |
#                            -> [11: decision-lockbox] -> [12: lockbox-condition (PROMOTE vs HOLD)]                  |
#                                 |-- PROMOTE -> [13: blind-envlab-lockbox] --+                                      |
#                                 +-- HOLD    -> [14: lockbox-held] ----------+-> [15: join-lockbox] ----------------+-> [16: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "sleep-scale-v1",
    description = "Pillar 2 Sleep-Scale-v1: System-2-to-System-1 Surgical MoE Consolidation on Nemotron-3.5-30B-A3B (fused NemotronHExperts routed-expert LoRA, 12-worker parallel vLLM search, 3 separate resumable Stage-B arm nodes, Rust data-lab & blind environment-lab python-algo lockbox)",
    created = "2026-12-05T17:55:00Z",
    modified = "2026-12-05T20:05:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-corpus-and-datalab" 0 0 1,
    L.shell_node 1 "baseline-g0-raw" 4 1 1,
    L.shell_node 2 "search-g1-and-datalab" 8 2 1,
    L.shell_node 3 "consolidate-guard-g1" 12 3 1,
    L.condition_node 4 "g1-dev-gate" 16 ["continue", "stop_dev"] 4 1,
    L.shell_node 5 "dev-hold-seal" 19 5 2,
    L.shell_node 6 "search-g2-and-frozen" 23 5 0,
    L.shell_node 7 "consolidate-g2" 27 6 0,
    L.shell_node 8 "consolidate-frozen-g0" 31 7 0,
    L.shell_node 9 "consolidate-placebo" 35 8 0,
    L.shell_node 10 "eval-stage-b" 39 9 0,
    L.shell_node 11 "decision-lockbox" 43 10 0,
    L.condition_node 12 "lockbox-condition" 47 ["promote", "hold"] 11 0,
    L.shell_node 13 "blind-envlab-lockbox" 50 12 0,
    L.shell_node 14 "lockbox-held" 54 12 1,
    L.merge_node 15 "join-lockbox" 58 ["promote_branch", "hold_branch"] 13 0,
    L.merge_node 16 "join-final" 61 ["eval_branch", "dev_hold_branch"] 14 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 23 },
    { source = 18, target = 19 },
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
    { source = 20, target = 62 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/sleep_scale_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-prepare-corpus.out\" 2> \"$W/logs/00-prepare-corpus.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_corpus_audit\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "  --gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id sleep-scale-v1-corpus "
      ++ "  --out \"$W/data_lab_corpus_audit\" "
      ++ ">> \"$W/logs/00-prepare-corpus.out\" 2>> \"$W/logs/00-prepare-corpus.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" baseline --ws-dir \"$W\" "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--model-id \"${RSI_SS_MODEL_ID:-nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "> \"$W/logs/01-baseline.out\" 2> \"$W/logs/01-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 10800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" search-g1 --ws-dir \"$W\" "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--model-id \"${RSI_SS_MODEL_ID:-nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "--repair-turns \"${RSI_SS_TURNS:-3}\" "
      ++ "> \"$W/logs/02-search-g1.out\" 2> \"$W/logs/02-search-g1.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id sleep-scale-v1-g1 "
      ++ "  --out \"$W/data_lab_pre_g1\" "
      ++ ">> \"$W/logs/02-search-g1.out\" 2>> \"$W/logs/02-search-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 14400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" consolidate-guard-g1 --ws-dir \"$W\" "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--base-model-dir \"${RSI_SS_BASE_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "--exact-steps \"${RSI_SS_S1:-200}\" --lr \"${RSI_SS_G1_LR:-1.2e-4}\" "
      ++ "--kl-beta \"${RSI_SS_KL_BETA:-0.03}\" --lora-rank \"${RSI_SS_RANK:-32}\" "
      ++ "--lora-alpha \"${RSI_SS_ALPHA:-64.0}\" --merge-scale \"${RSI_SS_MERGE:-0.85}\" "
      ++ "2> \"$W/logs/03-consolidate-guard-g1.err\""
    ),
    L.condition 4 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 5 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" dev-hold-seal --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/05-dev-hold.out\" 2> \"{{ node:0:port:1|trim }}/logs/05-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 6 10800 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" search-g2-and-frozen --ws-dir \"$W\" "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" --repair-turns \"${RSI_SS_TURNS:-3}\" "
      ++ "> \"$W/logs/06-search-g2-frozen.out\" 2> \"$W/logs/06-search-g2-frozen.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_pre_g2\" \"$W/data_lab_pre_frozen\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id sleep-scale-v1-g2 "
      ++ "  --out \"$W/data_lab_pre_g2\" "
      ++ ">> \"$W/logs/06-search-g2-frozen.out\" 2>> \"$W/logs/06-search-g2-frozen.err\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "  --gen \"G2=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id sleep-scale-v1-frozen "
      ++ "  --out \"$W/data_lab_pre_frozen\" "
      ++ ">> \"$W/logs/06-search-g2-frozen.out\" 2>> \"$W/logs/06-search-g2-frozen.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 14400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" consolidate-stage-b --ws-dir \"$W\" --arm G2 "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--base-model-dir \"${RSI_SS_BASE_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "--exact-steps \"${RSI_SS_S2:-200}\" --lr \"${RSI_SS_G2_LR:-1.0e-4}\" "
      ++ "--kl-beta \"${RSI_SS_KL_BETA:-0.03}\" --lora-rank \"${RSI_SS_RANK:-32}\" "
      ++ "--lora-alpha \"${RSI_SS_ALPHA:-64.0}\" --merge-scale \"${RSI_SS_MERGE:-0.85}\" "
      ++ "> \"$W/logs/07a-consolidate-g2.out\" 2> \"$W/logs/07a-consolidate-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 18000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" consolidate-stage-b --ws-dir \"$W\" --arm frozen_G0 "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--base-model-dir \"${RSI_SS_BASE_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "--exact-steps \"${RSI_SS_S2:-200}\" --lr \"${RSI_SS_G2_LR:-1.0e-4}\" "
      ++ "--kl-beta \"${RSI_SS_KL_BETA:-0.03}\" --lora-rank \"${RSI_SS_RANK:-32}\" "
      ++ "--lora-alpha \"${RSI_SS_ALPHA:-64.0}\" --merge-scale \"${RSI_SS_MERGE:-0.85}\" "
      ++ "> \"$W/logs/07b-consolidate-frozen-g0.out\" 2> \"$W/logs/07b-consolidate-frozen-g0.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 14400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" consolidate-stage-b --ws-dir \"$W\" --arm placebo "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--base-model-dir \"${RSI_SS_BASE_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "--exact-steps \"${RSI_SS_S2:-200}\" --lr \"${RSI_SS_G2_LR:-1.0e-4}\" "
      ++ "--kl-beta \"${RSI_SS_KL_BETA:-0.03}\" --lora-rank \"${RSI_SS_RANK:-32}\" "
      ++ "--lora-alpha \"${RSI_SS_ALPHA:-64.0}\" --merge-scale \"${RSI_SS_MERGE:-0.85}\" "
      ++ "> \"$W/logs/07c-consolidate-placebo.out\" 2> \"$W/logs/07c-consolidate-placebo.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 10 10800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "--model-arch \"${RSI_SS_ARCH:-nemotron_moe_surgical}\" "
      ++ "--arm-endpoints-file \"${RSI_SS_ARM_ENDPOINTS_FILE:-$W/arm_endpoints.json}\" "
      ++ "> \"$W/logs/08-eval-stage-b.out\" 2> \"$W/logs/08-eval-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 11 60 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" decision-lockbox --ws-dir \"$W\" "
      ++ "2> \"$W/logs/09-decision-lockbox.err\""
    ),
    L.condition 12 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 13 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENV_LAB_BIN:-$HOME/.cargo-target/release/environment-lab}\" "
      ++ "--lockbox-prefix \"${RSI_SS_LOCKBOX_PREFIX:-python-algo}\" "
      ++ "--arm-endpoints-file \"${RSI_SS_ARM_ENDPOINTS_FILE:-$W/arm_endpoints.json}\" "
      ++ "> \"$W/logs/11-blind-lockbox.out\" 2> \"$W/logs/11-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 14 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/sleep_scale_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/12-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/12-lockbox-held.err\"; "
      ++ "printf 'hold-done'"
    ),
    L.merge 15 "first" ["promote_branch", "hold_branch"],
    L.merge 16 "first" ["eval_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
