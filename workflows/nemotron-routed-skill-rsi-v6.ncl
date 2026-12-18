# `Nemotron-RoutedSkill-RSI-v6`: Path A In-Distribution Difficulty-Ladder `K = 4` Multi-Gen Routed PEFT LoRA SkillBank RSI DAG (Lattice Nickel)
#
# 13 atomic, resumable Lattice nodes with 100% same-server `--enable-lora` parity,
# Rust `data-lab` multi-gen + control-arm (`frozen_G0`) lineage auditing, and blind 6-arm `environment-lab` lockbox:
#   [0: prepare-corpus-and-datalab] -> [1: search-g1-and-datalab]
#     -> [2: train-and-gate-g1 (same-server B=1)] -> [3: g1-dev-gate (CONTINUE vs STOP_DEV)]
#          |-- STOP_DEV -> [4: dev-hold-seal] ------------------------------------------------------+
#          +-- CONTINUE -> [5: search-stage-b-and-datalab] -> [6: train-stage-b (8/12/8)]           |
#                            -> [7: eval-stage-b (same-server B=1 EVAL_CONFIRM + ret)]              |
#                            -> [8: lockbox-condition (PROMOTE vs HOLD)]                            |
#                                 |-- PROMOTE -> [9: blind-envlab-lockbox] ---+                     |
#                                 +-- HOLD    -> [10: lockbox-held] ----------+-> [11: join-lb] ----+-> [12: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-routed-skill-rsi-v6",
    description = "Path A In-Distribution Difficulty-Ladder K=4 Multi-Gen Routed PEFT LoRA SkillBank RSI on Nemotron-3.5-30B-A3B (100% same-server --enable-lora parity, 14-step G1, bit-exact B=1 DEV_GUARD_32 & EVAL_CONFIRM, native data-lab frozen_G0 control-arm audit, & 6-arm blind environment-lab python-algo lockbox)",
    created = "2026-12-06T23:18:00Z",
    modified = "2026-12-06T23:18:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-corpus-and-datalab" 0 0 1,
    L.shell_node 1 "search-g1-and-datalab" 4 1 1,
    L.shell_node 2 "train-and-gate-g1" 8 2 1,
    L.condition_node 3 "g1-dev-gate" 12 ["continue", "stop_dev"] 3 1,
    L.shell_node 4 "dev-hold-seal" 15 4 2,
    L.shell_node 5 "search-stage-b-and-datalab" 19 4 0,
    L.shell_node 6 "train-stage-b" 23 5 0,
    L.shell_node 7 "eval-stage-b" 27 6 0,
    L.condition_node 8 "lockbox-condition" 31 ["promote", "hold"] 7 0,
    L.shell_node 9 "blind-envlab-lockbox" 34 8 0,
    L.shell_node 10 "lockbox-held" 38 8 1,
    L.merge_node 11 "join-lockbox" 42 ["promote_branch", "hold_branch"] 9 0,
    L.merge_node 12 "join-final" 45 ["eval_branch", "dev_hold_branch"] 10 1,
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
    { source = 32, target = 34 },
    { source = 33, target = 38 },
    { source = 35, target = 42 },
    { source = 39, target = 43 },
    { source = 44, target = 45 },
    { source = 16, target = 46 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "--base-seed 2026121800 --wave-name Nemotron-RoutedSkill-RSI-v6 "
      ++ "--remote-tag routed_skill_v6 --repair-temp 0.85 --guard-max-workers 1 "
      ++ "--same-server-baseline "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v4/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v5/eval_confirm_manifest.jsonl "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v6-corpus "
      ++ "--out \"$W/datalab_pre_gpu\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/datalab_g1\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-g1 --ws-dir \"$W\" --repair-turns 3 --repair-temp 0.85 "
      ++ "> \"$W/logs/01-search-g1.out\" 2> \"$W/logs/01-search-g1.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v6-g1 "
      ++ "--out \"$W/datalab_g1\" "
      ++ "> \"$W/logs/01-datalab-g1.out\" 2> \"$W/logs/01-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 14 --lr 2.4e-4 --kl-beta 0.05 "
      ++ "> \"$W/logs/02-train-gate-g1.out\" 2> \"$W/logs/02-train-gate-g1.err\"; "
      ++ "tail -n 1 \"$W/logs/02-train-gate-g1.out\" | tr -d '\\r\\n'"
    ),
    L.condition 3 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 4 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/04-dev-hold.out\" 2> \"$W/logs/04-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 5 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "rm -rf \"$W/datalab_stage_b\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 2 --repair-temp 0.85 "
      ++ "> \"$W/logs/05-search-stage-b.out\" 2> \"$W/logs/05-search-stage-b.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "--gen \"frozen_G0=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v6-stage-b "
      ++ "--out \"$W/datalab_stage_b\" "
      ++ "> \"$W/logs/05-datalab-stage-b.out\" 2> \"$W/logs/05-datalab-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 7200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--g2-steps 8 --g2-lr 2.8e-4 --frozen-steps 12 --frozen-lr 2.6e-4 --kl-beta 0.05 "
      ++ "> \"$W/logs/06-train-stage-b.out\" 2> \"$W/logs/06-train-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 7200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-eval-stage-b.out\" 2> \"$W/logs/07-eval-stage-b.err\"; "
      ++ "tail -n 1 \"$W/logs/07-eval-stage-b.out\" | tr -d '\\r\\n'"
    ),
    L.condition 8 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 9 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.cargo-target/release/environment-lab}\" "
      ++ "> \"$W/logs/09-blind-lockbox.out\" 2> \"$W/logs/09-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 10 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 11 "first" ["promote_branch", "hold_branch"],
    L.merge 12 "first" ["eval_branch", "dev_hold_branch"],
  ],
}
)
