# `Nemotron-RoutedSkill-RSI-v6` Stage-B Resumable Lattice DAG (Starting from Completed Stage-A `gen1_dev_gate.json`)
#
# 14 atomic Lattice nodes executing Stage B + Rust `data-lab` (native `--gen frozen_G0=...`)
# + bit-exact `B = 1` same-server `EVAL_CONFIRM` + conditional 6-arm blind `environment-lab` lockbox:
#   [0: read-g1-gate] -> [1: g1-dev-gate (CONTINUE vs STOP_DEV)]
#        |-- STOP_DEV -> [2: dev-hold-seal] -----------------------------------------------------------------------+
#        +-- CONTINUE -> [3: search-stage-b-and-datalab] -> [4: sat-gate (SAT_OK vs STOP_DEV)]                     |
#                             |-- STOP_DEV -> [5: sat-hold-seal] -------------------------------------------+      |
#                             +-- SAT_OK   -> [6: train-stage-b] -> [7: eval-stage-b]                       |      |
#                                               -> [8: eval-gate (PROMOTE vs HOLD_OR_STOP)]                 |      |
#                                                    |-- PROMOTE      -> [9: blind-envlab-lockbox] --+      |      |
#                                                    +-- HOLD_OR_STOP -> [10: lockbox-held] ---------+      |      |
#                                                                        -> [11: join-eval] --------+-> [12: join-sb] -> [13: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-routed-skill-rsi-v6-stage-b",
    description = "Stage-B & Blind-Lockbox Lattice DAG for Nemotron-RoutedSkill-RSI-v6 (same-server --enable-lora B=1 parity, native data-lab frozen_G0 audit, & 6-arm environment-lab all-pairs McNemar lockbox)",
    created = "2026-12-06T23:18:00Z",
    modified = "2026-12-06T23:18:00Z",
  },
  nodes = [
    L.shell_node 0 "read-g1-gate" 0 0 1,
    L.condition_node 1 "g1-dev-gate" 4 ["continue", "stop_dev"] 1 1,
    L.shell_node 2 "dev-hold-seal" 7 2 2,
    L.shell_node 3 "search-stage-b-and-datalab" 11 2 0,
    L.condition_node 4 "stage-b-sat-gate" 15 ["sat_ok", "stop_dev"] 3 0,
    L.shell_node 5 "sat-hold-seal" 18 4 1,
    L.shell_node 6 "train-stage-b" 22 4 0,
    L.shell_node 7 "eval-stage-b" 26 5 0,
    L.condition_node 8 "eval-gate" 30 ["promote", "hold"] 6 0,
    L.shell_node 9 "blind-envlab-lockbox" 33 7 0,
    L.shell_node 10 "lockbox-held" 37 7 1,
    L.merge_node 11 "join-eval" 41 ["promote_branch", "held_branch"] 8 0,
    L.merge_node 12 "join-stage-b" 44 ["eval_branch", "sat_hold_branch"] 9 0,
    L.merge_node 13 "join-final" 47 ["stage_b_branch", "dev_hold_branch"] 10 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 11 },
    { source = 6, target = 7 },
    { source = 12, target = 15 },
    { source = 16, target = 22 },
    { source = 17, target = 18 },
    { source = 23, target = 26 },
    { source = 27, target = 30 },
    { source = 31, target = 33 },
    { source = 32, target = 37 },
    { source = 34, target = 41 },
    { source = 38, target = 42 },
    { source = 43, target = 44 },
    { source = 19, target = 45 },
    { source = 46, target = 47 },
    { source = 8, target = 48 },
  ],
  configs = [
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"decision\"], end=\"\")' \"$W/gen1_dev_gate.json\""
    ),
    L.condition 1 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 2 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/sb-02-dev-hold.out\" 2> \"$W/logs/sb-02-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 3 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "rm -rf \"$W/datalab_stage_b\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 2 --repair-temp 0.85 "
      ++ "> \"$W/logs/sb-03-search.out\" 2> \"$W/logs/sb-03-search.err\"; "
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
      ++ "> \"$W/logs/sb-03-datalab.out\" 2> \"$W/logs/sb-03-datalab.err\"; "
      ++ "python3 -c 'import json,sys; print(\"SAT_OK\" if json.load(open(sys.argv[1]))[\"g2_saturation_ok\"] else \"STOP_DEV\", end=\"\")' \"$W/stage_search_stage_b.json\""
    ),
    L.condition 4 [
      { label = "sat_ok", predicate = "eq:SAT_OK" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 5 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/sb-05-sat-hold.out\" 2> \"$W/logs/sb-05-sat-hold.err\"; "
      ++ "printf 'sat-hold-done'"
    ),
    L.shell 6 7200 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--g2-steps 8 --g2-lr 2.8e-4 --frozen-steps 12 --frozen-lr 2.6e-4 --kl-beta 0.05 "
      ++ "> \"$W/logs/sb-06-train.out\" 2> \"$W/logs/sb-06-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 7200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/sb-07-eval.out\" 2> \"$W/logs/sb-07-eval.err\"; "
      ++ "DEC=$(tail -n 1 \"$W/logs/sb-07-eval.out\" | tr -d '\\r\\n'); "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\"; printf 'HOLD'; "
      ++ "elif [ \"$DEC\" = \"PROMOTE\" ]; then printf 'PROMOTE'; else printf 'HOLD'; fi"
    ),
    L.condition 8 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 9 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.cargo-target/release/environment-lab}\" "
      ++ "> \"$W/logs/sb-09-blind-lockbox.out\" 2> \"$W/logs/sb-09-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 10 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"${RSI_RS6_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v6}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\"; fi; "
      ++ "printf 'lockbox-held:%s' \"$DEC\""
    ),
    L.merge 11 "first" ["promote_branch", "held_branch"],
    L.merge 12 "first" ["eval_branch", "sat_hold_branch"],
    L.merge 13 "first" ["stage_b_branch", "dev_hold_branch"],
  ],
}
)
