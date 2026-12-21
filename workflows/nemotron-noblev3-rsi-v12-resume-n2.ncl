# `Nemotron-NobleV3-RSI-v12-Resume-N2`: Event-driven Lattice resume for `v12` from Node 2 (`train-and-gate-g1`)
# after missing `RSI_REMOTE_HOME` env var aborted Node 2 at `644ms` (`0.0s` Stage-A training spent).
# Reuses exact frozen `3f3d8e5b` Node 0 (`prepare-corpus` + `data-lab --prior-exposed` PASS) and Node 1
# (`search-g1` `417.8s` + `datalab_g1` PASS) artifacts verbatim with `val_secs = 0.0`.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-noblev3-rsi-v12-resume-n2",
    description = "Resume Sprint 76 v12 from train-and-gate-g1 through Stage B, EVAL_TIER2_32, and 5-cohort blind noble-nssa-t2 lockbox",
    created = "2026-12-19T15:10:00Z",
    modified = "2026-12-19T15:10:00Z",
  },
  nodes = [
    L.shell_node 0 "resume-ws" 0 0 1,
    L.shell_node 1 "train-and-gate-g1" 4 1 1,
    L.condition_node 2 "g1-dev-gate" 8 ["continue", "stop_dev"] 2 1,
    L.shell_node 3 "dev-hold-seal" 11 3 2,
    L.shell_node 4 "search-stage-b-and-datalab" 15 3 0,
    L.condition_node 5 "stage-b-sat-gate" 19 ["sat_ok", "stop_dev"] 4 0,
    L.shell_node 6 "sat-hold-seal" 22 5 1,
    L.shell_node 7 "train-stage-b" 26 5 0,
    L.shell_node 8 "eval-stage-b" 30 6 0,
    L.condition_node 9 "eval-gate" 34 ["promote", "hold"] 7 0,
    L.shell_node 10 "blind-envlab-lockbox" 37 8 0,
    L.shell_node 11 "lockbox-held" 41 8 1,
    L.merge_node 12 "join-eval" 45 ["promote_branch", "held_branch"] 9 0,
    L.merge_node 13 "join-stage-b" 48 ["eval_branch", "sat_hold_branch"] 10 0,
    L.merge_node 14 "join-final" 51 ["stage_b_branch", "dev_hold_branch"] 11 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 15 },
    { source = 10, target = 11 },
    { source = 16, target = 19 },
    { source = 20, target = 26 },
    { source = 21, target = 22 },
    { source = 27, target = 30 },
    { source = 31, target = 34 },
    { source = 35, target = 37 },
    { source = 36, target = 41 },
    { source = 38, target = 45 },
    { source = 42, target = 46 },
    { source = 47, target = 48 },
    { source = 23, target = 49 },
    { source = 50, target = 51 },
    { source = 12, target = 52 },
  ],
  configs = [
    L.shell 0 30 (
      L.prologue
      ++ "W=\"${RSI_NOBLEV3_V12_WS_DIR:-$PWD/data/evidence/nemotron_noblev3_rsi_v12}\"; "
      ++ "test -f \"$W/stage_search_g1.json\"; "
      ++ "test -f \"$W/datalab_g1/COMPLETE\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 4800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0 --max-train-loss 0.25 --g1-ceiling-pass-rate 0.75 --g1-pos-all-solved --reuse-g1-receipt "
      ++ "> \"$W/logs/02-train-gate-g1.out\" 2> \"$W/logs/02-train-gate-g1.err\"; "
      ++ "tail -n 1 \"$W/logs/02-train-gate-g1.out\" | tr -d '\\r\\n'"
    ),
    L.condition 2 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 3 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/04-dev-hold.out\" 2> \"$W/logs/04-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 4 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "rm -rf \"$W/datalab_stage_b\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 2 --repair-temp 0.80 --stage-b-pos-all-solved "
      ++ "> \"$W/logs/05-search-stage-b.out\" 2> \"$W/logs/05-search-stage-b.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "--gen \"frozen_G0=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v12-stage-b "
      ++ "--out \"$W/datalab_stage_b\" "
      ++ "> \"$W/logs/05-datalab-stage-b.out\" 2> \"$W/logs/05-datalab-stage-b.err\"; "
      ++ "python3 -c 'import json,sys; print(\"SAT_OK\" if json.load(open(sys.argv[1]))[\"g2_saturation_ok\"] else \"STOP_DEV\", end=\"\")' \"$W/stage_search_stage_b.json\""
    ),
    L.condition 5 [
      { label = "sat_ok", predicate = "eq:SAT_OK" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 6 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-sat-hold.out\" 2> \"$W/logs/07-sat-hold.err\"; "
      ++ "printf 'sat-hold-done'"
    ),
    L.shell 7 6000 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --kl-anchor-init-adapter --surprise-weight-alpha 1.5 --surprise-weight-floor 0.25 --surprise-weight-cap 4.0 --replay-t1-ratio 1 --stage-b-pos-all-solved "
      ++ "> \"$W/logs/08-train-stage-b.out\" 2> \"$W/logs/08-train-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 9000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/09-eval-stage-b.out\" 2> \"$W/logs/09-eval-stage-b.err\"; "
      ++ "tail -n 1 \"$W/logs/09-eval-stage-b.out\" | tr -d '\\r\\n'"
    ),
    L.condition 9 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "ne:PROMOTE" },
    ],
    L.shell 10 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "--lockbox-prefix noble-nssa-t2 --cohorts 5 "
      ++ "> \"$W/logs/11-blind-lockbox.out\" 2> \"$W/logs/11-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 11 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" > \"$W/logs/12-lockbox-held.out\" 2> \"$W/logs/12-lockbox-held.err\"; fi; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 12 "first" ["promote_branch", "held_branch"],
    L.merge 13 "first" ["eval_branch", "sat_hold_branch"],
    L.merge 14 "first" ["stage_b_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
