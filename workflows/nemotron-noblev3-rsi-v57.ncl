# `Nemotron-NobleV3-RSI-v57`: `v56` Record Stage A (`7/7` Zero-Loss Band `repair-temp 1.08`, 5-Step) + Anti-Overfit Symmetric Stage-B LR (`1.8e-4`, `kl-beta 0.03`) + `--cross-skill-g1-warmstart` + Noble `b982d2fb` Mantle CA Store (`224` Prior Manifests Excluded)
#
# Sprint 77 v57: v56 delivered ALL-TIME RECORD Stage A (DEV_GUARD_48 +15W:3L, +25.0 pp, p=0.0038; 7/7=100% pass rate
# at repair-temp 1.05..1.08), 2.3x Stage-B search compounding (G1 14/24 across 3 clusters vs frozen_G0 6/24 in 1 cluster),
# EVAL_TIER1_16 +3W:0L PASS, 0L on OOD/coding/chat, and 4/5 Berger IUT contrasts on EVAL_TIER2_36 (+8W:1L vs G0,
# +8W:0L vs G1, +10W:0L vs placebo_wrong_route, +10W:0L vs placebo_shuffled, +7W:4L vs frozen_G0, DEV=7,074s, VAL=4,645s).
# DEV training receipt pinpointed why frozen_c2 won 4 items: warm-started g2_c2 (from 5-step g1_c2) at lr=2.2e-4
# over-crushed to loss=0.063 / frob=1.007 (vs v50's winning loss=0.225 / frob=0.970).
# Single symmetric fix: Stage-B `--g2-lr 1.8e-4 --frozen-lr 1.8e-4 --kl-beta 0.03` + `search-stage-b --repair-turns 3`
# (~450s extra DEV cap margin) on fresh disjoint seed 2028116101 (224 prior manifests v1..v56 excluded).

let L = import "./lib/rsi_lattice.ncl" in
let prior_waves = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56"] in
let prior_splits = [
  "dev_search_g1_manifest.jsonl",
  "dev_search_g2_manifest.jsonl",
  "dev_guard_all_manifest.jsonl",
  "eval_confirm_manifest.jsonl",
] in
let exclude_flags =
  std.string.join " " (
    std.array.flatten (
      std.array.map (fun w =>
        std.array.map (fun s =>
          "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_%{w}/%{s}\""
        ) prior_splits
      ) prior_waves
    )
  )
in
let prior_exposed_flags =
  std.string.join " " (
    std.array.flatten (
      std.array.map (fun w =>
        std.array.map (fun s =>
          "--prior-exposed \"$PWD/data/evidence/nemotron_noblev3_rsi_%{w}/%{s}\""
        ) prior_splits
      ) prior_waves
    )
  )
in
let stage_b_train_flags =
  "--g2-steps 4 --g2-lr 1.8e-4 --frozen-steps 4 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.03 --kl-anchor-init-adapter --surprise-weight-alpha 1.5 --surprise-weight-floor 0.25 --surprise-weight-cap 4.0 --repair-diff-weight 2.0 --max-stage-b-epochs 3.0 --replay-t1-ratio 1 --stage-b-pos-all-solved --cross-skill-g1-warmstart"
in
(
{
  meta = {
    name = "nemotron-noblev3-rsi-v57",
    description = "Sprint 77 v57 Record v56 Stage A (repair-temp 1.08 + 5-step) + Symmetric Anti-Overfit Stage B (lr=1.8e-4, kl-beta=0.03, --cross-skill-g1-warmstart) + Noble b982d2fb Mantle CA Store + Blind External OOD Lockbox (noble-nssa-t2-ood, 6 cohorts, --strict-lockbox-gate)",
    created = "2026-12-25T13:17:00Z",
    modified = "2026-12-25T13:17:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-corpus-and-datalab" 0 0 1,
    L.shell_node 1 "search-g1-and-datalab" 4 1 1,
    L.shell_node 2 "train-and-gate-g1" 8 2 1,
    L.condition_node 3 "g1-dev-gate" 12 ["continue", "stop_dev"] 3 1,
    L.shell_node 4 "dev-hold-seal" 15 4 2,
    L.shell_node 5 "search-stage-b-and-datalab" 19 4 0,
    L.condition_node 6 "stage-b-sat-gate" 23 ["sat_ok", "stop_dev"] 5 0,
    L.shell_node 7 "sat-hold-seal" 26 6 1,
    L.shell_node 8 "train-stage-b-g2" 30 6 0,
    L.shell_node 9 "gate-stage-b-g2" 34 7 0,
    L.condition_node 10 "g2-preflight-gate" 38 ["continue", "stop_dev"] 8 0,
    L.shell_node 11 "g2-hold-seal" 41 9 1,
    L.shell_node 12 "train-stage-b-controls" 45 9 0,
    L.shell_node 13 "eval-stage-b" 49 10 0,
    L.condition_node 14 "eval-gate" 53 ["promote", "hold"] 11 0,
    L.shell_node 15 "blind-envlab-lockbox" 56 12 0,
    L.shell_node 16 "lockbox-held" 60 12 1,
    L.merge_node 17 "join-eval" 64 ["promote_branch", "held_branch"] 13 0,
    L.merge_node 18 "join-g2" 67 ["controls_eval_branch", "g2_hold_branch"] 14 0,
    L.merge_node 19 "join-stage-b" 70 ["g2_branch", "sat_hold_branch"] 15 0,
    L.merge_node 20 "join-final" 73 ["stage_b_branch", "dev_hold_branch"] 16 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 19 },
    { source = 14, target = 15 },
    { source = 20, target = 23 },
    { source = 24, target = 30 },
    { source = 25, target = 26 },
    { source = 31, target = 34 },
    { source = 35, target = 38 },
    { source = 39, target = 45 },
    { source = 40, target = 41 },
    { source = 46, target = 49 },
    { source = 50, target = 53 },
    { source = 54, target = 56 },
    { source = 55, target = 60 },
    { source = 57, target = 64 },
    { source = 61, target = 65 },
    { source = 66, target = 67 },
    { source = 42, target = 68 },
    { source = 69, target = 70 },
    { source = 27, target = 71 },
    { source = 72, target = 73 },
    { source = 16, target = 74 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_NOBLEV3_V57_WS_DIR:-$PWD/data/evidence/nemotron_noblev3_rsi_v57}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "--base-seed 2028116101 --wave-name Nemotron-NobleV3-RSI-v57 "
      ++ "--remote-tag noblev3_v57 --ladder noble_t1_to_t2 "
      ++ "--g1-per-family 10 --g2-per-family 6 --cg1-per-family 6 --cg2-per-family 4 "
      ++ "--guard-per-family 12 --guard-tier 1 --eval-t2-per-family 9 "
      ++ "--repair-temp 1.05 --guard-max-workers 12 "
      ++ "--same-server-baseline --hot-lora-parent --canonicalize-sft-code --expand-continual-router "
      ++ exclude_flags ++ " "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ prior_exposed_flags ++ " "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v57-corpus "
      ++ "--out \"$W/datalab_pre_gpu\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/datalab_g1\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-g1 --ws-dir \"$W\" --repair-turns 4 --repair-temp 1.08 "
      ++ "> \"$W/logs/01-search-g1.out\" 2> \"$W/logs/01-search-g1.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v57-g1 "
      ++ "--out \"$W/datalab_g1\" "
      ++ "> \"$W/logs/01-datalab-g1.out\" 2> \"$W/logs/01-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 4800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 5 --grad-accum 2 --lr 1.35e-4 --kl-beta 0.09 --surprise-weight-alpha 0.0 --repair-diff-weight 1.0 --max-train-loss 0.25 --g1-ceiling-pass-rate 0.75 --g1-pos-all-solved "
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
    L.shell 5 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "rm -rf \"$W/datalab_stage_b\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 3 --repair-temp 1.05 --stage-b-pos-all-solved --g1-fallback-base-after-turn 2 "
      ++ "> \"$W/logs/05-search-stage-b.out\" 2> \"$W/logs/05-search-stage-b.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "--gen \"frozen_G0=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v57-stage-b "
      ++ "--out \"$W/datalab_stage_b\" "
      ++ "> \"$W/logs/05-datalab-stage-b.out\" 2> \"$W/logs/05-datalab-stage-b.err\"; "
      ++ "python3 -c 'import json,sys; print(\"SAT_OK\" if json.load(open(sys.argv[1]))[\"g2_saturation_ok\"] else \"STOP_DEV\", end=\"\")' \"$W/stage_search_stage_b.json\""
    ),
    L.condition 6 [
      { label = "sat_ok", predicate = "eq:SAT_OK" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 7 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-sat-hold.out\" 2> \"$W/logs/07-sat-hold.err\"; "
      ++ "printf 'sat-hold-done'"
    ),
    L.shell 8 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ stage_b_train_flags ++ " --stage-b-arms g2_only "
      ++ "> \"$W/logs/08-train-stage-b-g2.out\" 2> \"$W/logs/08-train-stage-b-g2.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" gate-stage-b-g2-only --ws-dir \"$W\" "
      ++ "> \"$W/logs/09-gate-stage-b-g2.out\" 2> \"$W/logs/09-gate-stage-b-g2.err\"; "
      ++ "tail -n 1 \"$W/logs/09-gate-stage-b-g2.out\" | tr -d '\\r\\n'"
    ),
    L.condition 10 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 11 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/11-g2-hold.out\" 2> \"$W/logs/11-g2-hold.err\"; "
      ++ "printf 'g2-hold-done'"
    ),
    L.shell 12 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ stage_b_train_flags ++ " --stage-b-arms controls_only "
      ++ "> \"$W/logs/12-train-stage-b-controls.out\" 2> \"$W/logs/12-train-stage-b-controls.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 13 9000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/13-eval-stage-b.out\" 2> \"$W/logs/13-eval-stage-b.err\"; "
      ++ "tail -n 1 \"$W/logs/13-eval-stage-b.out\" | tr -d '\\r\\n'"
    ),
    L.condition 14 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "ne:PROMOTE" },
    ],
    L.shell 15 5400 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "--lockbox-prefix noble-nssa-t2-ood --cohorts 6 --strict-lockbox-gate "
      ++ "> \"$W/logs/15-blind-lockbox.out\" 2> \"$W/logs/15-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 16 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" > \"$W/logs/16-lockbox-held.out\" 2> \"$W/logs/16-lockbox-held.err\"; fi; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 17 "first" ["promote_branch", "held_branch"],
    L.merge 18 "first" ["controls_eval_branch", "g2_hold_branch"],
    L.merge 19 "first" ["g2_branch", "sat_hold_branch"],
    L.merge 20 "first" ["stage_b_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
