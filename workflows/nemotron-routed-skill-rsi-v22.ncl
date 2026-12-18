# `Nemotron-RoutedSkill-RSI-v22`: Option-2 Warm Hot-LoRA + `DEV_SEARCH_G2 = 48 (12/fam, 3 repair turns)` + `CG2 = 20 (5/fam, warm G0 reuse)` + `v19` Proven Stage-B Recipe (`2.6e-4 / 0.08` + Interleaved Replay) + Calibrated `EVAL_TIER1_16` + `4/4`-Safe `EVAL_CONFIRM_72` Native Lattice DAG
#
# Consumes upgraded `OnixResearch/lattice @ e25965be` natively (`--data-dir`, `ne:PROMOTE`, `--progress jsonl`).

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-routed-skill-rsi-v22",
    description = "Option-2 Warm Hot-LoRA (0s vLLM cold boot) + DEV_SEARCH_G2 48 (12/fam, 3 repair turns) + CG2 20 (5/fam, warm G0 reuse) + v19 Proven Stage-B Recipe (g2_lr=2.6e-4, frozen_lr=2.6e-4, kl_beta=0.08, g2_steps=4, preserve_replay_order=True) + Calibrated EVAL_TIER1_16 Continual Retention + Deduplicated EVAL_CONFIRM_72 (40 T2 [10/fam] + 16 T1 + 16 OOD) VAL Lockbox Headroom + DEV_GUARD_64 Native Lattice Path A K=4 SkillBank RSI on Nemotron-3.5-30B-A3B (1,608 unique prior v1-v21 EVALs excluded, 100% same-server B=1 parity, lattice @ e25965be, data-lab @ 2cb1f15, & environment-lab @ 63e9b8c)",
    created = "2026-12-08T20:26:00Z",
    modified = "2026-12-08T20:30:00Z",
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
    L.shell_node 8 "train-stage-b" 30 6 0,
    L.shell_node 9 "eval-stage-b" 34 7 0,
    L.condition_node 10 "eval-gate" 38 ["promote", "hold"] 8 0,
    L.shell_node 11 "blind-envlab-lockbox" 41 9 0,
    L.shell_node 12 "lockbox-held" 45 9 1,
    L.merge_node 13 "join-eval" 49 ["promote_branch", "held_branch"] 10 0,
    L.merge_node 14 "join-stage-b" 52 ["eval_branch", "sat_hold_branch"] 11 0,
    L.merge_node 15 "join-final" 55 ["stage_b_branch", "dev_hold_branch"] 12 1,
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
    { source = 39, target = 41 },
    { source = 40, target = 45 },
    { source = 42, target = 49 },
    { source = 46, target = 50 },
    { source = 51, target = 52 },
    { source = 27, target = 53 },
    { source = 54, target = 55 },
    { source = 16, target = 56 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_RS22_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v22}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "--base-seed 2027011300 --wave-name Nemotron-RoutedSkill-RSI-v22 "
      ++ "--remote-tag routed_skill_v22 --tier2-set v7 --g1-per-family 20 --g2-per-family 12 "
      ++ "--cg1-per-family 6 --cg2-per-family 5 --guard-per-family 16 --guard-tier 1 --eval-t2-per-family 10 "
      ++ "--repair-temp 1.25 --guard-max-workers 1 --same-server-baseline --hot-lora-parent "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v4/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v5/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v6/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v7/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v8/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v9/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v10/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v11/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v12/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v13/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v14/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v14b/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v15/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v16/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v17c/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v18/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v19/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v20/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v21/eval_confirm_manifest.jsonl "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v22-corpus "
      ++ "--out \"$W/datalab_pre_gpu\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/datalab_g1\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-g1 --ws-dir \"$W\" --repair-turns 3 --repair-temp 1.25 "
      ++ "> \"$W/logs/01-search-g1.out\" 2> \"$W/logs/01-search-g1.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v22-g1 "
      ++ "--out \"$W/datalab_g1\" "
      ++ "> \"$W/logs/01-datalab-g1.out\" 2> \"$W/logs/01-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 6 --grad-accum 2 --lr 2.6e-4 --kl-beta 0.08 --max-train-loss 0.25 "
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
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 3 --repair-temp 1.25 "
      ++ "> \"$W/logs/05-search-stage-b.out\" 2> \"$W/logs/05-search-stage-b.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "--gen \"frozen_G0=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v22-stage-b "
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
    L.shell 8 7200 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--g2-steps 4 --g2-lr 2.6e-4 --frozen-steps 4 --frozen-lr 2.6e-4 --grad-accum 2 --kl-beta 0.08 "
      ++ "> \"$W/logs/08-train-stage-b.out\" 2> \"$W/logs/08-train-stage-b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 9000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/09-eval-stage-b.out\" 2> \"$W/logs/09-eval-stage-b.err\"; "
      ++ "tail -n 1 \"$W/logs/09-eval-stage-b.out\" | tr -d '\\r\\n'"
    ),
    L.condition 10 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "ne:PROMOTE" },
    ],
    L.shell 11 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "> \"$W/logs/11-blind-lockbox.out\" 2> \"$W/logs/11-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 12 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_v4_stage.py\" dev-hold-seal --ws-dir \"$W\" > \"$W/logs/12-lockbox-held.out\" 2> \"$W/logs/12-lockbox-held.err\"; fi; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 13 "first" ["promote_branch", "held_branch"],
    L.merge 14 "first" ["eval_branch", "sat_hold_branch"],
    L.merge 15 "first" ["stage_b_branch", "dev_hold_branch"],
  ],
}
)
