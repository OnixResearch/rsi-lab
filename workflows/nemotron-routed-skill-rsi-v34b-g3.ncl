# `Nemotron-RoutedSkill-RSI-v34b-G3`: 3rd-Generation Stacked Weight-RSI (`G0 -> G1 -> G2 -> G3`) on Path-A Tier-3 with Checkpointed Chunked-LM-Head Trainer + Arm-C (`--stage-c-pos-all-solved`) + `[0, 1, 3]` Parity + Symmetric 7-Step `kl=0.06` + `EVAL_TIER3_24` + 6-Cohort Blind `python-algo-t3` Lockbox
#
# Reloads & SHA-256-verifies promoted, blind-lockbox-confirmed `v32` `G0 -> G1 -> G2` skillbank with ZERO human edits,
# executes Stage-C (`G2 -> G3`) with Arm-C (`--stage-c-pos-all-solved`: ALL verified Tier-3 solves in `pos`, capped `1:1`
# Tier-2:Tier-1 replay <= max(4, len(pos)), unlocking all 3 active clusters `[0, 1, 3]`), 7-arm bit-exact `B=1` 6-contrast
# Berger IUT confirmation (`EVAL_TIER3_24`), and blind single-use `environment-lab` `python-algo-t3` (`--cohorts 6`, 24 tasks, 384 tests/arm).

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-routed-skill-rsi-v34b-g3",
    description = "Sprint 74b 3rd-Generation Stacked Weight-RSI (G0 -> G1 -> G2 -> G3) on Nemotron-3.5-Lightning-30B-A3B-BF16: v34-G3 + checkpointed chunked-lm_head OOM fix in routed_skill_trainer.py + symmetric 7-step lr=2.4e-4 kl=0.06 + Arm-C (--stage-c-pos-all-solved, [0,1,3] parity) + EVAL_TIER3_24 + 6-Cohort Blind python-algo-t3 Lockbox",
    created = "2026-12-17T05:45:00Z",
    modified = "2026-12-17T05:45:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-corpus-and-datalab" 0 0 1,
    L.shell_node 1 "search-stage-c-and-datalab" 4 1 1,
    L.condition_node 2 "stage-c-sat-gate" 8 ["sat_ok", "stop_dev"] 2 1,
    L.shell_node 3 "sat-hold-seal" 11 3 2,
    L.shell_node 4 "train-stage-c" 15 3 0,
    L.shell_node 5 "eval-stage-c" 19 4 0,
    L.condition_node 6 "eval-gate" 23 ["promote", "hold"] 5 0,
    L.shell_node 7 "blind-envlab-lockbox-t3" 26 6 0,
    L.shell_node 8 "lockbox-held" 30 6 1,
    L.merge_node 9 "join-eval" 34 ["promote_branch", "held_branch"] 7 0,
    L.merge_node 10 "join-final" 37 ["eval_branch", "sat_hold_branch"] 8 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 15 },
    { source = 10, target = 11 },
    { source = 16, target = 19 },
    { source = 20, target = 23 },
    { source = 24, target = 26 },
    { source = 25, target = 30 },
    { source = 27, target = 34 },
    { source = 31, target = 35 },
    { source = 36, target = 37 },
    { source = 12, target = 38 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_RS34B_WS_DIR:-$PWD/data/evidence/routed_skill_rsi_v34b_g3}\"; "
      ++ "P=\"${RSI_RS32_PARENT_WS:-$PWD/data/evidence/routed_skill_rsi_v32}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" prepare-corpus --ws-dir \"$W\" --parent-ws \"$P\" "
      ++ "--base-seed 2027040200 --wave-name Nemotron-RoutedSkill-RSI-v34b-G3 "
      ++ "--remote-tag routed_skill_v34b_g3 --target-tier t3 --g3-per-family 12 --cg3-per-family 4 "
      ++ "--eval-t3-per-family 6 --eval-t2-per-family 3 --eval-t1-per-family 3 "
      ++ "--repair-temp 1.25 --same-server-baseline --hot-lora-parent "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v33_g3/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v33_g3/dev_search_g3_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v33_g3/dev_cgate_g3_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v34_g3/eval_confirm_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v34_g3/dev_search_g3_manifest.jsonl "
      ++ "--exclude-manifest data/evidence/routed_skill_rsi_v34_g3/dev_cgate_g3_manifest.jsonl "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$P/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$P/dev_search_g2_manifest.jsonl\" "
      ++ "--gen \"G3=$W/dev_search_g3_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_cgate_g3_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v34b-g3-corpus "
      ++ "--out \"$W/datalab_pre_gpu\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "P=\"${RSI_RS32_PARENT_WS:-$PWD/data/evidence/routed_skill_rsi_v32}\"; "
      ++ "rm -rf \"$W/datalab_stage_c\"; "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" search-stage-c --ws-dir \"$W\" --repair-turns 3 --repair-temp 1.25 --stage-c-pos-all-solved "
      ++ "> \"$W/logs/01-search-stage-c.out\" 2> \"$W/logs/01-search-stage-c.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$P/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$P/g2_positive_lineage.jsonl\" "
      ++ "--gen \"G3=$W/g3_positive_lineage.jsonl\" "
      ++ "--gen \"frozen_G0=$W/frozen_g0_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_cgate_g3_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-routed-skill-rsi-v34b-g3-stage-c "
      ++ "--out \"$W/datalab_stage_c\" "
      ++ "> \"$W/logs/01-datalab-stage-c.out\" 2> \"$W/logs/01-datalab-stage-c.err\"; "
      ++ "python3 -c 'import json,sys; print(\"SAT_OK\" if json.load(open(sys.argv[1]))[\"g3_saturation_ok\"] else \"STOP_DEV\", end=\"\")' \"$W/stage_search_stage_c.json\""
    ),
    L.condition 2 [
      { label = "sat_ok", predicate = "eq:SAT_OK" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 3 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/03-sat-hold.out\" 2> \"$W/logs/03-sat-hold.err\"; "
      ++ "printf 'sat-hold-done'"
    ),
    L.shell 4 7200 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" train-stage-c --ws-dir \"$W\" "
      ++ "--g3-steps 7 --g3-lr 2.4e-4 --frozen-steps 7 --frozen-lr 2.4e-4 --grad-accum 2 --kl-beta 0.06 --replay-t2-ratio 1 --replay-t1-ratio 1 --stage-c-pos-all-solved "
      ++ "> \"$W/logs/04-train-stage-c.out\" 2> \"$W/logs/04-train-stage-c.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 9000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" eval-stage-c --ws-dir \"$W\" "
      ++ "> \"$W/logs/05-eval-stage-c.out\" 2> \"$W/logs/05-eval-stage-c.err\"; "
      ++ "tail -n 1 \"$W/logs/05-eval-stage-c.out\" | tr -d '\\r\\n'"
    ),
    L.condition 6 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "ne:PROMOTE" },
    ],
    L.shell 7 4500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_g3_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "--lockbox-prefix python-algo-t3 --cohorts 6 "
      ++ "> \"$W/logs/07-blind-lockbox.out\" 2> \"$W/logs/07-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 8 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "if [ \"$DEC\" = \"STOP_DEV\" ]; then python3 \"$RSI/routed_skill_g3_stage.py\" dev-hold-seal --ws-dir \"$W\" > \"$W/logs/08-lockbox-held.out\" 2> \"$W/logs/08-lockbox-held.err\"; fi; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 9 "first" ["promote_branch", "held_branch"],
    L.merge 10 "first" ["eval_branch", "sat_hold_branch"],
  ],
}
) | L.Workflow
