# `Nemotron-RoutedSkill-RSI-v1`: Per-Cluster Routed PEFT LoRA SkillBank RSI DAG on Nemotron-3.5-30B-A3B (Lattice Nickel)
#
# 14 atomic, resumable Lattice nodes wiring Rust `data-lab` & blind 6-arm `environment-lab` `python-algo` lockbox:
#   [0: prepare-corpus-and-datalab] -> [1: baseline-g0-raw] -> [2: search-g1-and-datalab]
#     -> [3: train-and-gate-g1] -> [4: g1-dev-gate (CONTINUE vs STOP_DEV)]
#          |-- STOP_DEV -> [5: dev-hold-seal] ------------------------------------------------------+
#          +-- CONTINUE -> [6: search-stage-b-and-datalab] -> [7: train-stage-b]                    |
#                            -> [8: eval-stage-b (6-arm EVAL_CONFIRM_160 + Berger IUT)]             |
#                            -> [9: lockbox-condition (PROMOTE vs HOLD)]                            |
#                                 |-- PROMOTE -> [10: blind-envlab-lockbox] --+                     |
#                                 +-- HOLD    -> [11: lockbox-held] ----------+-> [12: join-lb] ----+-> [13: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-routed-skill-rsi-v1",
    description = "Option B Routed PEFT LoRA SkillBank RSI on Nemotron-3.5-30B-A3B (zero-label unsupervised TF-IDF spherical k-means router, locked upper layers>=26 PEFT LoRA via vLLM --enable-lora, Berger 5-contrast IUT, Rust data-lab & 6-arm environment-lab python-algo lockbox)",
    created = "2026-12-06T06:30:00Z",
    modified = "2026-12-06T06:30:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-corpus-and-datalab" 0 0 1,
    L.shell_node 1 "baseline-g0-raw" 4 1 1,
    L.shell_node 2 "search-g1-and-datalab" 8 2 1,
    L.shell_node 3 "train-and-gate-g1" 12 3 1,
    L.condition_node 4 "g1-dev-gate" 16 ["continue", "stop_dev"] 4 1,
    L.shell_node 5 "dev-hold-seal" 19 5 2,
    L.shell_node 6 "search-stage-b-and-datalab" 23 5 0,
    L.shell_node 7 "train-stage-b" 27 6 0,
    L.shell_node 8 "eval-stage-b" 31 7 0,
    L.condition_node 9 "lockbox-condition" 35 ["promote", "hold"] 8 0,
    L.shell_node 10 "blind-envlab-lockbox" 38 9 0,
    L.shell_node 11 "lockbox-held" 42 9 1,
    L.merge_node 12 "join-lockbox" 46 ["promote_branch", "hold_branch"] 10 0,
    L.merge_node 13 "join-final" 49 ["eval_branch", "dev_hold_branch"] 11 1,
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
    { source = 36, target = 38 },
    { source = 37, target = 42 },
    { source = 39, target = 46 },
    { source = 43, target = 47 },
    { source = 48, target = 49 },
    { source = 20, target = 50 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_RS_WS_DIR:-$REPO/data/evidence/routed_skill_rsi_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/data_lab_corpus_audit\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--require-teacher-calls --corpus-id nemotron-routed-skill-rsi-v1-corpus "
      ++ "--out \"$W/data_lab_corpus_audit\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_stage.py\" baseline --ws-dir \"$W\" "
      ++ "> \"$W/logs/01-baseline.out\" 2> \"$W/logs/01-baseline.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/data_lab_pre_g1\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" search-g1 --ws-dir \"$W\" --repair-turns 2 "
      ++ "> \"$W/logs/02-search-g1.out\" 2> \"$W/logs/02-search-g1.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--require-teacher-calls --corpus-id nemotron-routed-skill-rsi-v1-g1 "
      ++ "--out \"$W/data_lab_pre_g1\" "
      ++ "> \"$W/logs/02-datalab-g1.out\" 2> \"$W/logs/02-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "2> \"$W/logs/03-train-gate-g1.err\""
    ),
    L.condition 4 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 5 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/05-dev-hold.out\" 2> \"$W/logs/05-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 6 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "rm -rf \"$W/data_lab_pre_stage_b\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" search-stage-b --ws-dir \"$W\" --repair-turns 2 "
      ++ "> \"$W/logs/06-search-sb.out\" 2> \"$W/logs/06-search-sb.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--gen \"G2=$W/g2_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--require-teacher-calls --corpus-id nemotron-routed-skill-rsi-v1-sb "
      ++ "--out \"$W/data_lab_pre_stage_b\" "
      ++ "> \"$W/logs/06-datalab-sb.out\" 2> \"$W/logs/06-datalab-sb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "> \"$W/logs/07-train-sb.out\" 2> \"$W/logs/07-train-sb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 7200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_stage.py\" eval-stage-b --ws-dir \"$W\" "
      ++ "2> \"$W/logs/08-eval-sb.err\""
    ),
    L.condition 9 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 10 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" blind-lockbox --ws-dir \"$W\" "
      ++ "> \"$W/logs/10-blind-lockbox.out\" 2> \"$W/logs/10-blind-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 11 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_stage.py\" dev-hold-seal --ws-dir \"$W\" "
      ++ "> \"$W/logs/11-hold.out\" 2> \"$W/logs/11-hold.err\"; "
      ++ "printf 'hold-done'"
    ),
    L.merge 12 "first" ["promote_branch", "hold_branch"],
    L.merge 13 "first" ["eval_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
