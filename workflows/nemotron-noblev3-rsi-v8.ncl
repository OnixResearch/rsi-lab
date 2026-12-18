# `Nemotron-NobleV3-RSI-v8`: G0-Surprise-Weighted Multi-Generation Noble v3 RSI (`G0 -> G1 -> G2`)
#
# Sprint 76 v8 (building on `v7` Vault Note 134 + controlled DEV A/B breakthrough `task-4735`):
# 1. Controlled DEV A/B Breakthrough (`task-4706` vs `task-4735` on identical 5 `v7` `tlv_stream` examples):
#    - Uniform SFT (`alpha = 0.0`, 6 steps, `lr = 1.8e-4`): `g2_c2 = 0/4`, `frozen_c2 = 0/4` on held-out `DEV_CG2`.
#    - G0-Surprise-Weighted SFT (`--surprise-weight-alpha 2.0`, 6 steps, `lr = 1.8e-4`, `kl_beta = 0.02`, weighting
#      each completion token by `clamp(0.05 + alpha * (-lp_ref), 0.05, 8.0)` mean-normalized to `1.0` while keeping
#      the KL anchor uniform): `g2_c2` jumped `0/4 -> 4/4 (100%!)` while matched-budget `frozen_c2` stayed `0/4 (0%)`
#      -- a `+100.0 pp (+4W : 0L)` causal multi-generation inheritance gap!
# 2. Preserves exact `v7`-proven Stage A (`+25.00 pp, 8W:0L, p1 = 0.003906` on `DEV_GUARD_32`, `0` losses),
#    resident `--network none` `nemotron-trainer-daemon` on `spark-a0a0` (`0.0s` cold reload, saving `~800s` DEV),
#    authoritative bit-exact serving on `spark-6d1b`, `OnixResearch/noble-lang @ 504b1883`, and
#    `OnixResearch/environment-lab @ f1faa4d` 5-cohort blind single-use `noble-nssa-t2` lockbox.
# 3. `v7`-anchored DEV worker-seconds budget (`0.0s` resident trainer load, `62s/step`):
#    `458 (search_g1) + 717 (train_g1) + 1,161 (gate_g1) + 921 (search_stage_b) + 2,790..3,160 (train_stage_b) + 446 (gate_stage_b)`
#    = `~6,493s` (2 Stage-B clusters) / `~6,865s` (3 Stage-B clusters) `<= 7,200.0s`, fail-closed via `_enforce_dev_budget_cap`;
#    `VAL + 5-cohort blind lockbox ~3,950s <= 7,200.0s`.
# 4. 100% exclusion of ALL 28 `v1`..`v7` exposed DEV + EVAL manifests on fresh `--base-seed 2028081501`.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-noblev3-rsi-v8",
    description = "Sprint 76 v8 G0-Surprise-Weighted Noble v3 Verified Systems Kernel RSI (G0 -> G1 -> G2): surprise_weight_alpha=2.0 paired grad_accum=2 Stage B + resident offline trainer daemon + upstream noble-lang @ 504b1883 & environment-lab @ f1faa4d + 5-cohort blind lockbox",
    created = "2026-12-18T22:25:00Z",
    modified = "2026-12-18T22:25:00Z",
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
      ++ "W=\"${RSI_NOBLEV3_V8_WS_DIR:-$PWD/data/evidence/nemotron_noblev3_rsi_v8}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "--base-seed 2028081501 --wave-name Nemotron-NobleV3-RSI-v8 "
      ++ "--remote-tag noblev3_v8 --ladder noble_t1_to_t2 "
      ++ "--g1-per-family 8 --g2-per-family 5 --cg1-per-family 4 --cg2-per-family 4 "
      ++ "--guard-per-family 8 --guard-tier 1 --eval-t2-per-family 6 "
      ++ "--repair-temp 0.80 --guard-max-workers 12 "
      ++ "--same-server-baseline --hot-lora-parent --canonicalize-sft-code "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v1/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v1/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v1/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v1/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v2/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v2/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v2/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v2/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v3/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v3/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v3/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v3/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v4/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v4/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v4/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v4/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v5/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v5/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v5/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v5/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v6/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v6/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v6/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v6/eval_confirm_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v7/dev_search_g1_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v7/dev_search_g2_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v7/dev_guard_all_manifest.jsonl\" "
      ++ "--exclude-manifest \"$PWD/data/evidence/nemotron_noblev3_rsi_v7/eval_confirm_manifest.jsonl\" "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v8-corpus "
      ++ "--out \"$W/datalab_pre_gpu\" "
      ++ "> \"$W/logs/00-datalab.out\" 2> \"$W/logs/00-datalab.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/datalab_g1\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" search-g1 --ws-dir \"$W\" --repair-turns 2 --repair-temp 0.80 "
      ++ "> \"$W/logs/01-search-g1.out\" 2> \"$W/logs/01-search-g1.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/g1_positive_lineage.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v8-g1 "
      ++ "--out \"$W/datalab_g1\" "
      ++ "> \"$W/logs/01-datalab-g1.out\" 2> \"$W/logs/01-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 4800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 4 --grad-accum 2 --lr 1.8e-4 --kl-beta 0.05 --surprise-weight-alpha 0.0 --max-train-loss 0.25 --g1-pos-all-solved "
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
      ++ "--corpus-id nemotron-noblev3-rsi-v8-stage-b "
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
    L.shell 8 6000 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"SAT_OK\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-stage-b --ws-dir \"$W\" "
      ++ "--g2-steps 6 --g2-lr 1.8e-4 --frozen-steps 6 --frozen-lr 1.8e-4 --grad-accum 2 --kl-beta 0.02 --surprise-weight-alpha 2.0 --replay-t1-ratio 1 --stage-b-pos-all-solved "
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
    L.shell 11 4500 (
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
) | L.Workflow
