# `Nemotron-NobleV3-RSI-v5`: Noble v3 Verified Systems Kernel RSI (`G0 -> G1 -> G2`)
#
# Sprint 76 v5 (building on `v4` Vault Note 131's `+25.00 pp`, `8W:0L`, `p1 = 0.003906` Stage-A breakthrough):
# 1. Upstream Rising-Tide Fix #1 (`OnixResearch/noble-lang @ 504b1883`, `28/28` tests PASS):
#    `E_EVAL_WRONG_BUFFER` now reports the exact first differing byte offset + aligned 16-byte window + `u64_le`
#    word comparison instead of truncating to bytes `0..16`, unblinding `noble_t1_slab_op` and `noble_t2_slab_batch`.
# 2. Upstream Rising-Tide Fix #2 (`OnixResearch/environment-lab @ f1faa4d`, `47/47` unit + all integration tests PASS,
#    synced in `tools/nemotron-rsi/noble_v3_tasks.py`): specifies the unambiguous signed `int8` x packed-`int4` binary
#    layout in `noble_t2_q16_gemv_relu` (live DEV smoke jumped `0/6 -> 3/3 (100%)` and `noble_t2_slab_batch` -> `2/3`).
# 3. Calibrated `grad_accum = 1` schedule (`--max-steps 5 --lr 1.5e-4` Stage A to avoid overshooting already-solved
#    clusters while preserving `g1_c3` `+8W:0L`; `--g2-steps 5 --frozen-steps 5 --lr 1.8e-4 --replay-t1-ratio 1` Stage B
#    for `3` Tier-2 `pos` + `2` Tier-1 `rep` updates): projected DEV = ~6,113s (3 clusters) / ~6,758s (4/4 clusters)
#    <= 7,200.0s, fail-closed via `_enforce_dev_budget_cap`; VAL + 5-cohort blind lockbox ~3,950s <= 7,200.0s.
# 4. 100% exclusion of ALL 16 `v1`, `v2`, `v3`, and `v4` exposed DEV + EVAL manifests on fresh `--base-seed 2028051501`.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-noblev3-rsi-v5",
    description = "Sprint 76 v5 Noble v3 Verified Systems Kernel RSI (G0 -> G1 -> G2): upstream noble-lang @ 504b1883 buffer-diff offset fix + environment-lab @ f1faa4d q16_gemv_relu binary layout spec + chat-template aligned grad_accum=1 Nemotron LoRA + DEV_GUARD_32 + 5-cohort blind lockbox",
    created = "2026-12-18T15:45:00Z",
    modified = "2026-12-18T15:45:00Z",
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
      ++ "W=\"${RSI_NOBLEV3_V5_WS_DIR:-$PWD/data/evidence/nemotron_noblev3_rsi_v5}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -rf \"$W/datalab_pre_gpu\"; "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" prepare-corpus --ws-dir \"$W\" "
      ++ "--base-seed 2028051501 --wave-name Nemotron-NobleV3-RSI-v5 "
      ++ "--remote-tag noblev3_v5 --ladder noble_t1_to_t2 "
      ++ "--g1-per-family 10 --g2-per-family 6 --cg1-per-family 4 --cg2-per-family 4 "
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
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-multigen-lineage "
      ++ "--gen \"G1=$W/dev_search_g1_manifest.jsonl\" "
      ++ "--gen \"G2=$W/dev_search_g2_manifest.jsonl\" "
      ++ "--dev-guard \"$W/dev_guard_all_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "--eval-confirm \"$W/ret_coding_manifest.jsonl\" "
      ++ "--require-teacher-calls --strict-within-gen-dups "
      ++ "--corpus-id nemotron-noblev3-rsi-v5-corpus "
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
      ++ "--corpus-id nemotron-noblev3-rsi-v5-g1 "
      ++ "--out \"$W/datalab_g1\" "
      ++ "> \"$W/logs/01-datalab-g1.out\" 2> \"$W/logs/01-datalab-g1.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 4800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/routed_skill_v4_stage.py\" train-and-gate-g1 --ws-dir \"$W\" "
      ++ "--max-steps 5 --grad-accum 1 --lr 1.5e-4 --kl-beta 0.05 --max-train-loss 0.25 --g1-pos-all-solved "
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
      ++ "--corpus-id nemotron-noblev3-rsi-v5-stage-b "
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
      ++ "--g2-steps 5 --g2-lr 1.8e-4 --frozen-steps 5 --frozen-lr 1.8e-4 --grad-accum 1 --kl-beta 0.05 --replay-t1-ratio 1 --stage-b-pos-all-solved "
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
