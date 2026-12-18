# `Nemotron-Latent-v1` — Mamba-2 23-Layer SSM-State Telepathy DAG (Lattice Nickel)
#
# 11 atomic, idempotent Lattice nodes (Stage-0 v2 post-Claude Opus 5.5 `#518` & Gemini 4 Neon `#519` reviews),
# wiring compiled Rust `data-lab`, `inference-lab` (SSM-v2 @ 10a97b0f), and blind external `environment-lab` directly:
#
#   [0: prepare-manifests + data-lab] -> [1: dev-screen-train (1 GPU load: jitter + G0 guard + train Arch A/B + diagnostics)]
#     -> [2: dev-gate-condition (CONTINUE vs STOP_DEV)]
#          |-- STOP_DEV -> [3: dev-hold-seal] -----------------------------------------------------------------------+
#          +-- CONTINUE -> [4: eval-confirm-96 (1 GPU load: 6 arms F=0 + trio F=32,128 + OOF_36 active)]             |
#                            -> [5: decision-gate (inference-lab SSM-v2 + stratified exact + CMH)]                    |
#                            -> [6: lockbox-condition (PROMOTE vs HOLD)]                                              |
#                                 |-- PROMOTE -> [7: envlab-blind-lockbox] --+                                        |
#                                 +-- HOLD    -> [8: lockbox-held] ----------+-> [9: join-lockbox] -------------------+-> [10: join-final]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-latent-v1",
    description = "Nemotron-Latent-v1: 23-layer Mamba-2 SSM-state telepathy (<=256 B quantized wire, PostPrefillBlend, ZeroScoutLeak, 6-arm control matrix + F in {0,32,128}, inference-lab SSM-v2 + blind environment-lab lockbox)",
    created = "2026-12-04T18:28:00Z",
    modified = "2026-12-04T18:28:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-manifests-and-datalab" 0 0 1,
    L.shell_node 1 "dev-screen-train" 4 1 1,
    L.condition_node 2 "dev-gate-condition" 8 ["continue", "stop_dev"] 2 1,
    L.shell_node 3 "dev-hold-seal" 11 3 2,
    L.shell_node 4 "eval-confirm-96" 15 3 0,
    L.shell_node 5 "decision-gate" 19 4 0,
    L.condition_node 6 "lockbox-condition" 23 ["promote", "hold"] 5 0,
    L.shell_node 7 "envlab-blind-lockbox" 26 6 0,
    L.shell_node 8 "lockbox-held" 30 6 1,
    L.merge_node 9 "join-lockbox" 34 ["promote_branch", "hold_branch"] 7 0,
    L.merge_node 10 "join-final" 37 ["eval_branch", "dev_hold_branch"] 8 1,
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
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/nemotron_latent_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/latent_v1_stage.py\" prepare-manifests --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-prepare.out\" 2> \"$W/logs/00-prepare.err\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$W/data_lab_lineage\"; "
      ++ "\"$BIN\" audit-multigen-lineage "
      ++ "  --gen \"G1=$W/dev_train_manifest.jsonl\" "
      ++ "  --dev-guard \"$W/dev_guard_manifest.jsonl\" "
      ++ "  --eval-confirm \"$W/eval_confirm_manifest.jsonl\" "
      ++ "  --require-teacher-calls "
      ++ "  --corpus-id nemotron-latent-v1-splits "
      ++ "  --out \"$W/data_lab_lineage\" "
      ++ ">> \"$W/logs/00-prepare.out\" 2>> \"$W/logs/00-prepare.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 7500 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/latent_v1_stage.py\" dev-screen-train --ws-dir \"$W\" "
      ++ "--max-steps \"${LV1_MAX_STEPS:-25}\" --lr \"${LV1_LR:-3e-4}\" "
      ++ "--k-rollouts \"${LV1_K_ROLLOUTS:-4}\" --rollout-temp \"${LV1_TEMP:-0.7}\" "
      ++ "2> \"$W/logs/01-dev-screen-train.err\""
    ),
    L.condition 2 [
      { label = "continue", predicate = "eq:CONTINUE" },
      { label = "stop_dev", predicate = "eq:STOP_DEV" },
    ],
    L.shell 3 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"STOP_DEV\"; "
      ++ "python3 \"$RSI/latent_v1_stage.py\" dev-hold-seal --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/03-dev-hold.out\" 2> \"{{ node:0:port:1|trim }}/logs/03-dev-hold.err\"; "
      ++ "printf 'dev-hold-done'"
    ),
    L.shell 4 7500 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"CONTINUE\"; "
      ++ "W=\"{{ node:0:port:1|trim }}\"; "
      ++ "python3 \"$RSI/latent_v1_stage.py\" eval-confirm-96 --ws-dir \"$W\" "
      ++ "> \"$W/logs/04-eval-confirm-96.out\" 2> \"$W/logs/04-eval-confirm-96.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/latent_v1_stage.py\" decision-gate --ws-dir \"$W\" "
      ++ "2> \"$W/logs/05-decision-gate.err\""
    ),
    L.condition 6 [
      { label = "promote", predicate = "eq:PROMOTE" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 7 3600 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"PROMOTE\"; "
      ++ "python3 \"$RSI/latent_v1_stage.py\" envlab-blind-lockbox --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/07-lockbox.out\" 2> \"{{ node:0:port:1|trim }}/logs/07-lockbox.err\"; "
      ++ "printf 'lockbox-done'"
    ),
    L.shell 8 60 (
      L.prologue
      ++ "DEC=$(cat); "
      ++ "test \"$DEC\" = \"HOLD\"; "
      ++ "python3 \"$RSI/latent_v1_stage.py\" lockbox-held --ws-dir \"{{ node:0:port:1|trim }}\" "
      ++ "> \"{{ node:0:port:1|trim }}/logs/08-lockbox-held.out\" 2> \"{{ node:0:port:1|trim }}/logs/08-lockbox-held.err\"; "
      ++ "printf 'lockbox-held'"
    ),
    L.merge 9 "first" ["promote_branch", "hold_branch"],
    L.merge 10 "first" ["eval_branch", "dev_hold_branch"],
  ],
}
) | L.Workflow
