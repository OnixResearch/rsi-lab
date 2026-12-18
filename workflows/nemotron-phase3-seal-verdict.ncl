# Native Lattice Phase-3 Verdict Sealer DAG (`data-lab` + `environment-lab` + `research-lab`)
#
# Replaces sequential Python orchestration with an 11-node typed Lattice Nickel DAG
# invoking the compiled Rust `data-lab`, `environment-lab`, and `research-lab` binaries
# directly in parallel fan-out, joining via `Merge(All)`, branching via `Condition`,
# rendering confirmed §8/§6 reports ONLY on `WEIGHT_RSI_CONFIRMED`, rejoining via
# `Merge(First)` (upstream `lattice@fb2775ee`), and sealing `phase3_sealed_verdict.json`.
#
# Topology (11 nodes):
#
#   [0: prepare-receipt-input]
#     |--+--> [1: data-lab-lineage]    (Rust `data-lab audit-multigen-lineage`)
#     |  +--> [2: env-lab-calibration] (Rust `environment-lab audit-lockbox-calibration`)
#     |  +--> [3: research-lab-gate]   (Rust `research-lab gate-rsi-campaign` + `verify-rsi-receipt`)
#     v
#   [4: join-three-audits] (merge "all")
#     v
#   [5: extract-verdict] (emits CONFIRMED | HOLD)
#     v
#   [6: verdict-condition]
#     |-- confirmed --> [7: render-confirmed-reports] (Rust `research-lab render-rsi-report` md + adoc) --+
#     +-- hold      --> [8: render-hold-report]       (Rust `research-lab render-rsi-report` md only)   --+
#                                                                                                         v
#                                                                                         [9: join-verdict] (merge "first")
#                                                                                                         v
#                                                                                         [10: seal-final-summary]
#
# Environment knobs:
#   RSI_LAB_ROOT        Repo root (default: $PWD)
#   RSI_PHASE3_WS       Phase-3 evidence dir (default: $PWD/data/evidence/nemotron_rsi_phase3)
#   RSI_WORKSPACE       Output audit dir (default: $RSI_PHASE3_WS/sealed_audit)
#   RSI_VAULT_NOTE_OUT  Optional destination path to also copy confirmed Mneme vault .adoc note
#   DATA_LAB_BIN / ENVLAB_BIN / RESEARCH_LAB_BIN  Compiled Rust binary paths

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "nemotron-phase3-seal-verdict",
    description = "Native Lattice Phase-3 multi-lab verdict sealer invoking Rust data-lab, environment-lab, and research-lab directly",
    created = "2026-12-03T20:18:00Z",
    modified = "2026-12-03T20:18:00Z",
  },
  nodes = [
    L.shell_node 0 "prepare-receipt-input" 0 0 1,
    L.shell_node 1 "data-lab-lineage" 4 1 0,
    L.shell_node 2 "env-lab-calibration" 8 1 1,
    L.shell_node 3 "research-lab-gate" 12 1 2,
    L.merge_node 4 "join-three-audits" 16 ["data_lab", "env_lab", "research_lab"] 2 1,
    L.shell_node 5 "extract-verdict" 20 3 1,
    L.condition_node 6 "verdict-condition" 24 ["confirmed", "hold"] 4 1,
    L.shell_node 7 "render-confirmed-reports" 27 5 0,
    L.shell_node 8 "render-hold-report" 31 5 2,
    L.merge_node 9 "join-verdict" 35 ["confirmed_branch", "hold_branch"] 6 1,
    L.shell_node 10 "seal-final-summary" 38 7 1,
  ],
  edges = [
    # Fan-out from prepare-receipt-input stdout (1) to 3 compiled Rust labs
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 1, target = 12 },
    # Fan-in to join-three-audits (16, 17, 18 -> 19)
    { source = 5, target = 16 },
    { source = 9, target = 17 },
    { source = 13, target = 18 },
    # Merge -> extract-verdict -> verdict-condition
    { source = 19, target = 20 },
    { source = 21, target = 24 },
    # Condition branches -> render-confirmed / render-hold
    { source = 25, target = 27 },
    { source = 26, target = 31 },
    # Branch outputs -> join-verdict (merge "first") -> seal-final-summary
    { source = 28, target = 35 },
    { source = 32, target = 36 },
    { source = 37, target = 38 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "P3=\"${RSI_PHASE3_WS:-$PWD/data/evidence/nemotron_rsi_phase3}\"; "
      ++ "OUT=\"${RSI_WORKSPACE:-$P3/sealed_audit}\"; "
      ++ "mkdir -p \"$OUT\"; "
      ++ "python3 \"$RSI/seal_phase3_verdict.py\" prepare-input --ws-dir \"$P3\" --out-dir \"$OUT\""
    ),
    L.shell 1 180 (
      L.prologue
      ++ "OUT=$(cat); "
      ++ "P3=\"${RSI_PHASE3_WS:-$PWD/data/evidence/nemotron_rsi_phase3}\"; "
      ++ "BIN=\"${DATA_LAB_BIN:-$HOME/.cargo-target/release/data-lab}\"; "
      ++ "rm -rf \"$OUT/data_lab_lineage\"; "
      ++ "if [ -f \"$P3/g1_self_discoveries.jsonl\" ] && [ -f \"$P3/g2_self_discoveries.jsonl\" ]; then "
      ++ "  \"$BIN\" audit-multigen-lineage "
      ++ "    --gen \"G1=$P3/g1_self_discoveries.jsonl\" "
      ++ "    --gen \"G2=$P3/g2_self_discoveries.jsonl\" "
      ++ "    --corpus-id nemotron35-phase3-multigen "
      ++ "    --out \"$OUT/data_lab_lineage\" || true; "
      ++ "fi; "
      ++ "printf 'data-lab-done'"
    ),
    L.shell 2 180 (
      L.prologue
      ++ "OUT=$(cat); "
      ++ "P3=\"${RSI_PHASE3_WS:-$PWD/data/evidence/nemotron_rsi_phase3}\"; "
      ++ "BIN=\"${ENVLAB_BIN:-$HOME/.cargo-target/release/environment-lab}\"; "
      ++ "rm -rf \"$OUT/env_lab_calibration\"; "
      ++ "LB=\"$P3/external_lockbox\"; "
      ++ "PUB=$(ls \"$LB\"/exported/*/public_tasks.json \"$LB\"/export/public_tasks.json 2>/dev/null | head -n 1 || true); "
      ++ "LED=$(ls \"$LB\"/population/*/lockbox_ledger.json \"$LB\"/sealed/lockbox_ledger.json 2>/dev/null | head -n 1 || true); "
      ++ "if [ -f \"$LB/grade_attempt_01/aggregate_verdict.json\" ] && [ -n \"$PUB\" ] && [ -n \"$LED\" ]; then "
      ++ "  \"$BIN\" audit-lockbox-calibration "
      ++ "    --verdict \"$LB/grade_attempt_01/aggregate_verdict.json\" "
      ++ "    --public-tasks \"$PUB\" "
      ++ "    --lockbox-ledger \"$LED\" "
      ++ "    --baseline-arm G0_star "
      ++ "    --rule-kill-rate 0.0625 "
      ++ "    --require-rule-kill "
      ++ "    --require-consumed-ledger "
      ++ "    --out \"$OUT/env_lab_calibration\" || true; "
      ++ "fi; "
      ++ "printf 'env-lab-done'"
    ),
    L.shell 3 180 (
      L.prologue
      ++ "OUT=$(cat); "
      ++ "BIN=\"${RESEARCH_LAB_BIN:-$HOME/.cargo-target/release/research-lab}\"; "
      ++ "rm -rf \"$OUT/research_lab_gate\" \"$OUT/research_lab_verify.ok\"; "
      ++ "\"$BIN\" gate-rsi-campaign --input \"$OUT/research_lab_input.json\" --out \"$OUT/research_lab_gate\" || true; "
      ++ "test -f \"$OUT/research_lab_gate/gate_verdict.json\"; "
      ++ "\"$BIN\" verify-rsi-receipt --receipt \"$OUT/research_lab_gate/gate_verdict.json\" > \"$OUT/research_lab_verify.ok\"; "
      ++ "printf 'research-lab-done'"
    ),
    L.merge 4 "all" ["data_lab", "env_lab", "research_lab"],
    L.shell 5 60 (
      L.prologue
      ++ "python3 \"$RSI/seal_phase3_verdict.py\" extract-verdict --out-dir \"{{ node:0:port:1|trim }}\""
    ),
    L.condition 6 [
      { label = "confirmed", predicate = "eq:CONFIRMED" },
      { label = "hold", predicate = "eq:HOLD" },
    ],
    L.shell 7 180 (
      L.prologue
      ++ "OUT=\"{{ node:0:port:1|trim }}\"; "
      ++ "BIN=\"${RESEARCH_LAB_BIN:-$HOME/.cargo-target/release/research-lab}\"; "
      ++ "printf 'CONFIRMED\\n' > \"$OUT/confirmed_branch.marker\"; "
      ++ "\"$BIN\" render-rsi-report --input \"$OUT/research_lab_input.json\" --format markdown > \"$OUT/phase3_plain_english_report.md\"; "
      ++ "\"$BIN\" render-rsi-report --input \"$OUT/research_lab_input.json\" --format asciidoc > \"$OUT/phase3_mneme_vault_note.adoc\"; "
      ++ "if [ -n \"${RSI_VAULT_NOTE_OUT:-}\" ]; then cp \"$OUT/phase3_mneme_vault_note.adoc\" \"$RSI_VAULT_NOTE_OUT\"; fi; "
      ++ "printf 'confirmed-rendered'"
    ),
    L.shell 8 180 (
      L.prologue
      ++ "OUT=\"{{ node:0:port:1|trim }}\"; "
      ++ "BIN=\"${RESEARCH_LAB_BIN:-$HOME/.cargo-target/release/research-lab}\"; "
      ++ "printf 'HOLD\\n' > \"$OUT/hold_branch.marker\"; "
      ++ "\"$BIN\" render-rsi-report --input \"$OUT/research_lab_input.json\" --format markdown > \"$OUT/phase3_plain_english_report.md\"; "
      ++ "printf 'hold-rendered'"
    ),
    L.merge 9 "first" ["confirmed_branch", "hold_branch"],
    L.shell 10 120 (
      L.prologue
      ++ "python3 \"$RSI/seal_phase3_verdict.py\" assemble-summary --out-dir \"{{ node:0:port:1|trim }}\""
    ),
  ],
}
) | L.Workflow
