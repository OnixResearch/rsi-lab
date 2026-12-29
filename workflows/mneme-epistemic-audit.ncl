# Mneme Epistemic Audit & Closed-Loop Knowledge DAG (`mneme@f04cfc29+` via Lattice)
#
# Turns Mneme from a write-only Vault Note archive into a live, fail-closed epistemic
# reasoning pipeline orchestrated in Lattice Nickel:
#   - Node 0: Check `docs/architecture.mneme` (`--strict`) + sync pinned operational playbooks
#   - Node 1: Ingest aggregate epoch receipts via `mneme lab ingest` (ZERO VAL/EVAL trajectory reads)
#   - Nodes 2..5 (4-way parallel fan-out -> Merge("all")):
#       * Node 2: Standing Datalog `mneme lab frontier` query
#       * Node 3: Quantitative `mneme memory check-bounds` hygiene/cap audit
#       * Node 4: Pearl Rung 2-3 `mneme memory causal-audit` confound check
#       * Node 5: ALBI `mneme memory induce-rules` + exact-rational VOI `plan-experiments`
#   - Node 7: Consolidate read-only `epistemic_brief.json` for `M_t` and operators

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "mneme-epistemic-audit",
    description = "Typed Lattice DAG wiring rsi-lab aggregate epoch receipts into Mneme lab ingest, standing Datalog frontier, check-bounds, Pearl causal-audit, ALBI rule induction, VOI experiment planning, and pinned playbooks.",
    created = "2026-12-29T19:15:00Z",
    modified = "2026-12-29T19:15:00Z",
  },
  nodes = [
    L.shell_node 0 "arch-check-and-sync-playbooks" 0 0 0,
    L.shell_node 1 "backfill-lab-ingest" 4 1 0,
    L.shell_node 2 "query-lab-frontier" 8 2 0,
    L.shell_node 3 "audit-metric-bounds" 12 2 1,
    L.shell_node 4 "audit-causal-identifiability" 16 2 2,
    L.shell_node 5 "induce-albi-rules-and-voi" 20 2 3,
    L.merge_node 6 "join-epistemic-audits" 24 ["frontier", "bounds", "causal", "albi_voi"] 3 0,
    L.shell_node 7 "emit-epistemic-brief" 29 4 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 5, target = 12 },
    { source = 5, target = 16 },
    { source = 5, target = 20 },
    { source = 9, target = 24 },
    { source = 13, target = 25 },
    { source = 17, target = 26 },
    { source = 21, target = 27 },
    { source = 28, target = 29 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "W=\"${RSI_MNEME_AUDIT_WS:-$ROOT/.runtime/mneme-epistemic-audit}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$MNEME\" check \"$ROOT/docs/architecture.mneme\" --strict --json > \"$W/arch_check.json\" 2> \"$W/logs/00-arch.err\"; "
      ++ "python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" sync-playbooks > \"$W/playbooks.json\" 2> \"$W/logs/00-playbooks.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "REV=$(git -C \"$ROOT\" rev-parse --short HEAD 2>/dev/null || printf 'HEAD'); "
      ++ "FL=\"\"; if [ -f \"$ROOT/flake.lock\" ]; then FL=\"--flake-lock $ROOT/flake.lock\"; fi; "
      ++ "if [ -n \"${RSI_MNEME_EPOCHS:-}\" ]; then "
      ++ "  python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" backfill-epochs --evidence-root \"$EV\" --target-rev \"$REV\" $FL --epochs $RSI_MNEME_EPOCHS > \"$W/ingest.json\" 2> \"$W/logs/01-ingest.err\"; "
      ++ "else "
      ++ "  python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" backfill-epochs --evidence-root \"$EV\" --target-rev \"$REV\" $FL > \"$W/ingest.json\" 2> \"$W/logs/01-ingest.err\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "\"$MNEME\" lab frontier \"$VAULT\" --scope \"$SCOPE\" > \"$W/lab_frontier.json\" 2> \"$W/logs/02-frontier.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "EPOCHS=\"${RSI_MNEME_AUDIT_EPOCHS:-meta_epoch_029 meta_epoch_030 meta_epoch_031}\"; "
      ++ "python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" check-bounds --evidence-root \"$EV\" --epochs $EPOCHS > \"$W/bounds.json\" 2> \"$W/logs/03-bounds.err\" || true; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "EPOCHS=\"${RSI_MNEME_AUDIT_EPOCHS:-meta_epoch_029 meta_epoch_030 meta_epoch_031}\"; "
      ++ "python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" causal-audit --evidence-root \"$EV\" --epochs $EPOCHS > \"$W/causal.json\" 2> \"$W/logs/04-causal.err\" || true; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "if [ -n \"${RSI_MNEME_EPOCHS:-}\" ]; then "
      ++ "  python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" induce-rules --evidence-root \"$EV\" --epochs $RSI_MNEME_EPOCHS > \"$W/albi_rules.json\" 2> \"$W/logs/05-albi.err\"; "
      ++ "else "
      ++ "  python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" induce-rules --evidence-root \"$EV\" > \"$W/albi_rules.json\" 2> \"$W/logs/05-albi.err\"; "
      ++ "fi; "
      ++ "python3 \"$ROOT/tools/nemotron-rsi/mneme_epistemic_bridge.py\" --mneme-bin \"$MNEME\" --vault \"$VAULT\" --scope \"$SCOPE\" plan-experiments > \"$W/voi_plan.json\" 2> \"$W/logs/05-voi.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge_all 6 ["frontier", "bounds", "causal", "albi_voi"],
    L.shell_with_env 7 60 [L.env_var "RSI_AUDIT_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_AUDIT_WS_FROM_INIT:?missing RSI_AUDIT_WS_FROM_INIT}\"; "
      ++ "python3 -c 'import json,pathlib,sys; w=pathlib.Path(sys.argv[1]); brief={k:json.loads((w/f\"{k}.json\").read_text()) for k in (\"arch_check\",\"playbooks\",\"ingest\",\"lab_frontier\",\"bounds\",\"causal\",\"albi_rules\",\"voi_plan\") if (w/f\"{k}.json\").is_file()}; (w/\"epistemic_brief.json\").write_text(json.dumps(brief,indent=2)); print(json.dumps({\"schema\":\"rsi-lab.mneme-epistemic-brief.v1\",\"ingested\":brief.get(\"ingest\",{}).get(\"ingested\",0),\"playbooks\":brief.get(\"playbooks\",{}).get(\"synced\",0),\"bounds_all_passed\":brief.get(\"bounds\",{}).get(\"all_passed\"),\"causal_all_passed\":brief.get(\"causal\",{}).get(\"all_passed\"),\"albi_rules\":len(brief.get(\"albi_rules\",{}).get(\"proposedRules\",[])),\"voi_ranked\":len(brief.get(\"voi_plan\",{}).get(\"rankedExperiments\",[]))}))' \"$W\""
    ),
  ],
}
) | L.Workflow
