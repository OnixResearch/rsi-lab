# Neon-Bootstrap Multi-Lab & Mneme Automated Epistemic Closeout DAG
#
# Automated post-wave multi-lab and Mneme closeout for `data/evidence/neon_bootstrap_v1/wave_*`
# (strictly aggregate-only receipts; ZERO VAL/LOCKBOX trajectory inspection; ZERO Python glue):
#   - Node 0 (`arch-check-and-pack-waves`):
#       * `mneme check docs/architecture.mneme --strict --json`
#       * Resolve `rsi-tools` carrying `lab-bridge` subcommand
#       * Pack discovered/configured `wave_*` dirs via `rsi-tools lab-bridge pack-wave-run`
#       * Run bounded `<1s` `inference-lab tokenizer` + `inference-lab lifecycle` contracts
#   - Nodes 1..4 (Node 4 parallel read-only ALBI/bounds; Mneme vault writers serialized 1 -> 2 -> 3 to avoid stale base revision):
#       * Node 1 (`mneme-lab-ingest-waves`)    [branch `lab_ingest`]:  `mneme lab ingest` for every COMPLETE bundle
#       * Node 2 (`mneme-rsi-record-ledger`)   [branch `rsi_ledger`]:  idempotent `mneme rsi record` + fail-closed `mneme rsi status` (after Node 1)
#       * Node 3 (`mneme-lab-frontier-query`)  [branch `frontier`]:    read-only post-write `mneme lab frontier` + `mneme memory conflicts` (after Node 2)
#       * Node 4 (`albi-summary-and-bounds`)   [branch `albi_bounds`]: `rsi-tools lab-bridge emit-albi-summary` (parallel with 1..3)
#   - Node 5 (`join-closeout`): `Merge(All)` over `["lab_ingest", "rsi_ledger", "frontier", "albi_bounds"]`
#   - Node 6 (`emit-closeout-brief`): consolidate aggregate receipts into `$W/epistemic_closeout_brief.json`

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "neon-bootstrap-epistemic-closeout",
    description = "Typed Lattice Nickel DAG automating post-wave multi-lab (rsi-lab + inference-lab) and Mneme epistemic closeout for neon_bootstrap_v1 waves strictly from aggregate-only receipts.",
    created = "2027-01-02T17:35:00Z",
    modified = "2027-01-02T17:35:00Z",
  },
  nodes = [
    L.shell_node 0 "arch-check-and-pack-waves" 0 0 1,
    L.shell_node 1 "mneme-lab-ingest-waves" 4 1 0,
    L.shell_node 2 "mneme-rsi-record-ledger" 8 1 1,
    L.shell_node 3 "mneme-lab-frontier-query" 12 1 2,
    L.shell_node 4 "albi-summary-and-bounds" 16 1 3,
    L.merge_node 5 "join-closeout" 20 ["lab_ingest", "rsi_ledger", "frontier", "albi_bounds"] 2 1,
    L.shell_node 6 "emit-closeout-brief" 25 3 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 1, target = 16 },
    { source = 5, target = 20 },
    { source = 9, target = 21 },
    { source = 13, target = 22 },
    { source = 17, target = 23 },
    { source = 24, target = 25 },
  ],
  configs = [
    # Node 0: Check architecture.mneme strictly, resolve rsi-tools with lab-bridge,
    # pack wave bundles, and run bounded inference-lab tokenizer/lifecycle contracts.
    L.shell 0 180 (
      L.prologue
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "W=\"${RSI_CLOSEOUT_WS:-$ROOT/.runtime/neon-bootstrap-epistemic-closeout}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/neon_bootstrap_v1}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "INFERENCE_LAB=\"${RSI_INFERENCE_LAB_BIN:-}\"; "
      ++ "if [ -z \"$INFERENCE_LAB\" ]; then INFERENCE_LAB=\"${INFERENCE_LAB_BIN:-}\"; fi; "
      ++ "if [ -z \"$INFERENCE_LAB\" ]; then INFERENCE_LAB=\"$(command -v inference-lab 2>/dev/null || true)\"; fi; "
      ++ "if [ -z \"$INFERENCE_LAB\" ] && [ -x \"$HOME/.local/bin/inference-lab\" ]; then INFERENCE_LAB=\"$HOME/.local/bin/inference-lab\"; fi; "
      ++ "USE_INFERENCE_LAB=\"${RSI_USE_INFERENCE_LAB:-}\"; "
      ++ "if [ -z \"$USE_INFERENCE_LAB\" ]; then "
      ++ "  if [ -n \"$INFERENCE_LAB\" ] && command -v \"$INFERENCE_LAB\" >/dev/null 2>&1; then USE_INFERENCE_LAB=1; else USE_INFERENCE_LAB=0; fi; "
      ++ "elif [ \"$USE_INFERENCE_LAB\" = \"1\" ] && { [ -z \"$INFERENCE_LAB\" ] || ! command -v \"$INFERENCE_LAB\" >/dev/null 2>&1; }; then "
      ++ "  echo 'E_INFERENCE_LAB_NOT_FOUND: RSI_USE_INFERENCE_LAB=1 but inference-lab binary is not executable' >&2; exit 1; "
      ++ "fi; "
      ++ "TARGET_REV=\"${RSI_TARGET_REV:-$(git -C \"$ROOT\" rev-parse HEAD 2>/dev/null || printf 'unknown')}\"; "
      ++ "rm -rf \"$W/bundles\"; "
      ++ "mkdir -p \"$W/logs\" \"$W/bundles\"; "
      ++ "printf '%s' \"$TARGET_REV\" > \"$W/target_rev.txt\"; "
      ++ "\"$MNEME\" check \"$ROOT/docs/architecture.mneme\" --strict --json > \"$W/arch_check.json\" 2> \"$W/logs/00-arch.err\"; "
      ++ "RESOLVED_BIN=\"\"; "
      ++ "for CAND in \"${RSI_TOOLS_BIN:-}\" \"$HOME/.cargo-target/debug/rsi-tools\" \"$HOME/.cargo-target/release/rsi-tools\" \"$(command -v rsi-tools 2>/dev/null || true)\"; do "
      ++ "  if [ -n \"$CAND\" ] && command -v \"$CAND\" >/dev/null 2>&1 && \"$CAND\" lab-bridge --help >/dev/null 2>&1; then "
      ++ "    RESOLVED_BIN=\"$CAND\"; "
      ++ "    break; "
      ++ "  fi; "
      ++ "done; "
      ++ "if [ -z \"$RESOLVED_BIN\" ]; then "
      ++ "  echo 'E_RSI_TOOLS_LAB_BRIDGE_MISSING: no rsi-tools binary with lab-bridge subcommand found' >&2; "
      ++ "  exit 1; "
      ++ "fi; "
      ++ "RSI_TOOLS_BIN=\"$RESOLVED_BIN\"; "
      ++ "printf '%s' \"$RSI_TOOLS_BIN\" > \"$W/rsi_tools_bin.txt\"; "
      ++ "WAVES=\"\"; "
      ++ "if [ -n \"${RSI_CLOSEOUT_WAVES:-}\" ]; then "
      ++ "  WAVES=\"$RSI_CLOSEOUT_WAVES\"; "
      ++ "else "
      ++ "  for D in \"$EV\"/wave_*; do "
      ++ "    if [ -d \"$D\" ]; then "
      ++ "      HAS_RCPT=0; "
      ++ "      if [ -f \"$D/g0_smoke_receipt.json\" ] || [ -f \"$D/wave_custody_summary.json\" ]; then HAS_RCPT=1; fi; "
      ++ "      if [ \"$HAS_RCPT\" -eq 0 ]; then "
      ++ "        for SB in \"$D\"/wave_*_scoreboard.json \"$D\"/evals/wave_*_scoreboard.json; do "
      ++ "          if [ -f \"$SB\" ]; then HAS_RCPT=1; break; fi; "
      ++ "        done; "
      ++ "      fi; "
      ++ "      if [ \"$HAS_RCPT\" -eq 1 ]; then "
      ++ "        WNAME=$(basename \"$D\"); "
      ++ "        WAVES=\"${WAVES:+$WAVES }$WNAME\"; "
      ++ "      fi; "
      ++ "    fi; "
      ++ "  done; "
      ++ "fi; "
      ++ "for WAVE_NAME in $WAVES; do "
      ++ "  rm -rf \"$W/bundles/$WAVE_NAME\"; "
      ++ "  \"$RESOLVED_BIN\" lab-bridge pack-wave-run --wave-dir \"$EV/$WAVE_NAME\" --out-dir \"$W/bundles/$WAVE_NAME\" --target-rev auto > \"$W/logs/00-pack-${WAVE_NAME}.out\" 2> \"$W/logs/00-pack-${WAVE_NAME}.err\"; "
      ++ "done; "
      ++ "if [ \"$USE_INFERENCE_LAB\" = \"1\" ]; then "
      ++ "  rm -rf \"$W/bundles/inference_tokenizer\" \"$W/bundles/inference_lifecycle\"; "
      ++ "  \"$INFERENCE_LAB\" tokenizer --out \"$W/bundles/inference_tokenizer\" > \"$W/logs/00-inf-tokenizer.out\" 2> \"$W/logs/00-inf-tokenizer.err\"; "
      ++ "  \"$INFERENCE_LAB\" lifecycle --out \"$W/bundles/inference_lifecycle\" > \"$W/logs/00-inf-lifecycle.out\" 2> \"$W/logs/00-inf-lifecycle.err\"; "
      ++ "  if [ ! -f \"$W/bundles/inference_tokenizer/COMPLETE\" ] || [ ! -f \"$W/bundles/inference_lifecycle/COMPLETE\" ]; then "
      ++ "    echo 'E_INFERENCE_LAB_CONTRACTS_INCOMPLETE: missing COMPLETE marker in inference-lab closeout bundle' >&2; exit 1; "
      ++ "  fi; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1 (parallel branch `lab_ingest`): Ingest every COMPLETE bundle into Mneme lab store.
    L.shell 1 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "TARGET_REV=$(cat \"$W/target_rev.txt\"); "
      ++ "set --; "
      ++ "if [ -f \"$ROOT/mantle.lock\" ]; then "
      ++ "  set -- --flake-lock \"$ROOT/mantle.lock\"; "
      ++ "elif [ -f \"$ROOT/mantle.ncl\" ]; then "
      ++ "  set -- --flake-lock \"$ROOT/mantle.ncl\"; "
      ++ "fi; "
      ++ ": > \"$W/logs/01-ingest-items.ndjson\"; "
      ++ "for BDIR in \"$W\"/bundles/*; do "
      ++ "  if [ -d \"$BDIR\" ] && [ -f \"$BDIR/COMPLETE\" ]; then "
      ++ "    BNAME=$(basename \"$BDIR\"); "
      ++ "    case \"$BNAME\" in "
      ++ "      inference_*) LAB=\"inference-lab\" ;; "
      ++ "      data_lab_*) LAB=\"data-lab\" ;; "
      ++ "      *) LAB=\"rsi-lab\" ;; "
      ++ "    esac; "
      ++ "    BUNDLE_REV=\"$(jq -r '.target_rev // empty' \"$BDIR/inputs.json\" 2>/dev/null || true)\"; "
      ++ "    if [ -z \"$BUNDLE_REV\" ]; then "
      ++ "      case \"$BNAME\" in "
      ++ "        inference_*) BUNDLE_REV=\"$TARGET_REV\" ;; "
      ++ "        *) echo \"E_BUNDLE_TARGET_REV_MISSING: missing .target_rev in $BDIR/inputs.json\" >&2; exit 1 ;; "
      ++ "      esac; "
      ++ "    fi; "
      ++ "    IDEM_KEY=\"neon-closeout-${BNAME}-${BUNDLE_REV}\"; "
      ++ "    \"$MNEME\" lab ingest --lab \"$LAB\" --scope \"$SCOPE\" --target-repo \"OnixResearch/rsi-lab\" --target-rev \"$BUNDLE_REV\" --actor \"neon-bootstrap-closeout\" --idempotency-key \"$IDEM_KEY\" \"$@\" \"$VAULT\" \"$BDIR\" > \"$W/logs/01-ingest-${BNAME}.json\" 2> \"$W/logs/01-ingest-${BNAME}.err\"; "
      ++ "    jq -nc --arg bundle \"$BNAME\" --arg lab \"$LAB\" --arg target_rev \"$BUNDLE_REV\" --arg idempotency_key \"$IDEM_KEY\" '{bundle: $bundle, lab: $lab, target_rev: $target_rev, idempotency_key: $idempotency_key}' >> \"$W/logs/01-ingest-items.ndjson\"; "
      ++ "  fi; "
      ++ "done; "
      ++ "jq -s --arg schema \"rsi-lab.neon-closeout-ingest.v1\" --arg scope \"$SCOPE\" --arg target_rev \"$TARGET_REV\" '{schema: $schema, scope: $scope, target_rev: $target_rev, ingested_count: length, bundles: .}' \"$W/logs/01-ingest-items.ndjson\" > \"$W/ingest_summary.json\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 2 (parallel branch `rsi_ledger`): Idempotently record packed wave payloads into hash-chained RSI ledger.
    L.shell 2 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/neon_bootstrap_v1}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "LEDGER=\"${RSI_MNEME_LEDGER:-$EV/mneme_rsi_ledger.jsonl}\"; "
      ++ "mkdir -p \"$(dirname \"$LEDGER\")\"; "
      ++ "for BDIR in \"$W\"/bundles/*; do "
      ++ "  PAY=\"$BDIR/rsi_record_payload.json\"; "
      ++ "  if [ -d \"$BDIR\" ] && [ -f \"$PAY\" ]; then "
      ++ "    WAVE_NAME=$(basename \"$BDIR\"); "
      ++ "    TID=$(jq -r '.target_id // .targetId // empty' \"$PAY\"); "
      ++ "    if [ -z \"$TID\" ]; then "
      ++ "      echo \"E_RSI_RECORD_PAYLOAD_MISSING_TARGET_ID: $PAY\" >&2; "
      ++ "      exit 2; "
      ++ "    fi; "
      ++ "    if [ -f \"$LEDGER\" ] && jq -s -e --arg tid \"$TID\" 'any(.[]; (.targetId // .target_id) == $tid)' \"$LEDGER\" >/dev/null 2>&1; then "
      ++ "      printf 'skip existing target_id=%s (%s)\\n' \"$TID\" \"$WAVE_NAME\" >> \"$W/logs/02-record-skipped.log\"; "
      ++ "    else "
      ++ "      KIND=$(jq -r '.kind // \"wave_closeout\"' \"$PAY\"); "
      ++ "      VERDICT_RAW=$(jq -r '.verdict // \"no-go\"' \"$PAY\"); "
      ++ "      case \"$VERDICT_RAW\" in "
      ++ "        no_go|NO_GO|hold|HOLD) VERDICT=\"no-go\" ;; "
      ++ "        pass|PASS|promote|PROMOTE) VERDICT=\"pass\" ;; "
      ++ "        fail|FAIL|reject|REJECT) VERDICT=\"fail\" ;; "
      ++ "        *) VERDICT=\"$VERDICT_RAW\" ;; "
      ++ "      esac; "
      ++ "      SUMMARY=$(jq -r '.summary // \"Neon bootstrap wave closeout\"' \"$PAY\"); "
      ++ "      set -- rsi record --target-id \"$TID\" --kind \"$KIND\" --verdict \"$VERDICT\" --repo-root \"$ROOT\" --summary \"$SUMMARY\" --ledger \"$LEDGER\" --vault \"$VAULT\" --scope \"$SCOPE\"; "
      ++ "      jq -r 'if (.metrics | type) == \"array\" then .metrics[] elif (.metrics | type) == \"object\" then (.metrics | to_entries[] | (.key + \"=\" + (.value | tostring))) else empty end' \"$PAY\" > \"$W/logs/02-metrics.tmp\"; "
      ++ "      HAS_WAVE_REV_METRIC=0; "
      ++ "      while IFS= read -r M; do "
      ++ "        if [ -n \"$M\" ]; then "
      ++ "          case \"$M\" in wave_freeze_git_rev=*) HAS_WAVE_REV_METRIC=1 ;; esac; "
      ++ "          set -- \"$@\" --metric \"$M\"; "
      ++ "        fi; "
      ++ "      done < \"$W/logs/02-metrics.tmp\"; "
      ++ "      WAVE_REV=\"$(jq -r '.target_rev // empty' \"$PAY\" 2>/dev/null || true)\"; "
      ++ "      if [ -n \"$WAVE_REV\" ] && [ \"$HAS_WAVE_REV_METRIC\" -eq 0 ]; then "
      ++ "        set -- \"$@\" --metric \"wave_freeze_git_rev=$WAVE_REV\"; "
      ++ "      fi; "
      ++ "      jq -r '(.non_claims // .nonClaims // []) | .[]' \"$PAY\" > \"$W/logs/02-nonclaims.tmp\"; "
      ++ "      NC_COUNT=0; "
      ++ "      while IFS= read -r NC; do "
      ++ "        if [ -n \"$NC\" ]; then "
      ++ "          set -- \"$@\" --non-claim \"$NC\"; "
      ++ "          NC_COUNT=$((NC_COUNT + 1)); "
      ++ "        fi; "
      ++ "      done < \"$W/logs/02-nonclaims.tmp\"; "
      ++ "      if [ \"$NC_COUNT\" -eq 0 ]; then "
      ++ "        set -- \"$@\" --non-claim \"aggregate-only wave closeout receipt; no blind external lockbox claim\"; "
      ++ "      fi; "
      ++ "      \"$MNEME\" \"$@\" > \"$W/logs/02-record-${WAVE_NAME}.json\" 2> \"$W/logs/02-record-${WAVE_NAME}.err\"; "
      ++ "    fi; "
      ++ "  fi; "
      ++ "done; "
      ++ "\"$MNEME\" rsi status --ledger \"$LEDGER\" > \"$W/rsi_status.txt\" 2> \"$W/logs/02-rsi-status.err\"; "
      ++ "if ! jq -e '.chainValid == true' \"$W/rsi_status.txt\" >/dev/null 2>&1; then "
      ++ "  echo \"E_RSI_LEDGER_CHAIN_INVALID: hash-chain verification failed for $LEDGER\" >&2; "
      ++ "  exit 2; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 3 (parallel branch `frontier`): Read-only standing Datalog frontier & belief conflict query.
    L.shell 3 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$HOME/.local/share/mneme}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "AT_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ); "
      ++ "\"$MNEME\" lab frontier \"$VAULT\" --scope \"$SCOPE\" > \"$W/lab_frontier.json\" 2> \"$W/logs/03-frontier.err\"; "
      ++ "\"$MNEME\" memory conflicts --scope \"$SCOPE\" --at \"$AT_TS\" \"$VAULT\" > \"$W/conflicts.json\" 2> \"$W/logs/03-conflicts.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 4 (parallel branch `albi_bounds`): Emit ALBI summary and metric bounds over aggregate evidence.
    L.shell 4 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/neon_bootstrap_v1}\"; "
      ++ "RESOLVED_BIN=\"\"; "
      ++ "if [ -s \"$W/rsi_tools_bin.txt\" ]; then "
      ++ "  RESOLVED_BIN=$(cat \"$W/rsi_tools_bin.txt\"); "
      ++ "fi; "
      ++ "if [ -z \"$RESOLVED_BIN\" ] || ! command -v \"$RESOLVED_BIN\" >/dev/null 2>&1 || ! \"$RESOLVED_BIN\" lab-bridge --help >/dev/null 2>&1; then "
      ++ "  RESOLVED_BIN=\"\"; "
      ++ "  for CAND in \"${RSI_TOOLS_BIN:-}\" \"$HOME/.cargo-target/debug/rsi-tools\" \"$HOME/.cargo-target/release/rsi-tools\" \"$(command -v rsi-tools 2>/dev/null || true)\"; do "
      ++ "    if [ -n \"$CAND\" ] && command -v \"$CAND\" >/dev/null 2>&1 && \"$CAND\" lab-bridge --help >/dev/null 2>&1; then "
      ++ "      RESOLVED_BIN=\"$CAND\"; "
      ++ "      break; "
      ++ "    fi; "
      ++ "  done; "
      ++ "fi; "
      ++ "if [ -z \"$RESOLVED_BIN\" ]; then "
      ++ "  echo 'E_RSI_TOOLS_LAB_BRIDGE_MISSING: no rsi-tools binary with lab-bridge subcommand found' >&2; "
      ++ "  exit 1; "
      ++ "fi; "
      ++ "\"$RESOLVED_BIN\" lab-bridge emit-albi-summary --evidence-root \"$EV\" --out \"$W/albi_summary.json\" > \"$W/logs/04-albi.out\" 2> \"$W/logs/04-albi.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 5: Strict 4-way Merge(All) fan-in.
    L.merge_all 5 ["lab_ingest", "rsi_ledger", "frontier", "albi_bounds"],
    # Node 6: Consolidate aggregate receipts into epistemic_closeout_brief.json and print concise summary.
    L.shell_with_env 6 60 [L.env_var "RSI_CLOSEOUT_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_CLOSEOUT_WS_FROM_INIT:?missing RSI_CLOSEOUT_WS_FROM_INIT}\"; "
      ++ "ARCH_F=\"$W/arch_check.json\"; [ -s \"$ARCH_F\" ] || ARCH_F=\"/dev/null\"; "
      ++ "INGEST_F=\"$W/ingest_summary.json\"; [ -s \"$INGEST_F\" ] || INGEST_F=\"/dev/null\"; "
      ++ "ALBI_F=\"$W/albi_summary.json\"; [ -s \"$ALBI_F\" ] || ALBI_F=\"/dev/null\"; "
      ++ "FRONTIER_F=\"$W/lab_frontier.json\"; [ -s \"$FRONTIER_F\" ] || FRONTIER_F=\"/dev/null\"; "
      ++ "CONFLICTS_F=\"$W/conflicts.json\"; [ -s \"$CONFLICTS_F\" ] || CONFLICTS_F=\"/dev/null\"; "
      ++ "if [ -s \"$W/rsi_status.txt\" ] && jq -e . \"$W/rsi_status.txt\" >/dev/null 2>&1; then "
      ++ "  RSI_F=\"$W/rsi_status.txt\"; "
      ++ "elif [ -f \"$W/rsi_status.txt\" ]; then "
      ++ "  jq -Rs '{raw: .}' \"$W/rsi_status.txt\" > \"$W/logs/06-rsi-status.json\"; "
      ++ "  RSI_F=\"$W/logs/06-rsi-status.json\"; "
      ++ "else "
      ++ "  RSI_F=\"/dev/null\"; "
      ++ "fi; "
      ++ "jq -n --arg schema \"rsi-lab.neon-bootstrap-epistemic-closeout.v1\" --slurpfile arch \"$ARCH_F\" --slurpfile ingest \"$INGEST_F\" --slurpfile albi \"$ALBI_F\" --slurpfile frontier \"$FRONTIER_F\" --slurpfile conflicts \"$CONFLICTS_F\" --slurpfile rsi_status \"$RSI_F\" '{schema: $schema, arch_check: ($arch[0] // null), ingest_summary: ($ingest[0] // null), albi_summary: ($albi[0] // null), lab_frontier: ($frontier[0] // null), conflicts: ($conflicts[0] // null), rsi_status: ($rsi_status[0] // null)}' > \"$W/epistemic_closeout_brief.json\"; "
      ++ "jq -c '{schema: .schema, arch_consistent: (.arch_check.consistent // null), ingested_bundles: (.ingest_summary.ingested_count // 0), rsi_generations: (.rsi_status.generations // null), rsi_chain_valid: (.rsi_status.chainValid // null), frontier_blockers: ((.lab_frontier.activeNoGoBlockers // []) | length), conflicts_count: ((.conflicts.conflicts // []) | length), albi_waves: (.albi_summary.total_waves_discovered // (.albi_summary.waves | if type == \"array\" then length else null end) // null)}' \"$W/epistemic_closeout_brief.json\""
    ),
  ],
}
) | L.Workflow
