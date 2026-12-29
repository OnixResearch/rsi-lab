# rsi-lab Fleet Self-Improvement DAG (adapted from campaign@ec91151 fleet-self-improve.ncl)
#
# Uses Lattice ac8b8e40 primitives via `./lib/rsi_lattice.ncl`:
#   - Typed `json_eq:` + `else` fail-closed condition routing
#   - Parallel multi-oracle verification joined via `Merge("all")`:
#       1. `cairn validate --mneme-check` (contract + architecture.mneme verification)
#       2. `cargo-octet guard` (pure-syn safety lint guard)
#       3. `unittest` (Python workflow & Meta-RSI verification suite)
#   - Unconditional `Merge("settled")` cleanup custody even on upstream failure
#
# Topology (17 nodes):
#   0:init-and-observe -> 1:propose-target -> 2:target-gate [json_eq:/status="proposed" | else]
#        |--(idle)-----> 3:halt-idle --------------------------------------------+
#        |--(proposed)-> 4:isolated-worker                                       |
#                          |---> 5:cairn-mneme-gate  --\                         |
#                          |---> 6:octet-guard-gate   ---> 8:merge-oracles [all] |
#                          |---> 7:unittest-gate     --/                         |
#                                                           |                    |
#                                                           v                    |
#                                                    9:aggregate-verdict         |
#                                                           |                    |
#                                                           v                    |
#                                                    10:verdict-gate [json_eq:/passed=true | else]
#                                                      |--(pass)-> 11:ratify-and-ratchet --\
#                                                      |--(fail)-> 12:record-no-go-blocker -> 13:join-verdict [first]
#                                                                                               |
#                                                                                               v
#                                                                                       14:join-outcome [first]
#                                                                                               |
#   0:init-and-observe -----------------------------------------------------------------> 15:merge-settled-cleanup [settled]
#                                                                                               |
#                                                                                               v
#                                                                                       16:cleanup-custody

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "fleet-self-improve-rsi",
    description = "rsi-lab autonomous Mneme-backed closed-loop self-improvement DAG adapted from campaign@ec91151: Mneme architecture/vault observation, isolated worker execution, parallel cairn validate --mneme-check + cargo-octet guard + unittest gates joined via Merge(all), fail-closed json_eq/else ratification or no-go recording, and unconditional Merge(settled) cleanup custody.",
    created = "2026-12-29T06:56:00Z",
    modified = "2026-12-29T06:56:00Z",
  },
  nodes = [
    L.shell_node 0 "init-and-observe" 0 0 1,
    L.shell_node 1 "propose-target" 4 1 1,
    L.condition_node 2 "target-gate" 8 ["proposed", "idle"] 2 1,
    L.shell_node 3 "halt-idle" 11 3 3,
    L.shell_node 4 "isolated-worker" 15 3 1,
    L.shell_node 5 "cairn-mneme-gate" 19 4 0,
    L.shell_node 6 "octet-guard-gate" 23 4 1,
    L.shell_node 7 "unittest-gate" 27 4 2,
    L.merge_node 8 "merge-oracles" 31 ["cairn_mneme", "octet_guard", "unittest"] 5 1,
    L.shell_node 9 "aggregate-verdict" 35 6 1,
    L.condition_node 10 "verdict-gate" 39 ["pass", "fail"] 7 1,
    L.shell_node 11 "ratify-and-ratchet" 42 8 0,
    L.shell_node 12 "record-no-go-blocker" 46 8 2,
    L.merge_node 13 "join-verdict" 50 ["ratify_branch", "nogo_branch"] 9 1,
    L.merge_node 14 "join-outcome" 53 ["work_branch", "idle_branch"] 10 1,
    L.merge_node 15 "merge-settled-cleanup" 56 ["init_done", "outcome_done"] 11 1,
    L.shell_node 16 "cleanup-custody" 59 12 1,
  ],
  edges = [
    L.edge 1 4,
    L.edge 1 56,
    L.edge 5 8,
    L.edge 9 15,
    L.edge 10 11,
    L.edge 16 19,
    L.edge 16 23,
    L.edge 16 27,
    L.edge 20 31,
    L.edge 24 32,
    L.edge 28 33,
    L.edge 34 35,
    L.edge 36 39,
    L.edge 40 42,
    L.edge 41 46,
    L.edge 43 50,
    L.edge 47 51,
    L.edge 52 53,
    L.edge 12 54,
    L.edge 55 57,
    L.edge 58 59,
  ],
  configs = [
    # Node 0: Initialize workspace and run Mneme architecture + vault observation.
    L.shell 0 180 (
      L.prologue
      ++ "W=\"${RSI_FLEET_WS:-$(mktemp -d /tmp/lattice-fleet-si-rsi.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$ROOT/.runtime/mneme-vault}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "ARCH_OK=\"skipped\"; "
      ++ "if [ -f \"$ROOT/docs/architecture.mneme\" ] && command -v \"$MNEME\" >/dev/null 2>&1; then "
      ++ "  \"$MNEME\" check \"$ROOT/docs/architecture.mneme\" --strict --json > \"$W/logs/00-arch-check.json\" 2> \"$W/logs/00-arch-check.err\"; "
      ++ "  ARCH_OK=\"pass\"; "
      ++ "fi; "
      ++ "VAULT_NOTES=$(find \"$ROOT/docs/vault\" -maxdepth 1 -name '*.adoc' 2>/dev/null | wc -l | tr -d ' '); "
      ++ "INDEX_OK=\"skipped\"; "
      ++ "if [ -d \"$VAULT\" ] && command -v \"$MNEME\" >/dev/null 2>&1; then "
      ++ "  \"$MNEME\" code index --workspace \"$VAULT\" --scope \"$SCOPE\" --root \"$ROOT\" --json > \"$W/logs/00-code-index.json\" 2> \"$W/logs/00-code-index.err\"; "
      ++ "  INDEX_OK=\"pass\"; "
      ++ "fi; "
      ++ "printf '{\"schema\":\"rsi-lab.fleet-self-improve.observe.v1\",\"repo\":\"rsi-lab\",\"arch_check\":\"%s\",\"vault_notes\":%s,\"code_index\":\"%s\"}\\n' \"$ARCH_OK\" \"$VAULT_NOTES\" \"$INDEX_OK\" > \"$W/observe.json\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Query Mneme epistemic frontier or custom proposal hook.
    L.shell 1 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "VAULT=\"${RSI_MNEME_VAULT_DIR:-$ROOT/.runtime/mneme-vault}\"; "
      ++ "SCOPE=\"${RSI_MNEME_SCOPE:-project:rsi-lab}\"; "
      ++ "if [ -n \"${RSI_FLEET_PROPOSE_CMD:-}\" ]; then "
      ++ "  OUT=$(sh -eu -c \"$RSI_FLEET_PROPOSE_CMD\" 2> \"$W/logs/01-propose.err\"); "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/proposal.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "elif [ -d \"$VAULT\" ] && command -v \"$MNEME\" >/dev/null 2>&1; then "
      ++ "  FRONTIER=$(\"$MNEME\" lab frontier --workspace \"$VAULT\" --scope \"$SCOPE\" --json 2> \"$W/logs/01-propose.err\" || printf '{}'); "
      ++ "  OUT=$(printf '{\"status\":\"proposed\",\"repo\":\"rsi-lab\",\"scope\":\"%s\",\"frontier\":%s}' \"$SCOPE\" \"$FRONTIER\"); "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/proposal.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "elif [ \"${RSI_FLEET_DRY_RUN_PROPOSE:-0}\" = \"1\" ]; then "
      ++ "  OUT='{\"status\":\"proposed\",\"repo\":\"rsi-lab\",\"mode\":\"dry_run\"}'; "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/proposal.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "else "
      ++ "  OUT='{\"status\":\"idle\",\"repo\":\"rsi-lab\",\"reason\":\"no_local_mneme_vault_or_propose_cmd\"}'; "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/proposal.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "fi"
    ),
    # Node 2: Fail-closed target gate using Lattice ac8b8e40 json_eq + else.
    L.condition 2 (L.json_eq_str_branches "/status" "proposed" "proposed" "idle"),
    # Node 3: Idle termination branch.
    L.shell_with_env 3 60 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "PROPOSAL=$(cat); W=\"${RSI_FLEET_WS_FROM_INIT:?missing RSI_FLEET_WS_FROM_INIT}\"; "
      ++ "OUT='{\"schema\":\"rsi-lab.fleet-self-improve.verdict.v1\",\"decision\":\"halt_idle\",\"accepted\":false,\"reason\":\"no_unblocked_targets\"}'; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/verdict.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 4: Isolated worker execution (CoW worktree hook or dry-run).
    L.shell_with_env 4 600 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "TARGET=$(cat); W=\"${RSI_FLEET_WS_FROM_INIT:?missing RSI_FLEET_WS_FROM_INIT}\"; "
      ++ "if [ -n \"${RSI_FLEET_WORKER_CMD:-}\" ]; then "
      ++ "  printf '%s' \"$TARGET\" | sh -eu -c \"$RSI_FLEET_WORKER_CMD\" > \"$W/logs/04-worker.out\" 2> \"$W/logs/04-worker.err\"; "
      ++ "  printf '{\"worker_mode\":\"live\",\"epistemic_layer\":\"proposed\",\"grants_acceptance\":false}\\n' > \"$W/worker.json\"; "
      ++ "else "
      ++ "  printf '{\"worker_mode\":\"dry-run\",\"epistemic_layer\":\"proposed\",\"grants_acceptance\":false}\\n' > \"$W/worker.json\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 5 (Parallel Oracle 1): cairn validate --mneme-check gate.
    L.shell 5 180 (
      L.prologue
      ++ "W=$(cat); ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; CAIRN=\"${FLEET_CAIRN_BIN:-cairn}\"; "
      ++ "if [ -d \"$ROOT/.cairn\" ] && command -v \"$CAIRN\" >/dev/null 2>&1; then "
      ++ "  if \"$CAIRN\" validate --root \"$ROOT\" --mneme-check --strict > \"$W/logs/05-cairn.out\" 2> \"$W/logs/05-cairn.err\"; then "
      ++ "    OUT='{\"oracle\":\"cairn_mneme\",\"passed\":true,\"mode\":\"cairn_validate_mneme_check\"}'; "
      ++ "  else "
      ++ "    OUT='{\"oracle\":\"cairn_mneme\",\"passed\":false,\"mode\":\"cairn_validate_mneme_check\"}'; "
      ++ "  fi; "
      ++ "elif [ \"${RSI_REQUIRE_CAIRN_INIT:-0}\" = \"1\" ]; then "
      ++ "  OUT='{\"oracle\":\"cairn_mneme\",\"passed\":false,\"mode\":\"missing_cairn_dir\"}'; "
      ++ "else "
      ++ "  OUT='{\"oracle\":\"cairn_mneme\",\"passed\":true,\"mode\":\"skipped_no_cairn_dir\"}'; "
      ++ "fi; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/oracle_cairn.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 6 (Parallel Oracle 2): cargo-octet guard gate.
    L.shell 6 240 (
      L.prologue
      ++ "W=$(cat); ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; OCTET=\"${FLEET_OCTET_BIN:-cargo-octet}\"; "
      ++ "if command -v \"$OCTET\" >/dev/null 2>&1; then "
      ++ "  if \"$OCTET\" guard \"$ROOT\" --fail-on-errors --output-format json > \"$W/logs/06-octet.json\" 2> \"$W/logs/06-octet.err\"; then "
      ++ "    OUT='{\"oracle\":\"octet_guard\",\"passed\":true}'; "
      ++ "  else "
      ++ "    OUT='{\"oracle\":\"octet_guard\",\"passed\":false}'; "
      ++ "  fi; "
      ++ "else "
      ++ "  OUT='{\"oracle\":\"octet_guard\",\"passed\":false,\"reason\":\"missing_cargo_octet\"}'; "
      ++ "fi; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/oracle_octet.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 7 (Parallel Oracle 3): unittest verification gate.
    L.shell 7 600 (
      L.prologue
      ++ "W=$(cat); PY=\"${RSI_PYTHON_BIN:-python3}\"; "
      ++ "if [ -n \"${RSI_FLEET_VERIFY_CMD:-}\" ]; then "
      ++ "  if sh -eu -c \"$RSI_FLEET_VERIFY_CMD\" > \"$W/logs/07-unittest.out\" 2> \"$W/logs/07-unittest.err\"; then "
      ++ "    OUT='{\"oracle\":\"unittest\",\"passed\":true,\"mode\":\"custom_verify_cmd\"}'; "
      ++ "  else "
      ++ "    OUT='{\"oracle\":\"unittest\",\"passed\":false,\"mode\":\"custom_verify_cmd\"}'; "
      ++ "  fi; "
      ++ "elif \"$PY\" -m unittest -v tests/test_lattice_stack_workflows.py tests/test_open_ended_meta_rsi.py > \"$W/logs/07-unittest.out\" 2> \"$W/logs/07-unittest.err\"; then "
      ++ "  OUT='{\"oracle\":\"unittest\",\"passed\":true,\"mode\":\"default_unittest\"}'; "
      ++ "else "
      ++ "  OUT='{\"oracle\":\"unittest\",\"passed\":false,\"mode\":\"default_unittest\"}'; "
      ++ "fi; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/oracle_unittest.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 8: Join all 3 parallel verification oracles via Merge("all").
    L.merge_all 8 ["cairn_mneme", "octet_guard", "unittest"],
    # Node 9: Deterministic JSON aggregation across all 3 oracle receipts.
    L.shell_with_env 9 60 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${RSI_FLEET_WS_FROM_INIT:?missing RSI_FLEET_WS_FROM_INIT}\"; "
      ++ "PY=\"${RSI_PYTHON_BIN:-python3}\"; "
      ++ "\"$PY\" -c 'import json,pathlib,sys; w=pathlib.Path(sys.argv[1]); names=(\"oracle_cairn.json\",\"oracle_octet.json\",\"oracle_unittest.json\"); recs={}; ok=True\nfor n in names:\n p=w/n\n if not p.is_file(): recs[n]={\"passed\":False,\"missing\":True}; ok=False\n else:\n  d=json.loads(p.read_text(encoding=\"utf-8\")); recs[n]=d; ok=ok and (d.get(\"passed\") is True)\nout={\"schema\":\"rsi-lab.fleet-self-improve.aggregate.v1\",\"passed\":ok,\"oracles\":recs}\n(w/\"aggregate_verdict.json\").write_text(json.dumps(out,sort_keys=True)+\"\\n\",encoding=\"utf-8\")\nprint(json.dumps(out,separators=(\",\",\":\")),end=\"\")' \"$W\""
    ),
    # Node 10: Fail-closed verdict gate (`json_eq:/passed=true` + `else`).
    L.condition 10 L.fail_closed_branches,
    # Node 11: Ratify and optionally run `rsi-tools ratchet check --quick`.
    L.shell_with_env 11 120 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${RSI_FLEET_WS_FROM_INIT:?missing RSI_FLEET_WS_FROM_INIT}\"; "
      ++ "RATCHET_STATUS=\"skipped\"; "
      ++ "if [ \"${RSI_RUN_RATCHET_CHECK:-0}\" = \"1\" ] && command -v \"${RSI_TOOLS_BIN:-rsi-tools}\" >/dev/null 2>&1; then "
      ++ "  \"${RSI_TOOLS_BIN:-rsi-tools}\" ratchet check --quick > \"$W/logs/11-ratchet.out\" 2> \"$W/logs/11-ratchet.err\"; "
      ++ "  RATCHET_STATUS=\"pass\"; "
      ++ "fi; "
      ++ "OUT=$(printf '{\"schema\":\"rsi-lab.fleet-self-improve.verdict.v1\",\"decision\":\"ratify_and_ratchet\",\"passed\":true,\"accepted\":false,\"ratchet_check\":\"%s\",\"authority\":\"requires-independent-review-or-merge-train\"}' \"$RATCHET_STATUS\"); "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/verdict.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 12: Record fail-closed no-go blocker pinned to HEAD rev.
    L.shell_with_env 12 60 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${RSI_FLEET_WS_FROM_INIT:?missing RSI_FLEET_WS_FROM_INIT}\"; "
      ++ "REV=$(git rev-parse --short HEAD 2>/dev/null || printf 'unknown'); "
      ++ "OUT=$(printf '{\"schema\":\"rsi-lab.fleet-self-improve.verdict.v1\",\"decision\":\"record_no_go_blocker\",\"passed\":false,\"accepted\":false,\"head_rev\":\"%s\",\"action\":\"record_defeated_no_go_receipt\"}' \"$REV\"); "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/verdict.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 13: Rejoin pass/fail verdict branches.
    L.merge_first 13 ["ratify_branch", "nogo_branch"],
    # Node 14: Rejoin active work and idle branches.
    L.merge_first 14 ["work_branch", "idle_branch"],
    # Node 15: Unconditional Merge("settled") custody join (fires even on upstream failure).
    L.merge_settled 15 ["init_done", "outcome_done"],
    # Node 16: Custody settlement & scratch cleanup.
    L.shell_with_env 16 60 [L.env_var "RSI_FLEET_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_FLEET_WS_FROM_INIT:-}\"; if [ -z \"$W\" ]; then W=\"${RSI_FLEET_WS:-}\"; fi; "
      ++ "if [ -n \"$W\" ] && [ -d \"$W\" ]; then "
      ++ "  rm -f \"$W\"/*.tmp \"$W\"/*.lock 2>/dev/null || true; "
      ++ "  HAS_VERDICT=\"false\"; if [ -f \"$W/verdict.json\" ]; then HAS_VERDICT=\"true\"; fi; "
      ++ "  printf '{\"schema\":\"rsi-lab.fleet-self-improve.custody.v1\",\"settled\":true,\"verdict_present\":%s}\\n' \"$HAS_VERDICT\" > \"$W/custody_settled.json\"; "
      ++ "  if [ \"${RSI_CLEANUP_TEMP_WS:-0}\" = \"1\" ] && [ -z \"${RSI_FLEET_WS:-}\" ]; then rm -rf \"$W\"; fi; "
      ++ "fi; "
      ++ "printf '{\"schema\":\"rsi-lab.fleet-self-improve.custody.v1\",\"settled\":true}\\n'"
    ),
  ],
}
) | L.Workflow
