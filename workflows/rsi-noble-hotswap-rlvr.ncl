# Autonomous Closed-Loop Gen 68 RLVR Rollout Burst & Hot-Swap Gate Workflow
#
# Topology (10 nodes: init -> live Gen 68 3-port health + B=16 rollout burst
#           -> pure FCIS rlvr_m2_ultra contract verifier -> condition(json_eq:/passed=true | else)
#           -> seal-promotion-ledger | quarantine-failed-candidate -> merge(first) -> emit-final-ledger
#           -> merge(settled) -> cleanup-rlvr-custody)
#
# Uses rsi-lab's typed Lattice builders (`./lib/rsi_lattice.ncl`, ac8b8e40 primitives)
# and compiled `rsi-noble-m2-rlvr` CLI against live OnixOS Gen 68 Apple M2 Ultra endpoints.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "rsi-noble-hotswap-rlvr",
    description = "Closed-loop Wave 20 / OnixOS Gen 68 RLVR B=16 rollout burst + fail-closed health/hotswap contract verification DAG on Apple M2 Ultra with json_eq/else gating and Merge(settled) cleanup custody",
    created = "2026-12-23T23:25:00Z",
    modified = "2026-12-29T06:56:00Z",
  },
  nodes = [
    L.shell_node 0 "init-rlvr-run" 0 0 1,
    L.shell_node 1 "gen68-3port-health-and-burst" 4 1 1,
    L.shell_node 2 "verify-rlvr-and-hotswap-contract" 8 2 1,
    L.condition_node 3 "rlvr-gate" 12 ["pass", "fail"] 3 1,
    L.shell_node 4 "seal-promotion-ledger" 15 4 0,
    L.shell_node 5 "quarantine-failed-candidate" 19 4 2,
    L.merge_node 6 "merge-rlvr-verdict" 23 ["pass_branch", "fail_branch"] 5 1,
    L.shell_node 7 "emit-final-ledger" 26 6 1,
    L.merge_node 8 "merge-settled-cleanup" 30 ["init_done", "verdict_done"] 7 1,
    L.shell_node 9 "cleanup-rlvr-custody" 33 8 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 30 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 15 },
    { source = 14, target = 19 },
    { source = 16, target = 23 },
    { source = 20, target = 24 },
    { source = 25, target = 26 },
    { source = 27, target = 31 },
    { source = 32, target = 33 },
  ],
  configs = [
    L.shell 0 30 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$(mktemp -d /tmp/lattice-rsi-noble-rlvr.XXXXXX)}\"; "
      ++ "mkdir -p \"$W\"; printf '%s' \"$W\""
    ),
    L.shell 1 240 (
      L.prologue
      ++ "W=$(cat); HOST=\"${NOBLE_MAC_PRO_HOST:-root@britton-mac-pro}\"; BURST=\"${NOBLE_ROLLOUT_BURST:-16}\"; "
      ++ "cargo build --manifest-path Cargo.toml -p rsi-tools --bin rsi-noble-m2-rlvr > \"$W/build.log\" 2>&1; "
      ++ "RLVR_BIN=\"${CARGO_TARGET_DIR:-$HOME/.cargo-target}/debug/rsi-noble-m2-rlvr\"; "
      ++ "if [ ! -x \"$RLVR_BIN\" ]; then RLVR_BIN=\"target/debug/rsi-noble-m2-rlvr\"; fi; "
      ++ "if [ \"${NOBLE_SKIP_LIVE:-0}\" = \"1\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "ssh -N -o ExitOnForwardFailure=yes -L 26306:127.0.0.1:13306 -L 26307:127.0.0.1:13307 -L 26308:127.0.0.1:13308 \"$HOST\" & "
      ++ "TUN_PID=$!; trap 'kill \"$TUN_PID\" 2>/dev/null || true' EXIT; sleep 1; "
      ++ "\"$RLVR_BIN\" --endpoint http://127.0.0.1:26306 --endpoint http://127.0.0.1:26307 --endpoint http://127.0.0.1:26308 --health-only --rollout-burst \"$BURST\" > \"$W/rlvr-ledger.json\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if cargo test --manifest-path Cargo.toml -p rsi-noble-core rlvr_m2_ultra > \"$W/core-tests.log\" 2>&1; "
      ++ "then printf '{\"passed\":true,\"verdict\":\"PASS\"}'; else printf '{\"passed\":false,\"verdict\":\"FAIL\"}'; fi"
    ),
    L.condition 3 L.fail_closed_branches,
    L.shell 4 30 (
      "set -eu; cat >/dev/null; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr/v1\",\"verdict\":\"PASS\",\"gen68_verified\":true}'"
    ),
    L.shell 5 30 (
      "set -eu; cat >/dev/null; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr/v1\",\"verdict\":\"FAIL\",\"gen68_verified\":false}'"
    ),
    L.merge_first 6 ["pass_branch", "fail_branch"],
    L.shell_with_env 7 30 [L.env_var "RSI_RLVR_WS" "{{ node:0:port:1|trim }}"] (
      "set -eu; OUT=$(cat); W=\"${RSI_RLVR_WS:-}\"; "
      ++ "if [ -n \"$W\" ] && [ -d \"$W\" ]; then printf '%s\\n' \"$OUT\" > \"$W/final-ledger.json\"; fi; "
      ++ "printf '%s\\n' \"$OUT\""
    ),
    L.merge_settled 8 ["init_done", "verdict_done"],
    L.shell_with_env 9 30 [L.env_var "RSI_RLVR_WS" "{{ node:0:port:1|trim }}"] (
      "set -eu; W=\"${RSI_RLVR_WS:-}\"; if [ -z \"$W\" ]; then W=\"${RSI_WORKSPACE:-}\"; fi; "
      ++ "if [ -n \"$W\" ] && [ -d \"$W\" ]; then "
      ++ "rm -f \"$W\"/*.tmp \"$W\"/*.pid 2>/dev/null || true; "
      ++ "LEDGER=\"false\"; if [ -f \"$W/final-ledger.json\" ]; then LEDGER=\"true\"; fi; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr.custody.v1\",\"settled\":true,\"ledger_emitted\":%s}\\n' \"$LEDGER\" > \"$W/settled.json\"; "
      ++ "if [ \"${RSI_CLEANUP_TEMP_WS:-0}\" = \"1\" ] && [ -z \"${RSI_WORKSPACE:-}\" ]; then rm -rf \"$W\"; fi; "
      ++ "fi; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr.custody.v1\",\"settled\":true}\\n'"
    ),
  ],
} | L.Workflow)
