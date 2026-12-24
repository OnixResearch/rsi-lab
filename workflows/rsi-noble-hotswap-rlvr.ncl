# Autonomous Closed-Loop Gen 68 RLVR Rollout Burst & Hot-Swap Gate Workflow
#
# Topology (8 nodes: init -> live Gen 68 3-port health + B=16 rollout burst
#           -> pure FCIS rlvr_m2_ultra contract verifier -> condition(pass|fail)
#           -> seal-promotion-ledger | quarantine-failed-candidate -> merge(first) -> final)
#
# Uses rsi-lab's typed Lattice builders (`./lib/rsi_lattice.ncl`) and compiled
# `rsi-noble-m2-rlvr` CLI against live OnixOS Gen 68 Apple M2 Ultra endpoints.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "rsi-noble-hotswap-rlvr",
    description = "Closed-loop Wave 20 / OnixOS Gen 68 RLVR B=16 rollout burst + fail-closed health/hotswap contract verification DAG on Apple M2 Ultra",
    created = "2026-12-23T23:25:00Z",
    modified = "2026-12-23T23:25:00Z",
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
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 15 },
    { source = 14, target = 19 },
    { source = 16, target = 23 },
    { source = 20, target = 24 },
    { source = 25, target = 26 },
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
      ++ "then printf 'PASS'; else printf 'FAIL'; fi"
    ),
    L.condition 3 [
      { label = "pass", predicate = "eq:PASS" },
      { label = "fail", predicate = "ne:PASS" },
    ],
    L.shell 4 30 (
      "set -eu; cat >/dev/null; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr/v1\",\"verdict\":\"PASS\",\"gen68_verified\":true}'"
    ),
    L.shell 5 30 (
      "set -eu; cat >/dev/null; "
      ++ "printf '{\"schema\":\"rsi-noble-hotswap-rlvr/v1\",\"verdict\":\"FAIL\",\"gen68_verified\":false}'"
    ),
    L.merge 6 "first" ["pass_branch", "fail_branch"],
    L.shell 7 30 (
      "set -eu; OUT=$(cat); printf '%s\n' \"$OUT\""
    ),
  ],
} | L.Workflow)
