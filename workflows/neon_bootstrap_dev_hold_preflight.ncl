# Neon-to-Nemotron Fast-Fail `DEV_HOLD` Preflight Gate DAG (`workflows/neon_bootstrap_dev_hold_preflight.ncl`)
#
# Clean-room MIT OR Apache-2.0 typed 8-node Lattice Nickel DAG implementing
# Shift-Left #1: candidate-only `DEV_HOLD` gating BEFORE placebo training or
# single-use `VAL` pool burn.
#
#   - Supports `RSI_BOOTSTRAP_MODE=cpu_smoke` (real local verifiers in <10s)
#     and `RSI_BOOTSTRAP_MODE=spark_gpu` (live 3-Spark vLLM + CUDA verifiers).
#   - Zero hardcoded host paths.
#   - Never evaluates a placebo arm and never touches `VAL_*` or `LOCKBOX_*`.
#   - Routes cleanly via Lattice `Condition` on `/proceed == true`:
#       * `proceed`   -> `record-proceed`   (`PROCEED_TO_PLACEBO_AND_VAL`)
#       * `fast_fail` -> `record-fast-fail` (`FAST_FAIL_NO_LEARNING`)
#
# Topology (8 nodes, 8 edges, strictly acyclic):
#   0. split-dev-pool         : Stratified split of DEV_* (144 train / 16 hold, 4/domain, SHA-sealed)
#   1. eval-b0-dev-hold       : Evaluate parent/B0 arm on DEV_HOLD (vLLM + CUDA lanes)
#   2. eval-cand-dev-hold     : Evaluate candidate arm ONLY on DEV_HOLD (vLLM + CUDA lanes)
#   3. join-dev-hold-evals    : Merge(All) ["b0_done", "cand_done"]
#   4. evaluate-dev-hold-gate : Pure-core gate (net_gain >= 3, hard_domain >= 1, trunc <= 5%)
#   5. dev-hold-gate          : Condition (proceed -> 6 | fast_fail -> 7)
#   6. record-proceed         : Authorize placebo training + VAL evaluation
#   7. record-fast-fail       : Short-circuit cleanly (0 placebo compute, 0 VAL pool burn)

let L = import "./lib/rsi_lattice.ncl" in
let py_init = "PY=\"${RSI_PYTHON:-python3}\"; " in
let ws_init =
  "W=\"${RSI_DEV_HOLD_WS_DIR:-}\"; if [ -z \"$W\" ]; then W=\"${RSI_BOOTSTRAP_WS_DIR:?set RSI_DEV_HOLD_WS_DIR or RSI_BOOTSTRAP_WS_DIR}\"; fi; "
  ++ "mkdir -p \"$W/logs\" \"$W/pools\" \"$W/dev_hold_split\" \"$W/evals\"; "
  ++ "MODE=\"${RSI_BOOTSTRAP_MODE:-spark_gpu}\"; "
  ++ "DEV_POOL_ID=\"${RSI_DEV_POOL_ID:-DEV_W1}\"; "
  ++ "HOLD_PER_DOMAIN=\"${RSI_HOLD_PER_DOMAIN:-4}\"; "
  ++ "SPLIT_SEED=\"${RSI_SPLIT_SEED:-20270101}\"; "
  ++ "PARENT_ARM=\"${RSI_PARENT_ARM:-B0_v58_blend}\"; "
  ++ "CAND_ARM=\"${RSI_CAND_ARM:-B1}\"; "
  ++ "PARENT_EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
  ++ "CAND_EP=\"${RSI_PEER_ENDPOINT:-$PARENT_EP}\"; "
  ++ "ROUTED=\"${RSI_ROUTED_SPECIALISTS:-0}\"; "
  ++ "RSTATE=\"${RSI_ROUTER_STATE:-$W/router_state.json}\"; "
  ++ "MIN_NET_GAIN=\"${RSI_DEV_HOLD_MIN_NET_GAIN:-3}\"; "
  ++ "MIN_HARD_PASSES=\"${RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES:-1}\"; "
  ++ "MAX_TRUNC_RATE=\"${RSI_DEV_HOLD_MAX_TRUNC_RATE:-0.05}\"; "
  ++ "export RSI_BOOTSTRAP_MODE=\"$MODE\"; "
in
(
{
  meta = {
    name = "neon-bootstrap-dev-hold-preflight",
    description = "8-node fast-fail candidate-only DEV_HOLD preflight gate DAG: deterministic stratified DEV_* split (144 train / 16 hold, 4/domain, 0% overlap, SHA-256 sealed), parallel B0 + candidate DEV_HOLD evaluation across vLLM and CUDA lanes, Merge(All) join, pure-core DEV_HOLD gate evaluation, and typed Condition routing to record-proceed or record-fast-fail before burning placebo compute or VAL pools.",
    created = "2027-01-02T01:50:00Z",
    modified = "2027-01-02T01:50:00Z",
  },
  nodes = [
    L.shell_node 0 "split-dev-pool" 0 0 1,
    L.shell_node 1 "eval-b0-dev-hold" 4 1 0,
    L.shell_node 2 "eval-cand-dev-hold" 8 1 2,
    L.merge_node 3 "join-dev-hold-evals" 12 ["b0_done", "cand_done"] 2 1,
    L.shell_node 4 "evaluate-dev-hold-gate" 15 3 1,
    L.condition_node 5 "dev-hold-gate" 19 ["proceed", "fast_fail"] 4 1,
    L.shell_node 6 "record-proceed" 22 5 0,
    L.shell_node 7 "record-fast-fail" 26 5 2,
  ],
  edges = [
    L.edge 1 4,   # 0:split-dev-pool -> 1:eval-b0-dev-hold
    L.edge 1 8,   # 0:split-dev-pool -> 2:eval-cand-dev-hold
    L.edge 5 12,  # 1:eval-b0-dev-hold -> 3:join-dev-hold-evals.b0_done
    L.edge 9 13,  # 2:eval-cand-dev-hold -> 3:join-dev-hold-evals.cand_done
    L.edge 14 15, # 3:join-dev-hold-evals -> 4:evaluate-dev-hold-gate
    L.edge 16 19, # 4:evaluate-dev-hold-gate -> 5:dev-hold-gate
    L.edge 20 22, # 5:dev-hold-gate.proceed -> 6:record-proceed
    L.edge 21 26, # 5:dev-hold-gate.fast_fail -> 7:record-fast-fail
  ],
  configs = [
    # Node 0: Deterministic stratified DEV_* split (144 train / 16 hold, 4/domain, SHA-256 sealed)
    L.shell 0 180 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "SRC_POOL=\"${RSI_DEV_POOL_FILE:-$W/pools/${DEV_POOL_ID}.jsonl}\"; "
      ++ "if [ ! -f \"$SRC_POOL\" ]; then "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" generate-pool --pool \"$DEV_POOL_ID\" --out \"$W/pools\" "
      ++ "    > \"$W/logs/00-gen-dev-pool.out\" 2> \"$W/logs/00-gen-dev-pool.err\"; "
      ++ "fi; "
      ++ "\"$PY\" \"$RSI/dev_hold_gate.py\" split-dev-pool "
      ++ "  --pool-file \"$SRC_POOL\" --out-dir \"$W/dev_hold_split\" "
      ++ "  --hold-per-domain \"$HOLD_PER_DOMAIN\" --seed \"$SPLIT_SEED\" "
      ++ "  > \"$W/logs/00-split-dev-pool.out\" 2> \"$W/logs/00-split-dev-pool.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Parallel Fan-out — Evaluate parent/B0 arm on DEV_HOLD (vLLM + CUDA lanes)
    L.shell 1 1800 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "HFILE=\"$W/dev_hold_split/dev_hold.jsonl\"; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "  --pool-file \"$HFILE\" --ws \"$W\" --arm \"$PARENT_ARM\" "
      ++ "  --endpoint \"$PARENT_EP\" --model \"$PARENT_ARM\" --mode \"$MODE\" "
      ++ "  > \"$W/logs/01-b0-vllm.out\" 2> \"$W/logs/01-b0-vllm.err\"; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" eval-cuda-lane "
      ++ "  --pool-file \"$HFILE\" --ws \"$W\" --arm \"$PARENT_ARM\" "
      ++ "  --endpoint \"$PARENT_EP\" --model \"$PARENT_ARM\" --mode \"$MODE\" "
      ++ "  > \"$W/logs/01-b0-cuda.out\" 2> \"$W/logs/01-b0-cuda.err\"; "
      ++ "printf 'b0_done'"
    ),
    # Node 2: Parallel Fan-out — Evaluate candidate arm ONLY on DEV_HOLD (vLLM + CUDA lanes)
    L.shell 2 1800 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "HFILE=\"$W/dev_hold_split/dev_hold.jsonl\"; "
      ++ "RARGS=\"\"; "
      ++ "if [ \"$ROUTED\" = \"1\" ] && [ -f \"$RSTATE\" ]; then RARGS=\"--router-state $RSTATE --router-role candidate\"; fi; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "  --pool-file \"$HFILE\" --ws \"$W\" --arm \"$CAND_ARM\" "
      ++ "  --endpoint \"$CAND_EP\" --model \"$CAND_ARM\" --mode \"$MODE\" $RARGS "
      ++ "  > \"$W/logs/02-cand-vllm.out\" 2> \"$W/logs/02-cand-vllm.err\"; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" eval-cuda-lane "
      ++ "  --pool-file \"$HFILE\" --ws \"$W\" --arm \"$CAND_ARM\" "
      ++ "  --endpoint \"$CAND_EP\" --model \"$CAND_ARM\" --mode \"$MODE\" $RARGS "
      ++ "  > \"$W/logs/02-cand-cuda.out\" 2> \"$W/logs/02-cand-cuda.err\"; "
      ++ "printf 'cand_done'"
    ),
    # Node 3: Merge(All) fan-in across B0 and candidate DEV_HOLD evaluations
    L.merge_all 3 ["b0_done", "cand_done"],
    # Node 4: Pure-core DEV_HOLD fast-fail gate evaluation (emits JSON with /proceed for Condition)
    L.shell 4 120 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "\"$PY\" \"$RSI/dev_hold_gate.py\" evaluate-gate "
      ++ "  --pool-id \"${DEV_POOL_ID}_HOLD\" "
      ++ "  --split-manifest \"$W/dev_hold_split/dev_hold_split_manifest.json\" "
      ++ "  --b0-receipt \"$W/evals/${PARENT_ARM}_vllm_lane.json\" "
      ++ "  --b0-receipt \"$W/evals/${PARENT_ARM}_cuda_lane.json\" "
      ++ "  --cand-receipt \"$W/evals/${CAND_ARM}_vllm_lane.json\" "
      ++ "  --cand-receipt \"$W/evals/${CAND_ARM}_cuda_lane.json\" "
      ++ "  --min-net-gain \"$MIN_NET_GAIN\" "
      ++ "  --min-hard-domain-passes \"$MIN_HARD_PASSES\" "
      ++ "  --max-trunc-rate \"$MAX_TRUNC_RATE\" "
      ++ "  --out \"$W/dev_hold_gate_receipt.json\" "
      ++ "  > \"$W/logs/04-gate.out\" 2> \"$W/logs/04-gate.err\"; "
      ++ "cat \"$W/logs/04-gate.out\""
    ),
    # Node 5: Fail-closed Condition routing on /proceed == true
    L.condition 5 (L.json_eq_bool_branches "/proceed" "proceed" "fast_fail"),
    # Node 6: Proceed branch — authorize placebo training and VAL evaluation
    L.shell 6 60 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "\"$PY\" - \"$W/dev_hold_gate_receipt.json\" \"$W/dev_hold_split/dev_hold_split_manifest.json\" \"$PARENT_ARM\" \"$CAND_ARM\" \"$W/dev_hold_preflight_verdict.json\" <<'EOF_PROCEED'\n"
      ++ "import json, pathlib, sys\n"
      ++ "gate_p, split_p, parent_arm, cand_arm, out_p = sys.argv[1:]\n"
      ++ "gate = json.loads(pathlib.Path(gate_p).read_text(encoding='utf-8'))\n"
      ++ "split_m = json.loads(pathlib.Path(split_p).read_text(encoding='utf-8'))\n"
      ++ "if gate.get('decision') != 'PROCEED_TO_PLACEBO_AND_VAL' or gate.get('proceed') is not True:\n"
      ++ "    raise SystemExit(f'E_PREFLIGHT_BRANCH_MISMATCH: expected PROCEED, got {gate}')\n"
      ++ "verdict = {\n"
      ++ "    'schema': 'rsi-lab.dev-hold.preflight-verdict.v1',\n"
      ++ "    'branch': 'proceed',\n"
      ++ "    'decision': 'PROCEED_TO_PLACEBO_AND_VAL',\n"
      ++ "    'proceed': True,\n"
      ++ "    'placebo_and_val_authorized': True,\n"
      ++ "    'val_pool_burned': False,\n"
      ++ "    'parent_arm': parent_arm,\n"
      ++ "    'candidate_arm': cand_arm,\n"
      ++ "    'pool_id': gate['pool_id'],\n"
      ++ "    'net_gain': gate['net_gain'],\n"
      ++ "    'hard_domain_cand_passed': gate['hard_domain_cand_passed'],\n"
      ++ "    'cand_trunc_rate': gate['cand_trunc_rate'],\n"
      ++ "    'split_manifest_sha256': split_m['manifest_sha256'],\n"
      ++ "    'gate_receipt_sha256': gate['receipt_sha256'],\n"
      ++ "}\n"
      ++ "txt = json.dumps(verdict, indent=2, sort_keys=True) + '\\n'\n"
      ++ "pathlib.Path(out_p).write_text(txt, encoding='utf-8')\n"
      ++ "print(txt)\n"
      ++ "EOF_PROCEED\n"
    ),
    # Node 7: Fast-fail branch — halt cleanly before placebo compute or VAL pool burn
    L.shell 7 60 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "\"$PY\" - \"$W/dev_hold_gate_receipt.json\" \"$W/dev_hold_split/dev_hold_split_manifest.json\" \"$PARENT_ARM\" \"$CAND_ARM\" \"$W/dev_hold_preflight_verdict.json\" <<'EOF_FASTFAIL'\n"
      ++ "import json, pathlib, sys\n"
      ++ "gate_p, split_p, parent_arm, cand_arm, out_p = sys.argv[1:]\n"
      ++ "gate = json.loads(pathlib.Path(gate_p).read_text(encoding='utf-8'))\n"
      ++ "split_m = json.loads(pathlib.Path(split_p).read_text(encoding='utf-8'))\n"
      ++ "if gate.get('decision') != 'FAST_FAIL_NO_LEARNING' or gate.get('proceed') is not False:\n"
      ++ "    raise SystemExit(f'E_PREFLIGHT_BRANCH_MISMATCH: expected FAST_FAIL, got {gate}')\n"
      ++ "verdict = {\n"
      ++ "    'schema': 'rsi-lab.dev-hold.preflight-verdict.v1',\n"
      ++ "    'branch': 'fast_fail',\n"
      ++ "    'decision': 'FAST_FAIL_NO_LEARNING',\n"
      ++ "    'proceed': False,\n"
      ++ "    'placebo_and_val_authorized': False,\n"
      ++ "    'val_pool_burned': False,\n"
      ++ "    'parent_arm': parent_arm,\n"
      ++ "    'candidate_arm': cand_arm,\n"
      ++ "    'pool_id': gate['pool_id'],\n"
      ++ "    'failure_reasons': gate.get('failure_reasons', []),\n"
      ++ "    'net_gain': gate['net_gain'],\n"
      ++ "    'hard_domain_cand_passed': gate['hard_domain_cand_passed'],\n"
      ++ "    'cand_trunc_rate': gate['cand_trunc_rate'],\n"
      ++ "    'split_manifest_sha256': split_m['manifest_sha256'],\n"
      ++ "    'gate_receipt_sha256': gate['receipt_sha256'],\n"
      ++ "}\n"
      ++ "txt = json.dumps(verdict, indent=2, sort_keys=True) + '\\n'\n"
      ++ "pathlib.Path(out_p).write_text(txt, encoding='utf-8')\n"
      ++ "print(txt)\n"
      ++ "EOF_FASTFAIL\n"
    ),
  ],
}
) | L.Workflow
