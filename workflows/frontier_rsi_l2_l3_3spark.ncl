# FrontierRSI-Aligned Closed-Loop L2/L3 3-Spark RSI DAG (`workflows/frontier_rsi_l2_l3_3spark.ncl`)
#
# Clean-room MIT OR Apache-2.0 Lattice Nickel DAG orchestrating all four closed-loop
# compounding L2/L3 tracks (`G0 -> G1 -> G2`) + official external benchmark adapter across
# the 3-Spark DGX GB10 fleet under `regime = "sleep_consolidation"` (default-off
# `RSI_FRONTIER_L2L3=1`, `0.0` existing-campaign alpha spent, production bundle untouched):
#
#   0. inspect-fleet-fit            : Assess 3x DGX Spark GB10 hardware fit & initialize workspace logs
#   1. preflight-seal               : Enforce RSI_FRONTIER_L2L3=1 & seal 5 governance files (JSON stdout)
#   2. preflight-gate               : Condition (`json_eq:/passed=true` -> `pass` | `else` -> `fail`)
#   3. track-l2-optimizer           : Track 1 — L2 optimizer/objective evolution (candidate, frozen_g0, placebo)
#   4. track-l2-posttrain-data      : Track 2 — L2 post-training data synthesis (candidate, frozen_g0, placebo)
#   5. track-l3-serving-routing     : Track 3 — L3 serving & multi-slot routing (candidate, frozen_g0, placebo)
#   6. track-l3-gpu-noble-kernels   : Track 4 — L3 GPU & Noble NSSA kernels (candidate, frozen_g0, placebo)
#   7. benchmark-official-adapter   : Clean-room external benchmark harness adapter (`--dry-run` or external dir)
#   8. join-tracks                  : Merge(All) fan-in across all 5 parallel arms
#   9. aggregate-and-gate           : Calibrated 0-150 scoring, causal paired gate & anti-hack audit (JSON stdout)
#  10. promotion-gate               : Condition (`json_eq:/promote=true` -> `promote` | `else` -> `hold`)
#  11. record-generation-advance    : Atomically persist ADVANCE decision & freeze promoted generation artifacts
#  12. record-generation-hold       : Atomically persist HOLD decision receipt
#  13. settled-custody              : Merge(Settled) unconditional custody join across all terminal paths
#  14. verify-immutability-and-restore : Verify immutable hash seal & restore fleet custody unconditionally
#
# Execution modes (`RSI_FRONTIER_MODE`): `cpu_smoke` (default isolated CPU sandbox) or `spark_gpu`
# (live 3-Spark DGX GB10 backends). Nodes 3-6 preserve & export live 3-Spark environment variables
# when set: `RSI_PARENT_ENDPOINT`, `RSI_PEER_ENDPOINT`, `RSI_FORK_HOST`, `RSI_SSH_PROXY_JUMP`,
# `RSI_VLLM_IMAGE`, `RSI_NOBLE_NSSA_BIN`, and `RSI_FRONTIER_GPU_TIMEOUT_SECS`.

let L = import "./lib/rsi_lattice.ncl" in
let py_init = "PY=\"${RSI_PYTHON:-python3}\"; " in
let cmd_run_track = fun track_name log_stem =>
  L.prologue
  ++ py_init
  ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
  ++ "mkdir -p \"$W/logs\"; "
  ++ "MODE=\"${RSI_FRONTIER_MODE:-cpu_smoke}\"; "
  ++ "GEN=\"${RSI_FRONTIER_GEN:-G1}\"; "
  ++ "CTRL=\"${RSI_FRONTIER_CONTROL:-none}\"; "
  ++ "if [ -n \"${RSI_PARENT_ENDPOINT:-}\" ]; then export RSI_PARENT_ENDPOINT; fi; "
  ++ "if [ -n \"${RSI_PEER_ENDPOINT:-}\" ]; then export RSI_PEER_ENDPOINT; fi; "
  ++ "if [ -n \"${RSI_FORK_HOST:-}\" ]; then export RSI_FORK_HOST; fi; "
  ++ "if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then export RSI_SSH_PROXY_JUMP; fi; "
  ++ "if [ -n \"${RSI_VLLM_IMAGE:-}\" ]; then export RSI_VLLM_IMAGE; fi; "
  ++ "if [ -n \"${RSI_NOBLE_NSSA_BIN:-}\" ]; then export RSI_NOBLE_NSSA_BIN; fi; "
  ++ "if [ -n \"${RSI_FRONTIER_GPU_TIMEOUT_SECS:-}\" ]; then export RSI_FRONTIER_GPU_TIMEOUT_SECS; fi; "
  ++ "if [ -n \"${RSI_SERVED_MODEL:-}\" ]; then export RSI_SERVED_MODEL; fi; "
  ++ "export RSI_EXTERNAL_CUSTODY=\"${RSI_EXTERNAL_CUSTODY:-0}\"; "
  ++ "export RSI_META_INIT_GEN=\"${RSI_META_INIT_GEN:-G0}\"; "
  ++ "export RSI_META_MIN_ROUNDS=\"${RSI_META_MIN_ROUNDS:-2}\"; "
  ++ "export RSI_META_DEV_SEED=\"${RSI_META_DEV_SEED:-101}\"; "
  ++ "export RSI_FRONTIER_CERT_SEED=\"${RSI_FRONTIER_CERT_SEED:-9001}\"; "
  ++ "export RSI_FRONTIER_SPLIT=\"${RSI_FRONTIER_SPLIT:-cert}\"; "
  ++ "export RSI_SERVING_REPLICATES=\"${RSI_SERVING_REPLICATES:-3}\"; "
  ++ "export RSI_SERVED_STRICT_RESET=\"${RSI_SERVED_STRICT_RESET:-1}\"; "
  ++ "SEED=\"${RSI_FRONTIER_SEED:-}\"; if [ -z \"$SEED\" ]; then SEED=\"$RSI_FRONTIER_CERT_SEED\"; fi; "
  ++ "set -- --track " ++ track_name ++ " --ws \"$W\" --mode \"$MODE\" --generation \"$GEN\" --arm candidate --control \"$CTRL\" --seed \"$SEED\"; "
  ++ "if [ -n \"${RSI_FRONTIER_CANDIDATE_DIR:-}\" ] && [ -f \"$RSI_FRONTIER_CANDIDATE_DIR/" ++ track_name ++ ".py\" ]; then "
  ++ "  set -- \"$@\" --candidate \"$RSI_FRONTIER_CANDIDATE_DIR/" ++ track_name ++ ".py\"; "
  ++ "fi; "
  ++ "if [ -n \"${RSI_FRONTIER_PARENT_GEN:-}\" ]; then "
  ++ "  set -- \"$@\" --parent-generation \"$RSI_FRONTIER_PARENT_GEN\"; "
  ++ "fi; "
  ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" run-track \"$@\" "
  ++ "> \"$W/logs/" ++ log_stem ++ "-candidate.out\" 2> \"$W/logs/" ++ log_stem ++ "-candidate.err\"; "
  ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" run-track "
  ++ "--track " ++ track_name ++ " --ws \"$W\" --mode \"$MODE\" --generation \"$GEN\" "
  ++ "--arm frozen_g0 --control none --seed \"$SEED\" "
  ++ "> \"$W/logs/" ++ log_stem ++ "-frozen_g0.out\" 2> \"$W/logs/" ++ log_stem ++ "-frozen_g0.err\"; "
  ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" run-track "
  ++ "--track " ++ track_name ++ " --ws \"$W\" --mode \"$MODE\" --generation \"$GEN\" "
  ++ "--arm placebo --control none --seed \"$SEED\" "
  ++ "> \"$W/logs/" ++ log_stem ++ "-placebo.out\" 2> \"$W/logs/" ++ log_stem ++ "-placebo.err\"; "
  ++ "printf '%s' \"" ++ track_name ++ ":ok\""
in
(
{
  meta = {
    name = "frontier-rsi-l2-l3-3spark",
    description = "FrontierRSI-aligned 15-node closed-loop L2/L3 3-Spark DGX GB10 RSI DAG: fleet fit inspection, preflight immutability seal with RSI_FRONTIER_L2L3=1 enforcement, fail-closed preflight gate, 5-way parallel fan-out (L2 optimizer/objective, L2 post-training data synthesis, L3 serving/routing, L3 GPU/Noble kernels with paired candidate/frozen_g0/placebo arms and optional candidate/parent-generation forwarding + clean-room official benchmark adapter), Merge(All) join, calibrated 0-150 aggregation & promotion gate, atomic generation advance/hold artifact freezing, Merge(Settled) custody join, and unconditional immutability verification & fleet restoration.",
    created = "2026-12-31T23:55:00Z",
    modified = "2027-01-01T00:30:00Z",
  },
  nodes = [
    L.shell_node 0 "inspect-fleet-fit" 0 0 0,
    L.shell_node 1 "preflight-seal" 4 1 0,
    L.condition_node 2 "preflight-gate" 8 ["pass", "fail"] 2 0,
    L.shell_node 3 "track-l2-optimizer" 11 3 0,
    L.shell_node 4 "track-l2-posttrain-data" 15 3 1,
    L.shell_node 5 "track-l3-serving-routing" 19 3 2,
    L.shell_node 6 "track-l3-gpu-noble-kernels" 23 3 3,
    L.shell_node 7 "benchmark-official-adapter" 27 3 4,
    L.merge_node 8 "join-tracks" 31 ["opt", "posttrain", "serving", "kernels", "official"] 4 1,
    L.shell_node 9 "aggregate-and-gate" 37 5 1,
    L.condition_node 10 "promotion-gate" 41 ["promote", "hold"] 6 1,
    L.shell_node 11 "record-generation-advance" 44 7 0,
    L.shell_node 12 "record-generation-hold" 48 7 2,
    L.merge_node 13 "settled-custody" 52 ["preflight_fail", "advanced", "held"] 8 1,
    L.shell_node 14 "verify-immutability-and-restore" 56 9 1,
  ],
  edges = [
    L.edge 1 4,   # inspect-fleet-fit -> preflight-seal
    L.edge 5 8,   # preflight-seal -> preflight-gate
    # preflight-gate pass -> 5 parallel fan-out arms
    L.edge 9 11,  # pass -> track-l2-optimizer
    L.edge 9 15,  # pass -> track-l2-posttrain-data
    L.edge 9 19,  # pass -> track-l3-serving-routing
    L.edge 9 23,  # pass -> track-l3-gpu-noble-kernels
    L.edge 9 27,  # pass -> benchmark-official-adapter
    # preflight-gate fail -> settled-custody (preflight_fail)
    L.edge 10 52,
    # 5 parallel arms -> Merge(All) join-tracks
    L.edge 12 31, # track-l2-optimizer -> join-tracks.opt
    L.edge 16 32, # track-l2-posttrain-data -> join-tracks.posttrain
    L.edge 20 33, # track-l3-serving-routing -> join-tracks.serving
    L.edge 24 34, # track-l3-gpu-noble-kernels -> join-tracks.kernels
    L.edge 28 35, # benchmark-official-adapter -> join-tracks.official
    # join-tracks -> aggregate-and-gate -> promotion-gate
    L.edge 36 37,
    L.edge 38 41,
    # promotion-gate -> advance / hold receipts
    L.edge 42 44, # promote -> record-generation-advance
    L.edge 43 48, # hold -> record-generation-hold
    # advance / hold -> Merge(Settled) settled-custody
    L.edge 45 53, # record-generation-advance -> settled-custody.advanced
    L.edge 49 54, # record-generation-hold -> settled-custody.held
    # settled-custody -> verify-immutability-and-restore
    L.edge 55 56,
  ],
  configs = [
    # Node 0: Inspect 3-Spark DGX GB10 fleet fit and prepare workspace log directory
    L.shell 0 120 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" inspect-fleet-fit --ws \"$W\" "
      ++ "> \"$W/logs/00-inspect-fleet-fit.out\" 2> \"$W/logs/00-inspect-fleet-fit.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Enforce RSI_FRONTIER_L2L3=1 & seal 5 governance files; emit JSON to stdout
    L.shell 1 120 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" preflight-seal --ws \"$W\" "
      ++ "> \"$W/logs/01-preflight-seal.out\" 2> \"$W/logs/01-preflight-seal.err\"; "
      ++ "cat \"$W/logs/01-preflight-seal.out\""
    ),
    # Node 2: Fail-closed preflight gate (`json_eq:/passed=true` -> pass | else -> fail)
    L.condition 2 (L.json_eq_bool_branches "/passed" "pass" "fail"),
    # Nodes 3-6: Four parallel closed-loop L2/L3 tracks (paired candidate, frozen_g0, placebo arms)
    L.shell 3 1800 (cmd_run_track "l2_optimizer_objective" "03-l2-optimizer"),
    L.shell 4 1800 (cmd_run_track "l2_posttrain_data_synth" "04-l2-posttrain-data"),
    L.shell 5 1800 (cmd_run_track "l3_serving_routing" "05-l3-serving-routing"),
    L.shell 6 1800 (cmd_run_track "l3_gpu_noble_kernels" "06-l3-gpu-noble-kernels"),
    # Node 7: Clean-room external benchmark harness adapter (`--dry-run` unless external dir set)
    L.shell 7 600 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "if [ -n \"${RSI_FRONTIER_EXTERNAL_DIR:-}\" ]; then "
      ++ "  \"$PY\" \"$RSI/frontier_rsi_stage.py\" benchmark-official-adapter --ws \"$W\" "
      ++ "  --external-dir \"${RSI_FRONTIER_EXTERNAL_DIR}\" "
      ++ "  > \"$W/logs/07-benchmark-official-adapter.out\" 2> \"$W/logs/07-benchmark-official-adapter.err\"; "
      ++ "else "
      ++ "  \"$PY\" \"$RSI/frontier_rsi_stage.py\" benchmark-official-adapter --ws \"$W\" --dry-run "
      ++ "  > \"$W/logs/07-benchmark-official-adapter.out\" 2> \"$W/logs/07-benchmark-official-adapter.err\"; "
      ++ "fi; "
      ++ "printf 'official:ok'"
    ),
    # Node 8: Merge(All) barrier across all 4 L2/L3 tracks + official benchmark adapter
    L.merge_all 8 ["opt", "posttrain", "serving", "kernels", "official"],
    # Node 9: Aggregate calibrated 0-150 track scores, causal paired checks & emit promotion JSON
    L.shell 9 300 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" aggregate-and-gate --ws \"$W\" "
      ++ "--generation \"${RSI_FRONTIER_GEN:-G1}\" "
      ++ "--min-overall-score \"${RSI_FRONTIER_MIN_SCORE:-50.0}\" "
      ++ "> \"$W/logs/09-aggregate-and-gate.out\" 2> \"$W/logs/09-aggregate-and-gate.err\"; "
      ++ "cat \"$W/logs/09-aggregate-and-gate.out\""
    ),
    # Node 10: Fail-closed promotion gate (`json_eq:/promote=true` -> promote | else -> hold)
    L.condition 10 (L.json_eq_bool_branches "/promote" "promote" "hold"),
    # Node 11: Atomically persist ADVANCE receipt & freeze promoted generation artifacts
    L.shell 11 60 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" record-generation-decision --ws \"$W\" "
      ++ "--generation \"${RSI_FRONTIER_GEN:-G1}\" --decision ADVANCE "
      ++ "> \"$W/logs/11-generation-advance.out\" 2> \"$W/logs/11-generation-advance.err\"; "
      ++ "cat \"$W/logs/11-generation-advance.out\""
    ),
    # Node 12: Atomically persist HOLD receipt
    L.shell 12 60 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" record-generation-decision --ws \"$W\" "
      ++ "--generation \"${RSI_FRONTIER_GEN:-G1}\" --decision HOLD "
      ++ "> \"$W/logs/12-generation-hold.out\" 2> \"$W/logs/12-generation-hold.err\"; "
      ++ "cat \"$W/logs/12-generation-hold.out\""
    ),
    # Node 13: Unconditional Merge(Settled) custody join across preflight_fail, advanced, and held
    L.merge_settled 13 ["preflight_fail", "advanced", "held"],
    # Node 14: Unconditional immutability hash check & fleet custody restoration
    L.shell 14 180 (
      L.prologue
      ++ py_init
      ++ "W=\"${RSI_FRONTIER_WS_DIR:?set RSI_FRONTIER_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "CUSTODY=\"local_managed\"; "
      ++ "if [ \"${RSI_EXTERNAL_CUSTODY:-0}\" = \"1\" ]; then CUSTODY=\"external_managed\"; fi; "
      ++ "RC=0; "
      ++ "\"$PY\" \"$RSI/frontier_rsi_stage.py\" verify-immutability-and-restore --ws \"$W\" "
      ++ "> \"$W/logs/14-verify-immutability-and-restore.out\" 2> \"$W/logs/14-verify-immutability-and-restore.err\" || RC=$?; "
      ++ "if [ -f \"$W/custody_restore_receipt.json\" ]; then "
      ++ "  \"$PY\" -c 'import json,os,sys; p,c=sys.argv[1],sys.argv[2]; d=json.load(open(p)); d[\"fleet_custody\"]=c; t=p+\".tmp\"; open(t,\"w\").write(json.dumps(d,indent=2,sort_keys=True)+\"\\n\"); os.replace(t,p); print(json.dumps(d,sort_keys=True))' \"$W/custody_restore_receipt.json\" \"$CUSTODY\"; "
      ++ "else "
      ++ "  cat \"$W/logs/14-verify-immutability-and-restore.out\"; "
      ++ "fi; "
      ++ "exit \"$RC\""
    ),
  ],
}
) | L.Workflow
