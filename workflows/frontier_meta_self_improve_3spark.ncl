# Autonomous FrontierRSI Meta Self-Improvement 3-Spark DAG (`workflows/frontier_meta_self_improve_3spark.ncl`)
#
# Clean-room MIT OR Apache-2.0 typed Lattice Nickel DAG orchestrating 3 autonomous
# meta-evolution rounds (`M_0 -> M_1 -> M_2 -> M_3`) targeting FrontierRSI calibrated
# unweighted mean `>= 67.0 / 150` across all 4 frozen L2/L3 pillars on the 3-Spark DGX GB10
# fleet, with early target-reached exit, final certification through the UNMODIFIED
# official 15-node `workflows/frontier_rsi_l2_l3_3spark.ncl`, and unconditional
# `Merge(Settled)` 3-Spark `vllm_dsv41` custody restoration.
#
# Non-contending 2-lane parallel hardware fan-out per round:
#   - Lane A (Spark 2 `--network none` CUDA): `l2_optimizer_objective` -> `l3_gpu_noble_kernels`
#   - Lane B (Sparks 1 & 3 live vLLM):        `l2_posttrain_data_synth` -> `l3_serving_routing`
#
# Topology (29 nodes, 34 edges, 3 branch scenarios, 4/4 branches, 0 deadlocks):
#    0. boot-3spark-fleet           : Boot Sparks 1 & 3 vLLM (`900s` poll), stop Spark 2 `vllm_dsv41`, systemd tunnels (no-op in `cpu_smoke`)
#    1. init-meta-campaign          : Initialize meta-archive, `M_0` policy & target `67.0`
#    2. r1-plan                     : Plan Round 1 search allocation using `M_0`
#    3. r1-lane-spark2-opt          : Round 1 Lane A — `l2_optimizer_objective` (Spark 2 CUDA)
#    4. r1-lane-spark2-kernel       : Round 1 Lane A — `l3_gpu_noble_kernels` (Spark 2 CUDA)
#    5. r1-lane-vllm-posttrain      : Round 1 Lane B — `l2_posttrain_data_synth` (Spark 1 vLLM)
#    6. r1-lane-vllm-serving        : Round 1 Lane B — `l3_serving_routing` (Sparks 1 & 3 vLLM)
#    7. r1-join                     : Merge(All) `["spark2_done", "vllm_done"]`
#    8. r1-evolve-meta              : Update archive & evolve `M_0 -> M_1` (emits `reached_target` JSON)
#    9. r1-target-gate              : Condition (`json_eq:/reached_target=true` -> `done` | `else` -> `continue`)
#   10. r2-plan                     : Plan Round 2 search allocation using `M_1`
#   11. r2-lane-spark2-opt          : Round 2 Lane A — `l2_optimizer_objective`
#   12. r2-lane-spark2-kernel       : Round 2 Lane A — `l3_gpu_noble_kernels`
#   13. r2-lane-vllm-posttrain      : Round 2 Lane B — `l2_posttrain_data_synth`
#   14. r2-lane-vllm-serving        : Round 2 Lane B — `l3_serving_routing`
#   15. r2-join                     : Merge(All) `["spark2_done", "vllm_done"]`
#   16. r2-evolve-meta              : Update archive & evolve `M_1 -> M_2` (emits `reached_target` JSON)
#   17. r2-target-gate              : Condition (`json_eq:/reached_target=true` -> `done` | `else` -> `continue`)
#   18. r3-plan                     : Plan Round 3 search allocation using `M_2`
#   19. r3-lane-spark2-opt          : Round 3 Lane A — `l2_optimizer_objective`
#   20. r3-lane-spark2-kernel       : Round 3 Lane A — `l3_gpu_noble_kernels`
#   21. r3-lane-vllm-posttrain      : Round 3 Lane B — `l2_posttrain_data_synth`
#   22. r3-lane-vllm-serving        : Round 3 Lane B — `l3_serving_routing`
#   23. r3-join                     : Merge(All) `["spark2_done", "vllm_done"]`
#   24. r3-evolve-meta              : Update archive & evolve `M_2 -> M_3`
#   25. join-evolution-rounds       : Merge(First) `["r1_done", "r2_done", "r3_done"]`
#   26. run-certified-frontier-eval : Official unmodified 15-node `workflows/frontier_rsi_l2_l3_3spark.ncl`
#   27. settled-custody             : Merge(Settled) `["boot_started", "eval_done"]`
#   28. restore-3spark-custody      : Unconditional tunnel stop + 3-Spark `vllm_dsv41` restore + summary receipt

let L = import "./lib/rsi_lattice.ncl" in
let py_init = "PY=\"${RSI_PYTHON:-python3}\"; " in
let ws_init =
  "W=\"${RSI_META_WS_DIR:-}\"; "
  ++ "if [ -z \"$W\" ]; then W=\"${RSI_FRONTIER_WS_DIR:?set RSI_META_WS_DIR}\"; fi; "
  ++ "mkdir -p \"$W/logs\"; "
  ++ "MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\"; "
  ++ "export RSI_FRONTIER_MODE=\"$MODE\"; "
in
let export_spark_env =
  "if [ \"$MODE\" = \"spark_gpu\" ] && [ -n \"${RSI_PARENT_HOST:-}\" ]; then "
  ++ "  export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
  ++ "  if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; fi; "
  ++ "fi; "
  ++ "if [ -n \"${RSI_PARENT_ENDPOINT:-}\" ]; then export RSI_PARENT_ENDPOINT; fi; "
  ++ "if [ -n \"${RSI_PEER_ENDPOINT:-}\" ]; then export RSI_PEER_ENDPOINT; fi; "
  ++ "if [ -n \"${RSI_PARENT_HOST:-}\" ]; then export RSI_PARENT_HOST; fi; "
  ++ "if [ -n \"${RSI_FORK_HOST:-}\" ]; then export RSI_FORK_HOST; fi; "
  ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_HOST; fi; "
  ++ "if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then export RSI_SSH_PROXY_JUMP; fi; "
  ++ "if [ -n \"${RSI_VLLM_IMAGE:-}\" ]; then export RSI_VLLM_IMAGE; fi; "
  ++ "if [ -n \"${RSI_NOBLE_NSSA_BIN:-}\" ]; then export RSI_NOBLE_NSSA_BIN; fi; "
  ++ "if [ -n \"${RSI_FRONTIER_GPU_TIMEOUT_SECS:-}\" ]; then export RSI_FRONTIER_GPU_TIMEOUT_SECS; fi; "
  ++ "if [ -n \"${RSI_META_SKIP_LLM:-}\" ]; then export RSI_META_SKIP_LLM; fi; "
  ++ "if [ -n \"${RSI_META_CANDIDATES_PER_TRACK:-}\" ]; then export RSI_META_CANDIDATES_PER_TRACK; fi; "
  ++ "if [ -n \"${RSI_META_TARGET_SCORE:-}\" ]; then export RSI_META_TARGET_SCORE; fi; "
  ++ "if [ -n \"${RSI_SERVED_MODEL:-}\" ]; then export RSI_SERVED_MODEL; fi; "
  ++ "export RSI_EXTERNAL_CUSTODY=\"${RSI_EXTERNAL_CUSTODY:-0}\"; "
  ++ "export RSI_META_INIT_GEN=\"${RSI_META_INIT_GEN:-G0}\"; "
  ++ "export RSI_META_MIN_ROUNDS=\"${RSI_META_MIN_ROUNDS:-2}\"; "
  ++ "export RSI_META_DEV_SEED=\"${RSI_META_DEV_SEED:-101}\"; "
  ++ "export RSI_FRONTIER_CERT_SEED=\"${RSI_FRONTIER_CERT_SEED:-9001}\"; "
  ++ "export RSI_SERVING_REPLICATES=\"${RSI_SERVING_REPLICATES:-3}\"; "
  ++ "export RSI_SERVED_STRICT_RESET=\"${RSI_SERVED_STRICT_RESET:-1}\"; "
in
let cmd_plan_round = fun round_str log_stem =>
  L.prologue
  ++ py_init
  ++ ws_init
  ++ export_spark_env
  ++ "\"$PY\" \"$RSI/frontier_meta_evolver.py\" plan-round --ws \"$W\" --round " ++ round_str ++ " "
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "printf '%s' \"$W\""
in
let cmd_track_round = fun round_str track_name log_stem =>
  L.prologue
  ++ py_init
  ++ ws_init
  ++ export_spark_env
  ++ "export RSI_FRONTIER_SPLIT=\"dev\"; "
  ++ "\"$PY\" \"$RSI/frontier_meta_evolver.py\" propose-and-eval-track "
  ++ "--ws \"$W\" --round " ++ round_str ++ " --track " ++ track_name ++ " --mode \"$MODE\" "
  ++ "--seed \"${RSI_META_DEV_SEED:-101}\" "
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "printf '%s' \"r" ++ round_str ++ ":" ++ track_name ++ ":ok\""
in
let cmd_evolve_meta = fun round_str log_stem =>
  L.prologue
  ++ py_init
  ++ ws_init
  ++ export_spark_env
  ++ "\"$PY\" \"$RSI/frontier_meta_evolver.py\" update-archive-and-evolve-meta "
  ++ "--ws \"$W\" --round " ++ round_str ++ " --min-rounds \"${RSI_META_MIN_ROUNDS:-2}\" "
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "cat \"$W/logs/" ++ log_stem ++ ".out\""
in
(
{
  meta = {
    name = "frontier-meta-self-improve-3spark",
    description = "Autonomous 3-round FrontierRSI meta self-improvement DAG (M_0 -> M_1 -> M_2 -> M_3) targeting calibrated score >= 67.0/150 across all 4 frozen L2/L3 pillars on the 3-Spark DGX GB10 cluster with non-contending 2-lane parallel execution (Spark 2 CUDA vs Sparks 1 & 3 vLLM), early target-reached exit, final certification via the unmodified 15-node workflows/frontier_rsi_l2_l3_3spark.ncl, and unconditional Merge(Settled) 3-Spark vllm_dsv41 custody restoration.",
    created = "2027-01-01T08:10:00Z",
    modified = "2027-01-01T08:10:00Z",
  },
  nodes = [
    L.shell_node 0 "boot-3spark-fleet" 0 0 1,
    L.shell_node 1 "init-meta-campaign" 4 1 1,
    # Round 1 (Nodes 2-9)
    L.shell_node 2 "r1-plan" 8 2 1,
    L.shell_node 3 "r1-lane-spark2-opt" 12 3 0,
    L.shell_node 4 "r1-lane-spark2-kernel" 16 4 0,
    L.shell_node 5 "r1-lane-vllm-posttrain" 20 3 2,
    L.shell_node 6 "r1-lane-vllm-serving" 24 4 2,
    L.merge_node 7 "r1-join" 28 ["spark2_done", "vllm_done"] 5 1,
    L.shell_node 8 "r1-evolve-meta" 31 6 1,
    L.condition_node 9 "r1-target-gate" 35 ["done", "continue"] 7 1,
    # Round 2 (Nodes 10-17)
    L.shell_node 10 "r2-plan" 38 8 1,
    L.shell_node 11 "r2-lane-spark2-opt" 42 9 0,
    L.shell_node 12 "r2-lane-spark2-kernel" 46 10 0,
    L.shell_node 13 "r2-lane-vllm-posttrain" 50 9 2,
    L.shell_node 14 "r2-lane-vllm-serving" 54 10 2,
    L.merge_node 15 "r2-join" 58 ["spark2_done", "vllm_done"] 11 1,
    L.shell_node 16 "r2-evolve-meta" 61 12 1,
    L.condition_node 17 "r2-target-gate" 65 ["done", "continue"] 13 1,
    # Round 3 (Nodes 18-24)
    L.shell_node 18 "r3-plan" 68 14 1,
    L.shell_node 19 "r3-lane-spark2-opt" 72 15 0,
    L.shell_node 20 "r3-lane-spark2-kernel" 76 16 0,
    L.shell_node 21 "r3-lane-vllm-posttrain" 80 15 2,
    L.shell_node 22 "r3-lane-vllm-serving" 84 16 2,
    L.merge_node 23 "r3-join" 88 ["spark2_done", "vllm_done"] 17 1,
    L.shell_node 24 "r3-evolve-meta" 91 18 1,
    # Join rounds -> official certified verification -> unconditional Merge(Settled) custody restore
    L.merge_node 25 "join-evolution-rounds" 95 ["r1_done", "r2_done", "r3_done"] 19 1,
    L.shell_node 26 "run-certified-frontier-eval" 99 20 1,
    L.merge_node 27 "settled-custody" 103 ["boot_started", "eval_done"] 21 1,
    L.shell_node 28 "restore-3spark-custody" 106 22 1,
  ],
  edges = [
    # Boot & init
    L.edge 1 4,     # boot-3spark-fleet -> init-meta-campaign
    L.edge 1 103,   # boot-3spark-fleet -> settled-custody.boot_started
    L.edge 5 8,     # init-meta-campaign -> r1-plan
    # Round 1: non-contending 2-lane parallel fan-out -> Merge(All) -> evolve -> gate
    L.edge 9 12,    # r1-plan -> r1-lane-spark2-opt
    L.edge 9 20,    # r1-plan -> r1-lane-vllm-posttrain
    L.edge 13 16,   # r1-lane-spark2-opt -> r1-lane-spark2-kernel
    L.edge 21 24,   # r1-lane-vllm-posttrain -> r1-lane-vllm-serving
    L.edge 17 28,   # r1-lane-spark2-kernel -> r1-join.spark2_done
    L.edge 25 29,   # r1-lane-vllm-serving -> r1-join.vllm_done
    L.edge 30 31,   # r1-join -> r1-evolve-meta
    L.edge 32 35,   # r1-evolve-meta -> r1-target-gate
    L.edge 36 95,   # r1-target-gate.done -> join-evolution-rounds.r1_done
    L.edge 37 38,   # r1-target-gate.continue -> r2-plan
    # Round 2: non-contending 2-lane parallel fan-out -> Merge(All) -> evolve -> gate
    L.edge 39 42,   # r2-plan -> r2-lane-spark2-opt
    L.edge 39 50,   # r2-plan -> r2-lane-vllm-posttrain
    L.edge 43 46,   # r2-lane-spark2-opt -> r2-lane-spark2-kernel
    L.edge 51 54,   # r2-lane-vllm-posttrain -> r2-lane-vllm-serving
    L.edge 47 58,   # r2-lane-spark2-kernel -> r2-join.spark2_done
    L.edge 55 59,   # r2-lane-vllm-serving -> r2-join.vllm_done
    L.edge 60 61,   # r2-join -> r2-evolve-meta
    L.edge 62 65,   # r2-evolve-meta -> r2-target-gate
    L.edge 66 96,   # r2-target-gate.done -> join-evolution-rounds.r2_done
    L.edge 67 68,   # r2-target-gate.continue -> r3-plan
    # Round 3: non-contending 2-lane parallel fan-out -> Merge(All) -> evolve -> join
    L.edge 69 72,   # r3-plan -> r3-lane-spark2-opt
    L.edge 69 80,   # r3-plan -> r3-lane-vllm-posttrain
    L.edge 73 76,   # r3-lane-spark2-opt -> r3-lane-spark2-kernel
    L.edge 81 84,   # r3-lane-vllm-posttrain -> r3-lane-vllm-serving
    L.edge 77 88,   # r3-lane-spark2-kernel -> r3-join.spark2_done
    L.edge 85 89,   # r3-lane-vllm-serving -> r3-join.vllm_done
    L.edge 90 91,   # r3-join -> r3-evolve-meta
    L.edge 92 97,   # r3-evolve-meta -> join-evolution-rounds.r3_done
    # Join rounds -> Official certified eval -> Unconditional Merge(Settled) custody restore
    L.edge 98 99,   # join-evolution-rounds -> run-certified-frontier-eval
    L.edge 100 104, # run-certified-frontier-eval -> settled-custody.eval_done
    L.edge 105 106, # settled-custody -> restore-3spark-custody
  ],
  configs = [
    # Node 0: Boot Sparks 1 & 3 vLLM (`900s` poll), stop Spark 2 `vllm_dsv41`, systemd tunnels (no-op in `cpu_smoke` or `RSI_EXTERNAL_CUSTODY=1`)
    L.shell 0 1200 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ export_spark_env
      ++ "if [ \"${RSI_EXTERNAL_CUSTODY:-0}\" = \"1\" ]; then "
      ++ "  if [ \"$MODE\" = \"spark_gpu\" ]; then "
      ++ "    EP1=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "    curl -sf \"${EP1%/}/models\" > \"$W/logs/00-boot-models.json\"; "
      ++ "    if [ -n \"${RSI_PEER_ENDPOINT:-}\" ]; then "
      ++ "      curl -sf \"${RSI_PEER_ENDPOINT%/}/models\" >> \"$W/logs/00-boot-models.json\"; "
      ++ "    elif [ -n \"${RSI_PEER_HOST:-}\" ]; then "
      ++ "      curl -sf http://127.0.0.1:18103/v1/models >> \"$W/logs/00-boot-models.json\"; "
      ++ "    fi; "
      ++ "  fi; "
      ++ "  printf 'BOOT_EXTERNAL_CUSTODY=1 MODE=%s\\n' \"$MODE\" > \"$W/logs/00-boot.out\"; "
      ++ "  printf '%s' \"$W\"; exit 0; "
      ++ "fi; "
      ++ "if [ \"$MODE\" != \"spark_gpu\" ] || [ -z \"${RSI_PARENT_HOST:-}\" ]; then "
      ++ "  printf 'BOOT_SKIPPED_MODE=%s\\n' \"$MODE\" > \"$W/logs/00-boot.out\"; "
      ++ "  printf '%s' \"$W\"; exit 0; "
      ++ "fi; "
      ++ "H1=\"${RSI_PARENT_HOST}\"; "
      ++ "H2=\"${RSI_FORK_HOST:-}\"; "
      ++ "H3=\"${RSI_PEER_HOST:-}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-}\"; "
      ++ "IMG1=\"${RSI_VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}\"; "
      ++ "IMG3=\"${RSI_PEER_VLLM_IMAGE:-$IMG1}\"; "
      ++ "MDIR=\"${RSI_BASE_MODEL_DIR:-}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "boot_serve() { "
      ++ "  _H=\"$1\"; _CNAME=\"$2\"; _PORT=\"$3\"; _IMG=\"$4\"; _LOG=\"$5\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$_H\" bash -s -- \"$_CNAME\" \"$_PORT\" \"$_IMG\" \"$RH\" \"$MDIR\" <<'EOF_SERVE' > \"$_LOG.out\" 2> \"$_LOG.err\"\n"
      ++ "set -eu\n"
      ++ "CNAME=\"$1\"; PORT=\"$2\"; IMG=\"$3\"; RH=\"$4\"; MDIR=\"$5\"\n"
      ++ "if [ -z \"$RH\" ]; then RH=\"$HOME\"; fi\n"
      ++ "if [ -z \"$MDIR\" ]; then MDIR=\"$RH/models/nemotron-3.5-lightning-30b-a3b-bf16\"; fi\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/${CNAME}$)\" ] && curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then\n"
      ++ "  echo \"REUSED_HOT $CNAME\"; exit 0\n"
      ++ "fi\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f \"$CNAME\" inkling-parent inkling-s2 inkling-s3 2>/dev/null || true\n"
      ++ "sleep 2\n"
      ++ "docker run -d --name \"$CNAME\" --device nvidia.com/gpu=all --ipc=host --network host "
      ++ "-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USAGE_STATS_DISABLED=1 "
      ++ "-e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True -e VLLM_SERVER_DEV_MODE=1 "
      ++ "-v \"$RH/models:$RH/models:ro\" "
      ++ "-v \"$RH/nemotron-rsi-work:$RH/nemotron-rsi-work\" "
      ++ "-v \"$RH/.cache/vllm:/root/.cache/vllm\" "
      ++ "-v \"$RH/.cache/flashinfer:/root/.cache/flashinfer\" "
      ++ "\"$IMG\" --model \"$MDIR\" --served-model-name nemotron-3.5-lightning-30b-a3b-bf16 "
      ++ "--host 127.0.0.1 --port \"$PORT\" --dtype bfloat16 --gpu-memory-utilization 0.72 "
      ++ "--max-model-len 16384 --max-num-seqs 16 --mamba-backend flashinfer "
      ++ "--mamba-ssm-cache-dtype float16 --enable-prefix-caching --reasoning-parser nemotron_v3 "
      ++ "--enable-lora --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16\n"
      ++ "for i in $(seq 1 300); do\n"
      ++ "  if curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then echo \"READY $CNAME\"; exit 0; fi\n"
      ++ "  if [ \"$i\" -gt 5 ] && [ -z \"$(docker ps -q --filter name=^/${CNAME}$)\" ]; then\n"
      ++ "    echo \"CONTAINER_EXITED_EARLY $CNAME\" >&2; docker logs --tail 150 \"$CNAME\" >&2 || true; exit 1\n"
      ++ "  fi\n"
      ++ "  sleep 3\n"
      ++ "done\n"
      ++ "docker logs --tail 150 \"$CNAME\" >&2 || true\n"
      ++ "exit 1\n"
      ++ "EOF_SERVE\n"
      ++ "}; "
      ++ "prep_spark2() { "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H2\" bash -s <<'EOF_S2' > \"$W/logs/00-boot-s2.out\" 2> \"$W/logs/00-boot-s2.err\"\n"
      ++ "set -eu\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f nemotron-trainer-daemon nemotron-fork inkling-s2 2>/dev/null || true\n"
      ++ "echo 'SPARK2_128GB_GPU_FREED'\n"
      ++ "EOF_S2\n"
      ++ "}; "
      ++ "boot_serve \"$H1\" nemotron-parent 8101 \"$IMG1\" \"$W/logs/00-boot-s1\" & P1=$!; "
      ++ "P2=\"\"; if [ -n \"$H2\" ]; then prep_spark2 & P2=$!; fi; "
      ++ "P3=\"\"; if [ -n \"$H3\" ]; then boot_serve \"$H3\" nemotron-peer 8103 \"$IMG3\" \"$W/logs/00-boot-s3\" & P3=$!; fi; "
      ++ "RC=0; wait \"$P1\" || RC=$?; if [ -n \"$P2\" ]; then wait \"$P2\" || RC=$?; fi; if [ -n \"$P3\" ]; then wait \"$P3\" || RC=$?; fi; "
      ++ "if [ \"$RC\" -ne 0 ]; then exit \"$RC\"; fi; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemctl --user reset-failed rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemd-run --user --unit=rsi-spark-tunnel-18101 --property=Restart=always --property=RestartSec=3s "
      ++ "-- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18101:127.0.0.1:8101 \"$H1\"; "
      ++ "if [ -n \"$H3\" ]; then "
      ++ "  systemctl --user stop rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "  systemctl --user reset-failed rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "  systemd-run --user --unit=rsi-spark-tunnel-18103 --property=Restart=always --property=RestartSec=3s "
      ++ "  -- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18103:127.0.0.1:8103 \"$H3\"; "
      ++ "fi; "
      ++ "for i in $(seq 1 20); do if curl -sf http://127.0.0.1:18101/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "curl -sf http://127.0.0.1:18101/v1/models > \"$W/logs/00-boot-models.json\"; "
      ++ "if [ -n \"$H3\" ]; then "
      ++ "  for i in $(seq 1 20); do if curl -sf http://127.0.0.1:18103/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "  curl -sf http://127.0.0.1:18103/v1/models >> \"$W/logs/00-boot-models.json\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Initialize autonomous meta self-improvement campaign state & M_0 policy
    L.shell 1 120 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ export_spark_env
      ++ "\"$PY\" \"$RSI/frontier_meta_evolver.py\" init-meta-campaign "
      ++ "--ws \"$W\" --target-score \"${RSI_META_TARGET_SCORE:-67.0}\" "
      ++ "--init-gen \"${RSI_META_INIT_GEN:-G0}\" "
      ++ "--dev-seed \"${RSI_META_DEV_SEED:-101}\" "
      ++ "> \"$W/logs/01-init-meta.out\" 2> \"$W/logs/01-init-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Round 1 (Nodes 2-9)
    L.shell 2 180 (cmd_plan_round "1" "02-r1-plan"),
    L.shell 3 1800 (cmd_track_round "1" "l2_optimizer_objective" "03-r1-spark2-opt"),
    L.shell 4 1800 (cmd_track_round "1" "l3_gpu_noble_kernels" "04-r1-spark2-kernel"),
    L.shell 5 1800 (cmd_track_round "1" "l2_posttrain_data_synth" "05-r1-vllm-posttrain"),
    L.shell 6 1800 (cmd_track_round "1" "l3_serving_routing" "06-r1-vllm-serving"),
    L.merge_all 7 ["spark2_done", "vllm_done"],
    L.shell 8 600 (cmd_evolve_meta "1" "08-r1-evolve-meta"),
    L.condition 9 (L.json_eq_bool_branches "/reached_target" "done" "continue"),
    # Round 2 (Nodes 10-17)
    L.shell 10 180 (cmd_plan_round "2" "10-r2-plan"),
    L.shell 11 1800 (cmd_track_round "2" "l2_optimizer_objective" "11-r2-spark2-opt"),
    L.shell 12 1800 (cmd_track_round "2" "l3_gpu_noble_kernels" "12-r2-spark2-kernel"),
    L.shell 13 1800 (cmd_track_round "2" "l2_posttrain_data_synth" "13-r2-vllm-posttrain"),
    L.shell 14 1800 (cmd_track_round "2" "l3_serving_routing" "14-r2-vllm-serving"),
    L.merge_all 15 ["spark2_done", "vllm_done"],
    L.shell 16 600 (cmd_evolve_meta "2" "16-r2-evolve-meta"),
    L.condition 17 (L.json_eq_bool_branches "/reached_target" "done" "continue"),
    # Round 3 (Nodes 18-24)
    L.shell 18 180 (cmd_plan_round "3" "18-r3-plan"),
    L.shell 19 1800 (cmd_track_round "3" "l2_optimizer_objective" "19-r3-spark2-opt"),
    L.shell 20 1800 (cmd_track_round "3" "l3_gpu_noble_kernels" "20-r3-spark2-kernel"),
    L.shell 21 1800 (cmd_track_round "3" "l2_posttrain_data_synth" "21-r3-vllm-posttrain"),
    L.shell 22 1800 (cmd_track_round "3" "l3_serving_routing" "22-r3-vllm-serving"),
    L.merge_all 23 ["spark2_done", "vllm_done"],
    L.shell 24 600 (cmd_evolve_meta "3" "24-r3-evolve-meta"),
    # Node 25: Join whichever evolution round finished first (`r1_done`, `r2_done`, or `r3_done`)
    L.merge_first 25 ["r1_done", "r2_done", "r3_done"],
    # Node 26: Final certified verification via the official 15-node `frontier_rsi_l2_l3_3spark.ncl`
    L.shell 26 3600 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ export_spark_env
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "CWS=\"$W/certified_eval\"; mkdir -p \"$CWS/lattice_data\"; "
      ++ "RSI_FRONTIER_L2L3=1 RSI_FRONTIER_WS_DIR=\"$CWS\" RSI_FRONTIER_GEN=\"G1\" "
      ++ "  RSI_FRONTIER_MODE=\"$MODE\" RSI_FRONTIER_CONTROL=\"none\" "
      ++ "  RSI_FRONTIER_SPLIT=\"cert\" "
      ++ "  RSI_FRONTIER_SEED=\"${RSI_FRONTIER_CERT_SEED:-9001}\" "
      ++ "  RSI_EXTERNAL_CUSTODY=1 "
      ++ "  RSI_SERVED_MODEL=\"${RSI_SERVED_MODEL:-}\" "
      ++ "  RSI_SERVING_REPLICATES=\"${RSI_SERVING_REPLICATES:-3}\" "
      ++ "  RSI_SERVED_STRICT_RESET=\"${RSI_SERVED_STRICT_RESET:-1}\" "
      ++ "  RSI_FRONTIER_CANDIDATE_DIR=\"$W/best_candidates\" "
      ++ "  RSI_FRONTIER_MIN_SCORE=\"${RSI_META_TARGET_SCORE:-67.0}\" "
      ++ "  RSI_PYTHON=\"$PY\" "
      ++ "  \"$LATTICE\" import --data-dir \"$CWS/lattice_data\" \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" "
      ++ "  > \"$W/logs/26-import-certified.out\" 2> \"$W/logs/26-import-certified.err\"; "
      ++ "RSI_FRONTIER_L2L3=1 RSI_FRONTIER_WS_DIR=\"$CWS\" RSI_FRONTIER_GEN=\"G1\" "
      ++ "  RSI_FRONTIER_MODE=\"$MODE\" RSI_FRONTIER_CONTROL=\"none\" "
      ++ "  RSI_FRONTIER_SPLIT=\"cert\" "
      ++ "  RSI_FRONTIER_SEED=\"${RSI_FRONTIER_CERT_SEED:-9001}\" "
      ++ "  RSI_EXTERNAL_CUSTODY=1 "
      ++ "  RSI_SERVED_MODEL=\"${RSI_SERVED_MODEL:-}\" "
      ++ "  RSI_SERVING_REPLICATES=\"${RSI_SERVING_REPLICATES:-3}\" "
      ++ "  RSI_SERVED_STRICT_RESET=\"${RSI_SERVED_STRICT_RESET:-1}\" "
      ++ "  RSI_FRONTIER_CANDIDATE_DIR=\"$W/best_candidates\" "
      ++ "  RSI_FRONTIER_MIN_SCORE=\"${RSI_META_TARGET_SCORE:-67.0}\" "
      ++ "  RSI_PYTHON=\"$PY\" "
      ++ "  \"$LATTICE\" run --allow-local-effects --data-dir \"$CWS/lattice_data\" --record-cassette \"$CWS\" frontier-rsi-l2-l3-3spark "
      ++ "  > \"$W/logs/26-run-certified.out\" 2> \"$W/logs/26-run-certified.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 27: Unconditional Merge(Settled) custody join across boot & certified eval
    L.merge_settled 27 ["boot_started", "eval_done"],
    # Node 28: Unconditional 3-Spark vllm_dsv41 custody restoration + governance seal verification + summary receipt
    L.shell 28 300 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ export_spark_env
      ++ "CUSTODY=\"skipped_cpu_smoke\"; "
      ++ "if [ \"${RSI_EXTERNAL_CUSTODY:-0}\" = \"1\" ]; then "
      ++ "  CUSTODY=\"external_managed\"; "
      ++ "elif [ \"$MODE\" = \"spark_gpu\" ] && [ -n \"${RSI_PARENT_HOST:-}\" ]; then "
      ++ "  systemctl --user stop rsi-spark-tunnel-18101.service rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "  JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "  for H in \"${RSI_PARENT_HOST:-}\" \"${RSI_FORK_HOST:-}\" \"${RSI_PEER_HOST:-}\"; do "
      ++ "    [ -n \"$H\" ] || continue; "
      ++ "    ssh -o BatchMode=yes -o ConnectTimeout=10 $JOPT \"$H\" "
      ++ "      'docker rm -f nemotron-parent nemotron-peer nemotron-trainer-daemon nemotron-fork 2>/dev/null || true; docker start vllm_dsv41 >/dev/null 2>&1 || true; docker ps -q --filter name=^/vllm_dsv41$' || true; "
      ++ "  done; "
      ++ "  CUSTODY=\"restored\"; "
      ++ "fi; "
      ++ "SEAL_INTACT=false; "
      ++ "if [ -f \"$W/certified_eval/custody_restore_receipt.json\" ]; then "
      ++ "  if \"$PY\" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get(\"sealed_intact\") and int(d.get(\"checked_files\",0))>=5 else 1)' \"$W/certified_eval/custody_restore_receipt.json\"; then "
      ++ "    SEAL_INTACT=true; "
      ++ "  fi; "
      ++ "elif [ -f \"$W/certified_eval/preflight_seal.json\" ]; then "
      ++ "  if \"$PY\" \"$RSI/frontier_rsi_stage.py\" verify-immutability-and-restore --ws \"$W/certified_eval\" > \"$W/logs/28-verify-seal.out\" 2> \"$W/logs/28-verify-seal.err\"; then "
      ++ "    SEAL_INTACT=true; "
      ++ "  fi; "
      ++ "fi; "
      ++ "CERT_PRESENT=false; if [ -f \"$W/certified_eval/frontier_l2l3_verdict.json\" ]; then CERT_PRESENT=true; fi; "
      ++ "DEC_PRESENT=false; if [ -f \"$W/certified_eval/generation_decision.json\" ]; then DEC_PRESENT=true; fi; "
      ++ "printf '{\"schema\":\"rsi-lab.frontier-meta-self-improve.summary.v1\",\"ws\":\"%s\",\"mode\":\"%s\",\"target_score\":%s,\"fleet_custody\":\"%s\",\"sealed_intact\":%s,\"certified_verdict_present\":%s,\"certified_decision_present\":%s}\\n' "
      ++ "  \"$W\" \"$MODE\" \"${RSI_META_TARGET_SCORE:-67.0}\" \"$CUSTODY\" \"$SEAL_INTACT\" \"$CERT_PRESENT\" \"$DEC_PRESENT\" | tee \"$W/meta_campaign_summary.json\""
    ),
  ],
}
) | L.Workflow
