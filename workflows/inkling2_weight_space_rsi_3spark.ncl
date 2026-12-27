# `inkling2-weight-space-rsi-3spark`: Canonical 3-Spark Parallel Fan-Out Zero-Gradient Weight-Space RSI
#
# Full 3-Spark GB10 parallel Lattice DAG (`~3x` wall-clock speedup, `819 GB/s` aggregate memory bandwidth):
#   - Uses `Merge("all")` to fan out DEV screening across Sparks 1/2/3 (`--workers 16`)
#   - Uses `Condition` (`STOP_DEV_GOLDILOCKS` + `STOP_DEV`) to halt cleanly with `0.0s` EVAL spend
#   - Uses `Merge("all")` to fan out Held-Out EVAL + Retention across Sparks 1/2/3 simultaneously:
#       * Spark 1 (18101): `eval:G0_raw` + `anchor1:G0_raw` + `anchor2:G0_raw` (with Phase-2 `CaEvalMemoCache`!)
#       * Spark 2 (18102): `eval:WS_G1`  + `anchor1:WS_G1`  + `anchor2:WS_G1`
#       * Spark 3 (18103): `eval:WS_CTRL_ORTH` (exact norm-matched orthogonal causal control)
#   - Restores incumbent `vllm_dsv41` across ALL 3 Sparks cleanly via `Merge("settled")` (upstream `OnixResearch/lattice` @ `202b72c9`) -> `restore-fleet-3spark` even if ANY upstream node fails!

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "inkling2-weight-space-rsi-3spark",
    description = "Canonical 3-Spark parallel fan-out Zero-Gradient Closed-Form Weight-Space RSI with CaEvalMemoCache, pass-aligned harvesting, and Lean-4 CA gate",
    created = "2026-12-27T19:35:00Z",
    modified = "2026-12-27T19:35:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-t3-split" 0 0 0,
    L.shell_node 1 "boot-spark1-base" 4 1 0,
    L.shell_node 2 "g0-dev-search-and-goldilocks" 8 2 0,
    L.condition_node 3 "goldilocks-gate" 12 [ "pass", "stop" ] 3 0,
    L.shell_node 4 "harvest-and-solve-ws" 15 4 0,
    L.shell_node 5 "publish-ca-and-serve-3sparks" 19 5 0,
    # 3-way parallel DEV screen across Sparks 1/2/3!
    L.shell_node 6 "dev-screen-spark1" 23 6 0,
    L.shell_node 7 "dev-screen-spark2" 27 6 1,
    L.shell_node 8 "dev-screen-spark3" 31 6 2,
    L.merge_node 9 "join-dev-screen" 35 [ "s1", "s2", "s3" ] 7 0,
    L.shell_node 10 "select-dev-scale" 39 8 0,
    L.condition_node 11 "dev-pass-gate" 43 [ "pass", "stop" ] 9 0,
    # 3-way parallel Held-Out EVAL + Retention across Sparks 1/2/3!
    L.shell_node 12 "eval-g0-spark1" 46 10 0,
    L.shell_node 13 "eval-ws-spark2" 50 10 1,
    L.shell_node 14 "eval-ctrl-spark3" 54 10 2,
    L.merge_node 15 "join-eval-3sparks" 58 [ "g0", "ws", "ctrl" ] 11 0,
    L.shell_node 16 "score-eval-and-seal" 62 12 0,
    L.merge_node 17 "merge-to-restore" 66 [ "done", "stop_gold", "stop_dev" ] 13 0,
    L.shell_node 18 "restore-fleet-3spark" 70 14 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 15 },
    { source = 14, target = 67 }, # goldilocks stop -> merge-to-restore.stop_gold
    { source = 16, target = 19 },
    # Fan out to 3 Sparks for DEV screen
    { source = 20, target = 23 },
    { source = 20, target = 27 },
    { source = 20, target = 31 },
    { source = 24, target = 35 },
    { source = 28, target = 36 },
    { source = 32, target = 37 },
    { source = 38, target = 39 },
    { source = 40, target = 43 },
    # Fan out to 3 Sparks for EVAL + Retention
    { source = 44, target = 46 },
    { source = 44, target = 50 },
    { source = 44, target = 54 },
    { source = 45, target = 68 }, # dev stop -> merge-to-restore.stop_dev
    { source = 47, target = 58 },
    { source = 51, target = 59 },
    { source = 55, target = 60 },
    { source = 61, target = 62 },
    { source = 63, target = 66 }, # score done -> merge-to-restore.done
    { source = 69, target = 70 }, # merge -> restore-fleet-3spark
  ],
  configs = [
    L.shell 0 240 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "SEED=\"${RSI_WS_SEED:-2026122704}\"; "
      ++ "DEV_PF=\"${RSI_WS_DEV_PER_FAMILY:-4}\"; "
      ++ "EVAL_PF=\"${RSI_WS_EVAL_PER_FAMILY:-8}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" prep-split --ws \"$W\" "
      ++ "--suite tier3 --seed \"$SEED\" --dev-per-family \"$DEV_PF\" --eval-per-family \"$EVAL_PF\" "
      ++ "> \"$W/logs/00-prep.out\" 2> \"$W/logs/00-prep.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/dev_search_summary.json\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_SPARK1_HOST:?set RSI_SPARK1_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "docker stop vllm_dsv41 2>/dev/null || true; docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "docker run -d --name inkling-parent --device nvidia.com/gpu=all --privileged --ipc=host --network host "
      ++ "-v $RH/models:/models vllm/vllm-openai:qwen4 "
      ++ "/models/inkling-2-mini-thinkingless --served-model-name inkling-2-mini-thinkingless "
      ++ "--host 127.0.0.1 --port 8101 --tensor-parallel-size 1 --max-model-len 16384 "
      ++ "--gpu-memory-utilization 0.85 --language-model-only --reasoning-parser inkling; "
      ++ "for i in \\$(seq 1 240); do if curl -sf http://127.0.0.1:8101/v1/models >/dev/null 2>&1; then exit 0; fi; sleep 3; done; exit 1\" "
      ++ "> \"$W/logs/01-boot.out\" 2> \"$W/logs/01-boot.err\"; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemctl --user reset-failed rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemd-run --user --unit=rsi-spark-tunnel-18101 --property=Restart=always --property=RestartSec=3s "
      ++ "-- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18101:127.0.0.1:8101 \"$H\"; "
      ++ "for i in $(seq 1 15); do if curl -sf http://127.0.0.1:18101/v1/models >> \"$W/logs/01-boot.out\"; then break; fi; sleep 1; done; "
      ++ "curl -sf http://127.0.0.1:18101/v1/models >/dev/null; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "if [ -f \"$W/dev_search_summary.json\" ]; then "
      ++ "  python3 -c \"import json,sys; d=json.load(open(sys.argv[1])); print('GOLDILOCKS_PASS' if d.get('goldilocks_ok') else 'STOP_DEV_GOLDILOCKS', end='')\" \"$W/dev_search_summary.json\"; "
      ++ "  exit 0; "
      ++ "fi; "
      ++ "GATE=$(python3 \"$RSI/inkling_weight_space_stage.py\" dev-search --ws \"$W\" "
      ++ "--endpoint http://127.0.0.1:18101/v1 --model-id inkling-2-mini-thinkingless "
      ++ "--effort minimal --max-tokens \"$MAXTOK\" --repair-turns 4 --workers 12 --min-pairs 4 --emit-gate-token "
      ++ "2> \"$W/logs/02-dev-search.err\"); "
      ++ "printf '%s\n' \"$GATE\" > \"$W/logs/02-dev-search.out\"; "
      ++ "printf '%s' \"$GATE\""
    ),
    L.condition 3 [
      { label = "pass", predicate = "eq:GOLDILOCKS_PASS" },
      { label = "stop", predicate = "ne:GOLDILOCKS_PASS" },
    ],
    L.shell 4 1200 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "if [ -f \"$W/harvest_out/harvest_receipt.json\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_SPARK1_HOST:?set RSI_SPARK1_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_3spark\"; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \"docker rm -f inkling-parent >/dev/null 2>&1 || true; mkdir -p $REM/code $REM/data $REM/out\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" \"$RSI/weight_space_rsi.py\" \"$RSI/inkling_weight_space_harvester.py\" \"$H:$REM/code/\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" \"$W/dev_pairs.jsonl\" \"$W/dev_nullspace.jsonl\" \"$H:$REM/data/\"; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "docker run --rm --device nvidia.com/gpu=all --privileged --ipc=host --network none "
      ++ "-v $RH/models:/models -v $REM:/work "
      ++ "--entrypoint python3 vllm/vllm-openai:qwen4 /work/code/inkling_weight_space_harvester.py "
      ++ "--model-dir /models/inkling-2-mini-thinkingless "
      ++ "--pairs-jsonl /work/data/dev_pairs.jsonl --nullspace-jsonl /work/data/dev_nullspace.jsonl "
      ++ "--out-dir /work/out --layers 0,11,12,16,17 --rank 4 --lam 0.05 --zero-weight 2.0 "
      ++ "--scales 0.15,0.35,0.75 --min-pairs 4 --max-comp-tokens 192 --effort minimal --max-model-len 8192 && "
      ++ "docker run --rm -v $REM/out:/out --entrypoint chmod vllm/vllm-openai:qwen4 -R a+rX /out\" "
      ++ "> \"$W/logs/03-harvest.out\" 2> \"$W/logs/03-harvest.err\"; "
      ++ "mkdir -p \"$W/harvest_out\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" \"$H:$REM/out/\" \"$W/harvest_out/\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 900 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_3spark\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" publish-ca --ws \"$W\" > \"$W/logs/04-publish-ca.out\" 2> \"$W/logs/04-publish-ca.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" materialize-ca --ws \"$W\" --out-dir \"$W/ca_materialized\" >> \"$W/logs/04-publish-ca.out\" 2>> \"$W/logs/04-publish-ca.err\"; "
      ++ "boot_one() { "
      ++ "  H=\"$1\"; LPORT=\"$2\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H\" \"mkdir -p $REM/ca_adapters\"; "
      ++ "  rsync -rz --no-owner --no-group --no-perms -e \"ssh -o BatchMode=yes $JOPT\" \"$W/ca_materialized/\" \"$H:$REM/ca_adapters/\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "    docker stop vllm_dsv41 2>/dev/null || true; docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "    docker run -d --name inkling-parent --device nvidia.com/gpu=all --privileged --ipc=host --network host "
      ++ "    -v $RH/models:/models -v $REM/ca_adapters:/adapters vllm/vllm-openai:qwen4 "
      ++ "    /models/inkling-2-mini-thinkingless --served-model-name inkling-2-mini-thinkingless "
      ++ "    --host 127.0.0.1 --port 8101 --tensor-parallel-size 1 --max-model-len 16384 "
      ++ "    --gpu-memory-utilization 0.85 --language-model-only --reasoning-parser inkling "
      ++ "    --enable-lora --max-lora-rank 8 --max-loras 8 --lora-dtype bfloat16 "
      ++ "    --lora-modules "
      ++ "    ws_r4_s0p15=/adapters/ws_r4_s0p15/treatment ws_r4_s0p15_ctrl=/adapters/ws_r4_s0p15/control "
      ++ "    ws_r4_s0p35=/adapters/ws_r4_s0p35/treatment ws_r4_s0p35_ctrl=/adapters/ws_r4_s0p35/control "
      ++ "    ws_r4_s0p75=/adapters/ws_r4_s0p75/treatment ws_r4_s0p75_ctrl=/adapters/ws_r4_s0p75/control; "
      ++ "    for i in \\$(seq 1 240); do if curl -sf http://127.0.0.1:8101/v1/models >/dev/null 2>&1; then exit 0; fi; sleep 3; done; exit 1\"; "
      ++ "  systemctl --user stop \"rsi-spark-tunnel-$LPORT.service\" 2>/dev/null || true; "
      ++ "  systemctl --user reset-failed \"rsi-spark-tunnel-$LPORT.service\" 2>/dev/null || true; "
      ++ "  systemd-run --user --unit=\"rsi-spark-tunnel-$LPORT\" --property=Restart=always --property=RestartSec=3s "
      ++ "  -- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L \"127.0.0.1:$LPORT:127.0.0.1:8101\" \"$H\"; "
      ++ "  for i in $(seq 1 15); do if curl -sf \"http://127.0.0.1:$LPORT/v1/models\" >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "  curl -sf \"http://127.0.0.1:$LPORT/v1/models\" | grep -q 'ws_r4_s0p75_ctrl'; "
      ++ "}; "
      ++ "boot_one \"$RSI_SPARK1_HOST\" 18101 & P1=$!; "
      ++ "boot_one \"$RSI_SPARK2_HOST\" 18102 & P2=$!; "
      ++ "boot_one \"$RSI_SPARK3_HOST\" 18103 & P3=$!; "
      ++ "wait \"$P1\"; wait \"$P2\"; wait \"$P3\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 1800 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key dev:G0_raw --split dev --endpoint http://127.0.0.1:18101/v1 --model-id inkling-2-mini-thinkingless --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/05-dev-s1.out\" 2> \"$W/logs/05-dev-s1.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key dev:ws_r4_s0p15 --split dev --endpoint http://127.0.0.1:18101/v1 --model-id ws_r4_s0p15 --max-tokens \"$MAXTOK\" --workers 16 >> \"$W/logs/05-dev-s1.out\" 2>> \"$W/logs/05-dev-s1.err\"; "
      ++ "printf 's1_ok'"
    ),
    L.shell 7 1800 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key dev:ws_r4_s0p35 --split dev --endpoint http://127.0.0.1:18102/v1 --model-id ws_r4_s0p35 --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/05-dev-s2.out\" 2> \"$W/logs/05-dev-s2.err\"; "
      ++ "printf 's2_ok'"
    ),
    L.shell 8 1800 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key dev:ws_r4_s0p75 --split dev --endpoint http://127.0.0.1:18103/v1 --model-id ws_r4_s0p75 --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/05-dev-s3.out\" 2> \"$W/logs/05-dev-s3.err\"; "
      ++ "printf 's3_ok'"
    ),
    L.merge 9 "all" [ "s1", "s2", "s3" ],
    L.shell 10 120 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" select-dev-scale --ws \"$W\" --emit-gate-token 2> \"$W/logs/06-select.err\""
    ),
    L.condition 11 [
      { label = "pass", predicate = "eq:DEV_PASS" },
      { label = "stop", predicate = "ne:DEV_PASS" },
    ],
    L.shell 12 2400 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key eval:G0_raw --split eval --endpoint http://127.0.0.1:18101/v1 --model-id inkling-2-mini-thinkingless --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/07-eval-s1.out\" 2> \"$W/logs/07-eval-s1.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key anc:anchor1:G0_raw --split anchor1 --endpoint http://127.0.0.1:18101/v1 --model-id inkling-2-mini-thinkingless --max-tokens \"$MAXTOK\" --workers 8 >> \"$W/logs/07-eval-s1.out\" 2>> \"$W/logs/07-eval-s1.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key anc:anchor2:G0_raw --split anchor2 --endpoint http://127.0.0.1:18101/v1 --model-id inkling-2-mini-thinkingless --max-tokens \"$MAXTOK\" --workers 8 >> \"$W/logs/07-eval-s1.out\" 2>> \"$W/logs/07-eval-s1.err\"; "
      ++ "printf 'eval_g0_ok'"
    ),
    L.shell 13 2400 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "TAG=$(python3 -c \"import json,sys; print(json.load(open(sys.argv[1]))['selected_adapter'])\" \"$W/dev_selection.json\"); "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key \"eval:$TAG\" --split eval --endpoint http://127.0.0.1:18102/v1 --model-id \"$TAG\" --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/07-eval-s2.out\" 2> \"$W/logs/07-eval-s2.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key \"anc:anchor1:$TAG\" --split anchor1 --endpoint http://127.0.0.1:18102/v1 --model-id \"$TAG\" --max-tokens \"$MAXTOK\" --workers 8 >> \"$W/logs/07-eval-s2.out\" 2>> \"$W/logs/07-eval-s2.err\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key \"anc:anchor2:$TAG\" --split anchor2 --endpoint http://127.0.0.1:18102/v1 --model-id \"$TAG\" --max-tokens \"$MAXTOK\" --workers 8 >> \"$W/logs/07-eval-s2.out\" 2>> \"$W/logs/07-eval-s2.err\"; "
      ++ "printf 'eval_ws_ok'"
    ),
    L.shell 14 2400 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; MAXTOK=\"${RSI_WS_MAX_TOKENS:-8192}\"; "
      ++ "CTRL=$(python3 -c \"import json,sys; print(json.load(open(sys.argv[1]))['control_adapter'])\" \"$W/dev_selection.json\"); "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" eval-single-arm --ws \"$W\" --arm-key \"eval:$CTRL\" --split eval --endpoint http://127.0.0.1:18103/v1 --model-id \"$CTRL\" --max-tokens \"$MAXTOK\" --workers 16 > \"$W/logs/07-eval-s3.out\" 2> \"$W/logs/07-eval-s3.err\"; "
      ++ "printf 'eval_ctrl_ok'"
    ),
    L.merge 15 "all" [ "g0", "ws", "ctrl" ],
    L.shell 16 180 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" score-eval-and-seal --ws \"$W\" > \"$W/logs/08-seal.out\" 2> \"$W/logs/08-seal.err\"; "
      ++ "printf 'SEAL_DONE'"
    ),
    L.merge 17 "settled" [ "done", "stop_gold", "stop_dev" ],
    L.shell 18 180 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:?set RSI_INKLING_WS_DIR}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "for P in 18101 18102 18103; do systemctl --user stop \"rsi-spark-tunnel-$P.service\" 2>/dev/null || true; done; "
      ++ "{ "
      ++ "  ssh -o BatchMode=yes $JOPT \"$RSI_SPARK1_HOST\" 'docker rm -f inkling-parent 2>/dev/null || true; docker start vllm_dsv41 2>/dev/null || true; docker ps --filter name=vllm_dsv41 --format \"\\{{.Names\\}} \\{{.Status\\}}\"' & P1=$!; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$RSI_SPARK2_HOST\" 'docker rm -f inkling-parent 2>/dev/null || true; docker start vllm_dsv41 2>/dev/null || true; docker ps --filter name=vllm_dsv41 --format \"\\{{.Names\\}} \\{{.Status\\}}\"' & P2=$!; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$RSI_SPARK3_HOST\" 'docker rm -f inkling-parent 2>/dev/null || true; docker start vllm_dsv41 2>/dev/null || true; docker ps --filter name=vllm_dsv41 --format \"\\{{.Names\\}} \\{{.Status\\}}\"' & P3=$!; "
      ++ "  wait \"$P1\"; wait \"$P2\"; wait \"$P3\"; "
      ++ "} > \"$W/logs/09-restore.out\" 2> \"$W/logs/09-restore.err\"; "
      ++ "printf 'inkling2-ws-3spark-done'"
    ),
  ],
}
) | L.Workflow
