# `inkling2-weight-space-rsi-v2`: Zero-Gradient Closed-Form Weight-Space RSI on `Inkling-2-Mini-Thinkingless`
#
# Audited 9-node typed Lattice Nickel DAG with native `Condition` + `Merge(First)` custody:
#   0. `prep-t3-split`: Build 0%-overlap Tier-3 Noble v3 Hard Systems-Kernel DEV (24) + EVAL (24)
#                       with 48/48 positive-control & <=25% constant-stub kill-control checks.
#   1. `boot-inkling-base`: Pause `vllm_dsv41`, boot deterministic `inkling-parent` (no probabilistic DSpark).
#   2. `g0-dev-search-and-goldilocks`: Run G0 Turn-0 + 4-turn repair + anchor_gen1_tier1 nullspace completions;
#                                      emit `GOLDILOCKS_PASS` or `STOP_DEV_GOLDILOCKS` cleanly (exit 0).
#   3. `goldilocks-gate` (Condition): Branch `GOLDILOCKS_PASS` -> Node 4; `STOP_DEV_GOLDILOCKS` -> Node 7 (Merge).
#   4. `harvest-and-solve-ws`: Forward-only pass-aligned `attn.wo_ud` harvesting -> rank-4 LoRA + orth control.
#   5. `publish-ca-and-serve-lora`: Publish 6 adapters to Noble Mantle Iroh CA Store, boot `--enable-lora`.
#   6. `dev-preflight-and-eval`: Fresh `dev:G0_raw` on Node 5 server -> strict `STOP_DEV` -> held-out EVAL +
#                                in-sample `anchor_gen1_tier1` + strictly held-out `anchor_gen2_tier2` + Lean-4 CA gate.
#   7. `merge-to-restore` (Merge(First)): Join Node 6 (`done`) OR Node 3 (`stop`) -> ALWAYS runs Node 8!
#   8. `restore-fleet`: Stop `inkling-parent` & tunnel, restore incumbent `vllm_dsv41` on target Spark host.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "inkling2-weight-space-rsi-v2",
    description = "Audited v2 Zero-Gradient Closed-Form Weight-Space RSI (optimizer_updates=0, teacher_calls=0) on Tier-3 Noble v3 Hard Systems Kernels with native Condition/Merge fleet custody",
    created = "2026-12-27T17:10:00Z",
    modified = "2026-12-27T17:10:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-t3-split" 0 0 0,
    L.shell_node 1 "boot-inkling-base" 4 1 0,
    L.shell_node 2 "g0-dev-search-and-goldilocks" 8 2 0,
    L.condition_node 3 "goldilocks-gate" 12 [ "pass", "stop" ] 3 0,
    L.shell_node 4 "harvest-and-solve-ws" 15 4 0,
    L.shell_node 5 "publish-ca-and-serve-lora" 19 5 0,
    L.shell_node 6 "dev-preflight-and-eval" 23 6 0,
    L.merge_node 7 "merge-to-restore" 27 [ "done", "stop" ] 7 0,
    L.shell_node 8 "restore-fleet" 30 8 0,
  ],
  edges = [
    { source = 1, target = 4 },   # prep-t3-split.stdout -> boot-inkling-base.stdin
    { source = 5, target = 8 },   # boot-inkling-base.stdout -> g0-dev-search.stdin
    { source = 9, target = 12 },  # g0-dev-search.stdout -> goldilocks-gate.value
    { source = 13, target = 15 }, # goldilocks-gate.pass -> harvest-and-solve-ws.stdin
    { source = 14, target = 28 }, # goldilocks-gate.stop -> merge-to-restore.stop
    { source = 16, target = 19 }, # harvest-and-solve-ws.stdout -> publish-ca-and-serve-lora.stdin
    { source = 20, target = 23 }, # publish-ca-and-serve-lora.stdout -> dev-preflight-and-eval.stdin
    { source = 24, target = 27 }, # dev-preflight-and-eval.stdout -> merge-to-restore.done
    { source = 29, target = 30 }, # merge-to-restore.merged -> restore-fleet.stdin
  ],
  configs = [
    L.shell 0 180 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:-$PWD/data/evidence/inkling2_weight_space_rsi_v2}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" prep-split --ws \"$W\" "
      ++ "--suite tier3 --seed 2026122702 --dev-per-family 4 --eval-per-family 4 "
      ++ "> \"$W/logs/00-prep.out\" 2> \"$W/logs/00-prep.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/dev_search_summary.json\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "docker stop vllm_dsv41 2>/dev/null || true; "
      ++ "docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "docker run -d --name inkling-parent --device nvidia.com/gpu=all --privileged --ipc=host --network host "
      ++ "-v $RH/models:/models vllm/vllm-openai:qwen4 "
      ++ "/models/inkling-2-mini-thinkingless --served-model-name inkling-2-mini-thinkingless "
      ++ "--host 127.0.0.1 --port 8101 --tensor-parallel-size 1 --max-model-len 16384 "
      ++ "--gpu-memory-utilization 0.85 --language-model-only --reasoning-parser inkling; "
      ++ "for i in \\$(seq 1 240); do "
      ++ "  if curl -sf http://127.0.0.1:8101/v1/models >/dev/null 2>&1; then exit 0; fi; "
      ++ "  if ! docker ps --format '\\{{.Names\\}}' | grep -q '^inkling-parent\\$'; then docker logs --tail 40 inkling-parent >&2; exit 1; fi; "
      ++ "  sleep 3; "
      ++ "done; exit 1\" > \"$W/logs/01-boot.out\" 2> \"$W/logs/01-boot.err\"; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemctl --user reset-failed rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemd-run --user --unit=rsi-spark-tunnel-18101 --property=Restart=always --property=RestartSec=3s "
      ++ "-- /run/current-system/sw/bin/ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18101:127.0.0.1:8101 \"$H\"; "
      ++ "sleep 2; curl -sf http://127.0.0.1:18101/v1/models >> \"$W/logs/01-boot.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/dev_search_summary.json\" ]; then "
      ++ "  python3 -c \"import json,sys; d=json.load(open(sys.argv[1])); print('GOLDILOCKS_PASS' if d.get('goldilocks_ok') else 'STOP_DEV_GOLDILOCKS', end='')\" \"$W/dev_search_summary.json\"; "
      ++ "  exit 0; "
      ++ "fi; "
      ++ "GATE=$(python3 \"$RSI/inkling_weight_space_stage.py\" dev-search --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" --model-id inkling-2-mini-thinkingless "
      ++ "--effort minimal --max-tokens 4096 --repair-turns 4 --workers 6 --min-pairs 4 --emit-gate-token "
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
      ++ "W=\"${RSI_INKLING_WS_DIR:-$PWD/data/evidence/inkling2_weight_space_rsi_v2}\"; "
      ++ "if [ -f \"$W/harvest_out/harvest_receipt.json\" ] && [ -f \"$W/harvest_out/ws_r4_s0p35/treatment/adapter_model.safetensors\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_v2\"; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \"docker rm -f inkling-parent 2>/dev/null || true; mkdir -p $REM/code $REM/data $REM/out\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" "
      ++ "\"$RSI/weight_space_rsi.py\" \"$RSI/inkling_weight_space_harvester.py\" "
      ++ "\"$H:$REM/code/\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" "
      ++ "\"$W/dev_pairs.jsonl\" \"$W/dev_nullspace.jsonl\" "
      ++ "\"$H:$REM/data/\"; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "docker run --rm --device nvidia.com/gpu=all --privileged --ipc=host --network host "
      ++ "-v $RH/models:/models -v $REM:/work "
      ++ "--entrypoint python3 vllm/vllm-openai:qwen4 /work/code/inkling_weight_space_harvester.py "
      ++ "--model-dir /models/inkling-2-mini-thinkingless "
      ++ "--pairs-jsonl /work/data/dev_pairs.jsonl "
      ++ "--nullspace-jsonl /work/data/dev_nullspace.jsonl "
      ++ "--out-dir /work/out --layers 0,11,12,16,17 --rank 4 --lam 0.05 --zero-weight 2.0 "
      ++ "--scales 0.15,0.35,0.75 --min-pairs 4 --max-comp-tokens 96 --effort minimal --max-model-len 8192 && "
      ++ "docker run --rm -v $REM/out:/out --entrypoint chmod vllm/vllm-openai:qwen4 -R a+rX /out\" "
      ++ "> \"$W/logs/03-harvest.out\" 2> \"$W/logs/03-harvest.err\"; "
      ++ "mkdir -p \"$W/harvest_out\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" "
      ++ "\"$H:$REM/out/\" \"$W/harvest_out/\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/ca_adapters_manifest.json\" ] && curl -sf http://127.0.0.1:18101/v1/models 2>/dev/null | grep -q 'ws_r4_s0p75_ctrl'; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_v2\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" publish-ca --ws \"$W\" "
      ++ "> \"$W/logs/04-publish-ca.out\" 2> \"$W/logs/04-publish-ca.err\"; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" \""
      ++ "docker stop vllm_dsv41 2>/dev/null || true; "
      ++ "docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "docker run -d --name inkling-parent --device nvidia.com/gpu=all --privileged --ipc=host --network host "
      ++ "-v $RH/models:/models -v $REM/out:/adapters "
      ++ "vllm/vllm-openai:qwen4 "
      ++ "/models/inkling-2-mini-thinkingless --served-model-name inkling-2-mini-thinkingless "
      ++ "--host 127.0.0.1 --port 8101 --tensor-parallel-size 1 --max-model-len 16384 "
      ++ "--gpu-memory-utilization 0.85 --language-model-only --reasoning-parser inkling "
      ++ "--enable-lora --max-lora-rank 8 --max-loras 8 --lora-dtype bfloat16 "
      ++ "--lora-modules "
      ++ "ws_r4_s0p15=/adapters/ws_r4_s0p15/treatment "
      ++ "ws_r4_s0p15_ctrl=/adapters/ws_r4_s0p15/control "
      ++ "ws_r4_s0p35=/adapters/ws_r4_s0p35/treatment "
      ++ "ws_r4_s0p35_ctrl=/adapters/ws_r4_s0p35/control "
      ++ "ws_r4_s0p75=/adapters/ws_r4_s0p75/treatment "
      ++ "ws_r4_s0p75_ctrl=/adapters/ws_r4_s0p75/control; "
      ++ "for i in \\$(seq 1 240); do "
      ++ "  if curl -sf http://127.0.0.1:8101/v1/models >/dev/null 2>&1; then exit 0; fi; "
      ++ "  if ! docker ps --format '\\{{.Names\\}}' | grep -q '^inkling-parent\\$'; then docker logs --tail 45 inkling-parent >&2; exit 1; fi; "
      ++ "  sleep 3; "
      ++ "done; exit 1\" >> \"$W/logs/04-publish-ca.out\" 2>> \"$W/logs/04-publish-ca.err\"; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemctl --user reset-failed rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "systemd-run --user --unit=rsi-spark-tunnel-18101 --property=Restart=always --property=RestartSec=3s "
      ++ "-- /run/current-system/sw/bin/ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes "
      ++ "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18101:127.0.0.1:8101 \"$H\"; "
      ++ "sleep 2; curl -sf http://127.0.0.1:18101/v1/models >> \"$W/logs/04-publish-ca.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" dev-preflight-and-eval --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" --model-id inkling-2-mini-thinkingless "
      ++ "--effort minimal --max-tokens 4096 --workers 8 "
      ++ "> \"$W/logs/05-eval.out\" 2> \"$W/logs/05-eval.err\"; "
      ++ "printf 'EVAL_DONE'"
    ),
    L.merge 7 "first" [ "done", "stop" ],
    L.shell 8 120 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:-$PWD/data/evidence/inkling2_weight_space_rsi_v2}\"; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" '"
      ++ "docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "docker start vllm_dsv41 2>/dev/null || true; "
      ++ "docker ps --format \"\\{{.Names\\}} \\{{.Status\\}}\" | grep vllm_dsv41' "
      ++ "> \"$W/logs/06-restore.out\" 2> \"$W/logs/06-restore.err\"; "
      ++ "printf 'inkling2-ws-v2-done'"
    ),
  ],
}
) | L.Workflow
