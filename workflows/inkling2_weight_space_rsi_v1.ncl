# `inkling2-weight-space-rsi-v1`: Zero-Gradient Closed-Form Weight-Space RSI on `Inkling-2-Mini-Thinkingless`
#
# Full end-to-end typed Lattice Nickel DAG (`optimizer_updates = 0`, `teacher_calls = 0`):
#   0. `prep-split`: Build 0%-overlap multi-domain DEV (24) + EVAL (24) from fresh Noble v3 Tier-2 +
#                    4 unconsumed Colab Pro Python families from live Noble Mantle Iroh CA Frontier Pool.
#   1. `boot-inkling-base`: Pause `vllm_dsv41` on target Spark host, boot `Inkling-2-Mini-Thinkingless` (NVFP4).
#   2. `g0-dev-search`: Run G0 Turn-0 + 4-turn verifier-guided repair on DEV -> `(fix, turn0_rejected)` pairs + nullspace.
#   3. `harvest-and-solve-ws`: Forward-only `attn.wo_ud` activation harvesting -> exact closed-form
#                              ridge + nullspace rank-4 LoRA (`treatment/` + norm-matched orthogonal `control/`).
#   4. `publish-ca-and-serve-lora`: Publish treatment + control adapters to Noble Mantle Iroh CA Store,
#                                   boot `Inkling-2-Mini-Thinkingless` with `--enable-lora` loading all scales + controls.
#   5. `dev-preflight-and-eval`: DEV-only scale selection -> bit-exact held-out EVAL (`G0_raw` vs `WS_G1` vs `WS_CTRL_ORTH`)
#                                + rolling anchors (`anchor_gen1_tier1`, `anchor_gen2_tier2`) + Lean-4 CA `rsi_paired_gate`.
#   6. `restore-fleet`: Stop `inkling-parent` & tunnel, restore incumbent `vllm_dsv41` on target Spark host.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "inkling2-weight-space-rsi-v1",
    description = "Zero-gradient closed-form Weight-Space RSI (optimizer_updates=0, teacher_calls=0) on Ash-Eriga/Inkling-2-Mini-Thinkingless (NVFP4) vs norm-matched orthogonal causal control",
    created = "2026-12-27T04:32:00Z",
    modified = "2026-12-27T04:32:00Z",
  },
  nodes = [
    L.shell_node 0 "prep-split" 0 0 0,
    L.shell_node 1 "boot-inkling-base" 4 1 0,
    L.shell_node 2 "g0-dev-search" 8 2 0,
    L.shell_node 3 "harvest-and-solve-ws" 12 3 0,
    L.shell_node 4 "publish-ca-and-serve-lora" 16 4 0,
    L.shell_node 5 "dev-preflight-and-eval" 20 5 0,
    L.shell_node 6 "restore-fleet" 24 6 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 20 },
    { source = 21, target = 24 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "W=\"${RSI_INKLING_WS_DIR:-$PWD/data/evidence/inkling2_weight_space_rsi_v1}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" prep-split --ws \"$W\" "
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
      ++ "--gpu-memory-utilization 0.85 --language-model-only --reasoning-parser inkling "
      ++ "--speculative-config '{\\\"method\\\":\\\"dspark\\\",\\\"num_speculative_tokens\\\":7,\\\"draft_sample_method\\\":\\\"probabilistic\\\"}'; "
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
      ++ "if [ -f \"$W/dev_search_summary.json\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" dev-search --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" --model-id inkling-2-mini-thinkingless "
      ++ "--effort minimal --max-tokens 4096 --repair-turns 3 --workers 6 "
      ++ "> \"$W/logs/02-dev-search.out\" 2> \"$W/logs/02-dev-search.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/harvest_out/harvest_receipt.json\" ] && [ -f \"$W/harvest_out/ws_r4_s1p0/treatment/adapter_model.safetensors\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_v1\"; "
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
      ++ "--scales 0.5,1.0,2.0 --max-comp-tokens 96 --effort minimal --max-model-len 8192 && "
      ++ "docker run --rm -v $REM/out:/out --entrypoint chmod vllm/vllm-openai:qwen4 -R a+rX /out\" "
      ++ "> \"$W/logs/03-harvest.out\" 2> \"$W/logs/03-harvest.err\"; "
      ++ "mkdir -p \"$W/harvest_out\"; "
      ++ "rsync -az -e \"ssh -o BatchMode=yes $JOPT\" "
      ++ "\"$H:$REM/out/\" \"$W/harvest_out/\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "if [ -f \"$W/ca_adapters_manifest.json\" ] && curl -sf http://127.0.0.1:18101/v1/models 2>/dev/null | grep -q 'ws_r4_s2p0_ctrl'; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "REM=\"$RH/nemotron-rsi-work/inkling_ws_v1\"; "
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
      ++ "ws_r4_s0p5=/adapters/ws_r4_s0p5/treatment "
      ++ "ws_r4_s0p5_ctrl=/adapters/ws_r4_s0p5/control "
      ++ "ws_r4_s1p0=/adapters/ws_r4_s1p0/treatment "
      ++ "ws_r4_s1p0_ctrl=/adapters/ws_r4_s1p0/control "
      ++ "ws_r4_s2p0=/adapters/ws_r4_s2p0/treatment "
      ++ "ws_r4_s2p0_ctrl=/adapters/ws_r4_s2p0/control; "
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
    L.shell 5 5400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/inkling_weight_space_stage.py\" dev-preflight-and-eval --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" --model-id inkling-2-mini-thinkingless "
      ++ "--effort minimal --max-tokens 4096 --workers 8 --force-eval-best "
      ++ "> \"$W/logs/05-eval.out\" 2> \"$W/logs/05-eval.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "H=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "ssh -o BatchMode=yes $JOPT \"$H\" '"
      ++ "docker rm -f inkling-parent 2>/dev/null || true; "
      ++ "docker start vllm_dsv41 2>/dev/null || true; "
      ++ "docker ps --format \"\\{{.Names\\}} \\{{.Status\\}}\" | grep vllm_dsv41' "
      ++ "> \"$W/logs/06-restore.out\" 2> \"$W/logs/06-restore.err\"; "
      ++ "printf 'inkling2-ws-v1-done'"
    ),
  ],
}
) | L.Workflow
