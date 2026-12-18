#!/usr/bin/env bash
# Manage Nemotron-3.5-Lightning-30B-A3B-BF16 vLLM servers on DGX Spark GB10 hosts.
#
# Hosts (AGENTS.md §5 — NEVER touches linux-host-a, vllm_dsv41, deepseek-mesh-llm, mesh-llm, or qemu):
#   Parent host: gb10-node-1 (192.0.2.10), container nemotron-parent, port 8101
#   Fork host:   gb10-node-2 (192.0.2.11), container nemotron-fork,   port 8102
#
# Usage:
#   scripts/nemotron-serve.sh start-parent [model_dir]
#   scripts/nemotron-serve.sh start-fork <model_dir>
#   scripts/nemotron-serve.sh stop-parent
#   scripts/nemotron-serve.sh stop-fork
#   scripts/nemotron-serve.sh status
#   scripts/nemotron-serve.sh smoke [parent|fork|both]
#   scripts/nemotron-serve.sh wait-ready [parent|fork] [timeout_sec]
#   scripts/nemotron-serve.sh logs [parent|fork] [lines]

set -euo pipefail

PARENT_HOST="${NEMOTRON_PARENT_HOST:-192.0.2.10}"
FORK_HOST="${NEMOTRON_FORK_HOST:-192.0.2.11}"
SSH_USER="${NEMOTRON_SSH_USER:-brittonr}"
SSH_JUMP="${NEMOTRON_SSH_JUMP:-workstation-host}"

PARENT_PORT="${NEMOTRON_PARENT_PORT:-8101}"
FORK_PORT="${NEMOTRON_FORK_PORT:-8102}"
PARENT_CONTAINER="nemotron-parent"
FORK_CONTAINER="nemotron-fork"

DEFAULT_MODEL_DIR="${NEMOTRON_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}"
MODELS_ROOT="${NEMOTRON_MODELS_ROOT:-/workspace/models}"
IMAGE="${NEMOTRON_IMAGE:-vllm/vllm-openai:v0.27.1}"
SERVED_MODEL_NAME="${NEMOTRON_SERVED_NAME:-nemotron-3.5-lightning-30b-a3b-bf16}"

GPU_MEM_UTIL="${NEMOTRON_GPU_MEM_UTIL:-0.72}"
MAX_MODEL_LEN="${NEMOTRON_MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${NEMOTRON_MAX_NUM_SEQS:-16}"
MAMBA_BACKEND="${NEMOTRON_MAMBA_BACKEND:-flashinfer}"
MAMBA_SSM_CACHE_DTYPE="${NEMOTRON_MAMBA_SSM_CACHE_DTYPE:-float16}"
REASONING_PARSER="${NEMOTRON_REASONING_PARSER:-nemotron_v3}"
TOOL_CALL_PARSER="${NEMOTRON_TOOL_CALL_PARSER:-qwen3_coder}"
ENABLE_HOT_LORA="${NEMOTRON_ENABLE_HOT_LORA:-1}"
MAX_LORAS="${NEMOTRON_MAX_LORAS:-8}"
MAX_CPU_LORAS="${NEMOTRON_MAX_CPU_LORAS:-16}"
MAX_LORA_RANK="${NEMOTRON_MAX_LORA_RANK:-16}"
RSI_WORK_ROOT="${NEMOTRON_RSI_WORK_ROOT:-/workspace/nemotron-rsi-work}"
EXTRA_VLLM_ARGS="${NEMOTRON_EXTRA_VLLM_ARGS:-}"

usage() {
  cat <<'EOF'
Usage: scripts/nemotron-serve.sh <command> [args...]

Commands:
  start-parent [model_dir]      Start nemotron-parent on gb10-node-1:8101
  start-fork <model_dir>        Start nemotron-fork on gb10-node-2:8102
  stop-parent                   Stop & remove nemotron-parent on gb10-node-1
  stop-fork                     Stop & remove nemotron-fork on gb10-node-2
  status                        Show container, endpoint, and memory status on both Sparks
  smoke [parent|fork|both]      Run /v1/models + live thinking=false & thinking=true smoke tests
  wait-ready [parent|fork] [s]  Wait for /v1/models HTTP 200 (default timeout: 900s)
  logs [parent|fork] [lines]    Tail container logs (default: parent, 80 lines)

Environment overrides:
  NEMOTRON_IMAGE                Docker image (default: vllm/vllm-openai:v0.27.1)
  NEMOTRON_MODEL_DIR            Default parent model path
  NEMOTRON_MODELS_ROOT          Host models root mounted read-only (default: /workspace/models)
  NEMOTRON_SERVED_NAME          OpenAI served model name (default: nemotron-3.5-lightning-30b-a3b-bf16)
  NEMOTRON_GPU_MEM_UTIL         vLLM --gpu-memory-utilization (default: 0.72)
  NEMOTRON_MAX_MODEL_LEN        vLLM --max-model-len (default: 16384)
  NEMOTRON_MAX_NUM_SEQS         vLLM --max-num-seqs (default: 16)
  NEMOTRON_MAMBA_BACKEND        vLLM --mamba-backend (default: flashinfer)
  NEMOTRON_MAMBA_SSM_CACHE_DTYPE vLLM --mamba-ssm-cache-dtype (default: float16)
  NEMOTRON_ENABLE_HOT_LORA      Enable runtime LoRA hot-swapping 1|0 (default: 1)
  NEMOTRON_MAX_LORAS            vLLM --max-loras GPU slots when hot LoRA enabled (default: 8)
  NEMOTRON_MAX_CPU_LORAS        vLLM --max-cpu-loras CPU LRU slots (default: 16)
  NEMOTRON_MAX_LORA_RANK        vLLM --max-lora-rank when hot LoRA enabled (default: 16)
  NEMOTRON_RSI_WORK_ROOT        Host LoRA adapter root mounted ro (default: /workspace/nemotron-rsi-work)
  NEMOTRON_EXTRA_VLLM_ARGS      Extra flags appended to vllm serve
  NEMOTRON_SSH_JUMP             SSH ProxyJump host (default: workstation-host; "" for direct)
EOF
}

ssh_run() {
  local host="$1"
  shift
  local local_ips
  local_ips="$(hostname -I 2>/dev/null || true)"
  if [[ "$host" == "localhost" || "$host" == "127.0.0.1" || " ${local_ips} " == *" ${host} "* ]]; then
    "$@"
    return $?
  fi
  local opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
  if [[ -n "$SSH_JUMP" ]]; then
    opts+=(-J "$SSH_JUMP")
  fi
  local remote_cmd=""
  local arg
  for arg in "$@"; do
    remote_cmd+="$(printf '%q ' "$arg")"
  done
  ssh "${opts[@]}" "${SSH_USER}@${host}" "$remote_cmd"
}

start_server() {
  local role="$1"
  local host="$2"
  local container="$3"
  local port="$4"
  local model_dir="$5"

  if [[ -z "$model_dir" ]]; then
    echo "ERROR: model_dir is required for ${role}" >&2
    exit 2
  fi
  if [[ "$container" != "$PARENT_CONTAINER" && "$container" != "$FORK_CONTAINER" ]]; then
    echo "ERROR: refusing to manage unexpected container name: ${container}" >&2
    exit 2
  fi

  local mount_args=(-v "${MODELS_ROOT}:${MODELS_ROOT}:ro")
  if [[ "$model_dir" != "${MODELS_ROOT}"/* && "$model_dir" != "${MODELS_ROOT}" ]]; then
    mount_args+=(-v "${model_dir}:${model_dir}:ro")
  fi

  echo "[nemotron-serve] Starting ${container} on ${host}:${port}"
  echo "  image=${IMAGE}"
  echo "  model=${model_dir}"
  echo "  served_name=${SERVED_MODEL_NAME} gpu_mem_util=${GPU_MEM_UTIL} max_model_len=${MAX_MODEL_LEN} mamba_backend=${MAMBA_BACKEND} hot_lora=${ENABLE_HOT_LORA} max_loras=${MAX_LORAS} max_cpu_loras=${MAX_CPU_LORAS} max_lora_rank=${MAX_LORA_RANK}"

  ssh_run "$host" bash -s -- \
    "$container" "$port" "$model_dir" "$MODELS_ROOT" "$IMAGE" "$SERVED_MODEL_NAME" \
    "$GPU_MEM_UTIL" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$MAMBA_BACKEND" \
    "$MAMBA_SSM_CACHE_DTYPE" "$REASONING_PARSER" "$TOOL_CALL_PARSER" "$EXTRA_VLLM_ARGS" \
    "$ENABLE_HOT_LORA" "$MAX_LORAS" "$MAX_CPU_LORAS" "$MAX_LORA_RANK" "$RSI_WORK_ROOT" <<'REMOTE_EOF'
set -euo pipefail
container="$1"
port="$2"
model_dir="$3"
models_root="$4"
image="$5"
served_name="$6"
gpu_mem_util="$7"
max_model_len="$8"
max_num_seqs="$9"
mamba_backend="${10}"
mamba_ssm_cache_dtype="${11}"
reasoning_parser="${12}"
tool_call_parser="${13}"
extra_args="${14:-}"
enable_hot_lora="${15:-0}"
max_loras="${16:-8}"
max_cpu_loras="${17:-16}"
max_lora_rank="${18:-16}"
rsi_work_root="${19:-/workspace/nemotron-rsi-work}"

if [[ ! -d "$model_dir" ]]; then
  echo "ERROR: model_dir does not exist on $(hostname): ${model_dir}" >&2
  exit 1
fi
if [[ ! -f "${model_dir}/config.json" ]]; then
  echo "ERROR: config.json missing in ${model_dir}" >&2
  exit 1
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "[nemotron-serve] Pulling ${image} on $(hostname)..."
  docker pull "$image"
fi

# Stop/remove ONLY our own named container (never touch vllm_dsv41 or other services)
if docker ps -a --format '{{.Names}}' | grep -qx "$container"; then
  echo "[nemotron-serve] Removing existing ${container}..."
  docker rm -f "$container" >/dev/null
fi

mkdir -p "${HOME}/.cache/vllm" "${HOME}/.cache/flashinfer" "${rsi_work_root}"

mount_opts=(-v "${models_root}:${models_root}:ro" -v "${rsi_work_root}:${rsi_work_root}:ro" -v "${HOME}/.cache/vllm:/root/.cache/vllm" -v "${HOME}/.cache/flashinfer:/root/.cache/flashinfer")
if [[ "$model_dir" != "${models_root}"/* && "$model_dir" != "${models_root}" ]]; then
  mount_opts+=(-v "${model_dir}:${model_dir}:ro")
fi

vllm_cmd=(
  --model "$model_dir"
  --served-model-name "$served_name"
  --host 0.0.0.0
  --port "$port"
  --dtype bfloat16
  --gpu-memory-utilization "$gpu_mem_util"
  --max-model-len "$max_model_len"
  --max-num-seqs "$max_num_seqs"
  --mamba-backend "$mamba_backend"
  --mamba-ssm-cache-dtype "$mamba_ssm_cache_dtype"
  --enable-prefix-caching
  --reasoning-parser "$reasoning_parser"
  --tool-call-parser "$tool_call_parser"
  --enable-auto-tool-choice
)

env_opts=(
  -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1
  -e VLLM_USAGE_STATS_DISABLED=1
)

if [[ "$enable_hot_lora" == "1" ]]; then
  env_opts+=(-e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True -e VLLM_SERVER_DEV_MODE=1)
  vllm_cmd+=(--enable-lora --max-loras "$max_loras" --max-cpu-loras "$max_cpu_loras" --max-lora-rank "$max_lora_rank")
fi

if [[ -n "$extra_args" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($extra_args)
  vllm_cmd+=("${extra_arr[@]}")
fi

docker run -d \
  --name "$container" \
  --device nvidia.com/gpu=all \
  --ipc=host \
  -p "${port}:${port}" \
  "${env_opts[@]}" \
  "${mount_opts[@]}" \
  "$image" \
  "${vllm_cmd[@]}"

docker ps --filter "name=^/${container}$" --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
REMOTE_EOF
}

stop_server() {
  local host="$1"
  local container="$2"
  if [[ "$container" != "$PARENT_CONTAINER" && "$container" != "$FORK_CONTAINER" ]]; then
    echo "ERROR: refusing to stop unexpected container name: ${container}" >&2
    exit 2
  fi
  echo "[nemotron-serve] Stopping ${container} on ${host}..."
  ssh_run "$host" bash -lc "if docker ps -a --format '{{.Names}}' | grep -qx '${container}'; then docker rm -f '${container}'; else echo '${container} not present'; fi"
}

wait_ready() {
  local role="$1"
  local timeout_sec="${2:-900}"
  local host port container
  if [[ "$role" == "parent" ]]; then
    host="$PARENT_HOST"; port="$PARENT_PORT"; container="$PARENT_CONTAINER"
  elif [[ "$role" == "fork" ]]; then
    host="$FORK_HOST"; port="$FORK_PORT"; container="$FORK_CONTAINER"
  else
    echo "ERROR: wait-ready role must be parent or fork" >&2
    exit 2
  fi

  echo "[nemotron-serve] Waiting up to ${timeout_sec}s for ${container} (${host}:${port}/v1/models)..."
  ssh_run "$host" bash -s -- "$container" "$port" "$timeout_sec" <<'REMOTE_EOF'
set -euo pipefail
container="$1"
port="$2"
timeout_sec="$3"
deadline=$((SECONDS + timeout_sec))

while (( SECONDS < deadline )); do
  state="$(docker inspect -f '{{.State.Status}}' "$container" 2>/dev/null || echo missing)"
  if [[ "$state" != "running" ]]; then
    echo "ERROR: container ${container} is not running (state=${state}). Last 40 log lines:" >&2
    docker logs --tail 40 "$container" 2>&1 >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 5 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
    echo "[nemotron-serve] READY: ${container} responding on 127.0.0.1:${port}/v1/models"
    curl -fsS "http://127.0.0.1:${port}/v1/models"
    echo ""
    exit 0
  fi
  sleep 3
done

echo "ERROR: timed out after ${timeout_sec}s waiting for ${container}. Last 40 log lines:" >&2
docker logs --tail 40 "$container" 2>&1 >&2 || true
exit 1
REMOTE_EOF
}

show_status_one() {
  local label="$1"
  local host="$2"
  local container="$3"
  local port="$4"
  echo "=== ${label} (${host}:${port}, container=${container}) ==="
  ssh_run "$host" bash -s -- "$container" "$port" <<'REMOTE_EOF'
set -euo pipefail
container="$1"
port="$2"
echo "Host: $(hostname) | $(free -h | awk '/^Mem:/ {printf "Mem used=%s avail=%s total=%s", $3, $7, $2}')"
docker ps -a --filter "name=^/${container}$" --format 'Container: {{.Names}} | Image: {{.Image}} | Status: {{.Status}} | Ports: {{.Ports}}' | sed '/^$/d' || true
if ! docker ps -a --format '{{.Names}}' | grep -qx "$container"; then
  echo "Container: ${container} (not created)"
fi
if curl -fsS --max-time 3 "http://127.0.0.1:${port}/v1/models" >/tmp/.nemotron_models_$$ 2>/dev/null; then
  echo "HTTP /v1/models: OK -> $(cat /tmp/.nemotron_models_$$)"
  rm -f /tmp/.nemotron_models_$$
else
  echo "HTTP /v1/models: DOWN"
  rm -f /tmp/.nemotron_models_$$
fi
REMOTE_EOF
}

run_smoke_one() {
  local label="$1"
  local host="$2"
  local container="$3"
  local port="$4"
  echo "=== SMOKE TEST: ${label} (${host}:${port}, container=${container}) ==="
  ssh_run "$host" python3 - "$port" "$SERVED_MODEL_NAME" <<'PYEOF'
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
default_model = sys.argv[2]
base = f"http://127.0.0.1:{port}"

with urllib.request.urlopen(f"{base}/v1/models", timeout=15) as resp:
    models_data = json.loads(resp.read().decode("utf-8"))

model_ids = [m["id"] for m in models_data.get("data", [])]
assert model_ids, f"No models returned from /v1/models: {models_data}"
model = default_model if default_model in model_ids else model_ids[0]
print(f"[smoke] /v1/models OK: {model_ids} (using {model})", flush=True)


def run_prompt(name: str, enable_thinking: bool, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    choice = body["choices"][0]
    msg = choice["message"]
    usage = body.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    tps = comp_toks / dt if dt > 0 else 0.0
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    result = {
        "mode": name,
        "enable_thinking": enable_thinking,
        "finish_reason": choice.get("finish_reason"),
        "latency_s": round(dt, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_per_sec": round(tps, 2),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "reasoning_preview": reasoning[:160].replace("\n", "\\n"),
        "content_preview": content[:200].replace("\n", "\\n"),
    }
    print(json.dumps(result, indent=2), flush=True)
    assert comp_toks > 0, f"{name}: zero completion tokens"
    assert content.strip(), f"{name}: empty assistant content"
    if enable_thinking:
        assert reasoning.strip(), f"{name}: expected non-empty reasoning field with --reasoning-parser nemotron_v3"
    return result


run_prompt(
    "no_thinking",
    False,
    "Reply with the exact integer result of 17 * 23 and nothing else.",
    64,
)
run_prompt(
    "with_thinking",
    True,
    "Compute (19 * 24) - 56 step by step, then state the final integer.",
    512,
)
print("[smoke] ALL SMOKE CHECKS PASSED", flush=True)
PYEOF
}

cmd="${1:-}"
shift || true

case "$cmd" in
  start-parent)
    model_dir="${1:-$DEFAULT_MODEL_DIR}"
    start_server "parent" "$PARENT_HOST" "$PARENT_CONTAINER" "$PARENT_PORT" "$model_dir"
    ;;
  start-fork)
    if [[ $# -lt 1 || -z "${1:-}" ]]; then
      echo "ERROR: start-fork requires <model_dir>" >&2
      usage >&2
      exit 2
    fi
    start_server "fork" "$FORK_HOST" "$FORK_CONTAINER" "$FORK_PORT" "$1"
    ;;
  stop-parent)
    stop_server "$PARENT_HOST" "$PARENT_CONTAINER"
    ;;
  stop-fork)
    stop_server "$FORK_HOST" "$FORK_CONTAINER"
    ;;
  status)
    show_status_one "PARENT (gb10-node-1)" "$PARENT_HOST" "$PARENT_CONTAINER" "$PARENT_PORT"
    show_status_one "FORK   (gb10-node-2)" "$FORK_HOST" "$FORK_CONTAINER" "$FORK_PORT"
    ;;
  wait-ready)
    wait_ready "${1:-parent}" "${2:-900}"
    ;;
  smoke)
    target="${1:-parent}"
    case "$target" in
      parent)
        run_smoke_one "PARENT (gb10-node-1)" "$PARENT_HOST" "$PARENT_CONTAINER" "$PARENT_PORT"
        ;;
      fork)
        run_smoke_one "FORK (gb10-node-2)" "$FORK_HOST" "$FORK_CONTAINER" "$FORK_PORT"
        ;;
      both)
        run_smoke_one "PARENT (gb10-node-1)" "$PARENT_HOST" "$PARENT_CONTAINER" "$PARENT_PORT"
        run_smoke_one "FORK (gb10-node-2)" "$FORK_HOST" "$FORK_CONTAINER" "$FORK_PORT"
        ;;
      *)
        echo "ERROR: smoke target must be parent, fork, or both" >&2
        exit 2
        ;;
    esac
    ;;
  logs)
    target="${1:-parent}"
    lines="${2:-80}"
    if [[ "$target" == "parent" ]]; then
      ssh_run "$PARENT_HOST" docker logs --tail "${lines}" "${PARENT_CONTAINER}"
    elif [[ "$target" == "fork" ]]; then
      ssh_run "$FORK_HOST" docker logs --tail "${lines}" "${FORK_CONTAINER}"
    else
      echo "ERROR: logs target must be parent or fork" >&2
      exit 2
    fi
    ;;
  -h|--help|"")
    usage
    [[ -n "$cmd" ]] && exit 0 || exit 2
    ;;
  *)
    echo "ERROR: unknown command: ${cmd}" >&2
    usage >&2
    exit 2
    ;;
esac
