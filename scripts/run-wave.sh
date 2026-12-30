#!/usr/bin/env bash
# [DEPRECATED FOR NEW RUNS — Lattice-First Mandate (AGENTS.md §0, docs/LATTICE_FIRST_RUNBOOK.md)]
# Use typed Lattice Nickel DAGs (`workflows/open_ended_meta_rsi_campaign.ncl`,
# `workflows/open_ended_meta_rsi_3spark.ncl`, `workflows/mneme-epistemic-audit.ncl`)
# instead of this historical Wave W7 bash runner.
#
# Standardized 3-Spark DGX GB10 RSI Wave Orchestrator (AGENTS.md §5 & §7).
#
# Manages clean single-build binary distribution, isolated `systemd-run --user`
# stage execution (zero shell-quoting bugs), and full Wave W7+ multi-Spark chains.
#
# Usage:
#   scripts/run-wave.sh build-distribute [--profile release-fast|release]
#   scripts/run-wave.sh run-stage <host> <runtime_max_secs> <out_json_on_host> [--profile release-fast|release] [--bin <path>] [--allow-stage-fail] -- <rsi-run-subcmd-and-args...>
#   scripts/run-wave.sh run-w7-chain <wave_run_dir> <spec_json> [--profile release-fast|release] [--local-evidence-dir <dir>] [--skip-build]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REMOTE_REPO_DIR="/workspace/git/rwkv-clm"

SPARK_HOSTS=("gb10-node-3" "gb10-node-2" "gb10-node-1")
PRIMARY_HOST="gb10-node-3"

CLEANUP_DIRS=()
cleanup_all() {
  local d
  for d in "${CLEANUP_DIRS[@]:-}"; do
    if [[ -n "$d" && -d "$d" ]]; then
      rm -rf "$d"
    fi
  done
}
trap cleanup_all EXIT

make_temp_dir() {
  local prefix="$1"
  local _out_var="$2"
  local d
  d="$(mktemp -d "/tmp/${prefix}_XXXXXX")"
  CLEANUP_DIRS+=("$d")
  printf -v "$_out_var" '%s' "$d"
}

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/run-wave.sh build-distribute [--profile release-fast|release]
  scripts/run-wave.sh run-stage <host> <runtime_max_secs> <out_json_on_host> [--profile release-fast|release] [--bin <path>] [--allow-stage-fail] -- <rsi-run-subcmd-and-args...>
  scripts/run-wave.sh run-w7-chain <wave_run_dir> <spec_json> [--profile release-fast|release] [--local-evidence-dir <dir>] [--skip-build]

Hosts:
  gb10-node-3                 Direct SSH
  gb10-node-2 (192.0.2.11) Via -J workstation-host
  gb10-node-1 (192.0.2.10) Via -J workstation-host
EOF
  exit 2
}

die() {
  echo "[run-wave] ERROR: $*" >&2
  exit 1
}

# Resolve friendly Spark host name or IP to SSH target + ProxyJump options.
# Sets globals: HOST_CANON, HOST_ADDR, SSH_OPTS (array), SCP_OPTS (array).
resolve_host() {
  local raw="$1"
  case "$raw" in
    gb10-node-3)
      HOST_CANON="gb10-node-3"
      HOST_ADDR="gb10-node-3"
      SSH_OPTS=()
      SCP_OPTS=()
      ;;
    gb10-node-2|192.0.2.11)
      HOST_CANON="gb10-node-2"
      HOST_ADDR="192.0.2.11"
      SSH_OPTS=(-J workstation-host)
      SCP_OPTS=(-o ProxyJump=workstation-host)
      ;;
    gb10-node-1|192.0.2.10)
      HOST_CANON="gb10-node-1"
      HOST_ADDR="192.0.2.10"
      SSH_OPTS=(-J workstation-host)
      SCP_OPTS=(-o ProxyJump=workstation-host)
      ;;
    *)
      die "Unknown Spark host: '$raw' (expected gb10-node-3, gb10-node-2/192.0.2.11, or gb10-node-1/192.0.2.10)"
      ;;
  esac
}

bin_rel_for_profile() {
  local profile="$1"
  case "$profile" in
    release-fast) echo "target/release-fast/rsi-run" ;;
    release)      echo "target/release/rsi-run" ;;
    *)            die "Unsupported profile '$profile' (expected release-fast or release)" ;;
  esac
}

ssh_run() {
  local host="$1"
  shift
  resolve_host "$host"
  ssh "${SSH_OPTS[@]}" "$HOST_ADDR" "$@"
}

scp_to() {
  local local_path="$1"
  local host="$2"
  local remote_path="$3"
  resolve_host "$host"
  scp -q "${SCP_OPTS[@]}" "$local_path" "${HOST_ADDR}:${remote_path}"
}

scp_from() {
  local host="$1"
  local remote_path="$2"
  local local_path="$3"
  resolve_host "$host"
  scp -q "${SCP_OPTS[@]}" "${HOST_ADDR}:${remote_path}" "$local_path"
}

remote_sha256() {
  local host="$1"
  local remote_path="$2"
  ssh_run "$host" "sha256sum '${remote_path}' | awk '{print \$1}'"
}

# Sync a local git HEAD commit cleanly to a Spark host via direct linux-host-b -> Spark push.
sync_head_to_host() {
  local host="$1"
  local head_sha="$2"
  resolve_host "$host"

  echo "[build-distribute] Syncing HEAD ${head_sha:0:12} -> ${HOST_CANON}..."
  if [[ ${#SSH_OPTS[@]} -eq 0 ]]; then
    git -C "$REPO_ROOT" push -q -f "ssh://${HOST_ADDR}${REMOTE_REPO_DIR}" "${head_sha}:refs/heads/w6-sync"
  else
    GIT_SSH_COMMAND="ssh ${SSH_OPTS[*]}" git -C "$REPO_ROOT" push -q -f "ssh://${HOST_ADDR}${REMOTE_REPO_DIR}" "${head_sha}:refs/heads/w6-sync"
  fi
  ssh_run "$host" "bash -s -- '${REMOTE_REPO_DIR}' '${head_sha}'" <<'EOF'
set -euo pipefail
REPO_DIR="$1"
TARGET_HEAD="$2"
cd "$REPO_DIR"
DIRTY="$(git status --porcelain)"
if [[ -n "$DIRTY" ]]; then
  echo "FAIL: dirty git tree on $(hostname): cannot sync cleanly" >&2
  exit 10
fi
git checkout -q -B main w6-sync
CUR_HEAD="$(git rev-parse HEAD)"
if [[ "$CUR_HEAD" != "$TARGET_HEAD" ]]; then
  echo "FAIL: expected ${TARGET_HEAD}, got ${CUR_HEAD}" >&2
  exit 11
fi
echo "  $(hostname): synced cleanly to ${CUR_HEAD:0:12}"
EOF
}

cmd_build_distribute() {
  local profile="release-fast"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --profile)
        [[ $# -ge 2 ]] || die "--profile requires an argument"
        profile="$2"
        shift 2
        ;;
      -h|--help)
        usage
        ;;
      *)
        die "Unknown build-distribute argument: $1"
        ;;
    esac
  done

  local bin_rel
  bin_rel="$(bin_rel_for_profile "$profile")"
  local head_local
  head_local="$(git -C "$REPO_ROOT" rev-parse HEAD)"
  local local_dirty
  local_dirty="$(git -C "$REPO_ROOT" status --porcelain)"
  if [[ -n "$local_dirty" ]]; then
    die "Local working tree at ${REPO_ROOT} is dirty. Commit or stash changes before build-distribute."
  fi

  local tmp_dir=""
  make_temp_dir run_wave_dist tmp_dir

  # 1. Sync HEAD to all 3 Sparks.
  for h in "${SPARK_HOSTS[@]}"; do
    sync_head_to_host "$h" "$head_local"
  done

  # 2. Pre-build 3-Spark preflight verification.
  echo "[build-distribute] Running scripts/spark-preflight.sh across all 3 Sparks..."
  (cd "$REPO_ROOT" && bash scripts/spark-preflight.sh)

  # 3. Build `rsi-run` ONCE on gb10-node-3 with CUDA enabled.
  echo "[build-distribute] Building rsi-run ONCE on ${PRIMARY_HOST} (--profile ${profile} --features cuda)..."
  ssh_run "$PRIMARY_HOST" "bash -s -- '${REMOTE_REPO_DIR}' '${profile}' '${bin_rel}'" <<'EOF'
set -euo pipefail
REPO_DIR="$1"
PROFILE="$2"
BIN_REL="$3"
cd "$REPO_DIR"
source scripts/spark-env.sh
T0=$(date +%s)
systemd-run --user --wait --collect --pipe \
  --working-directory="$REPO_DIR" \
  -p MemoryMax=48G -p MemorySwapMax=0 -p RuntimeMaxSec=1800 \
  --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
  --setenv=PATH="${PATH}" \
  cargo build --profile "${PROFILE}" --features cuda --bin rsi-run
T1=$(date +%s)
if [[ ! -x "$BIN_REL" ]]; then
  echo "FAIL: built binary missing at $BIN_REL" >&2
  exit 1
fi
BIN_SHA="$(sha256sum "$BIN_REL" | awk '{print $1}')"
echo "[build-distribute] Built ${BIN_REL} on $(hostname) in $((T1 - T0))s | binary_sha256=${BIN_SHA}"
EOF

  local bin_sha
  bin_sha="$(remote_sha256 "$PRIMARY_HOST" "${REMOTE_REPO_DIR}/${bin_rel}")"
  [[ "${#bin_sha}" -eq 64 ]] || die "Invalid binary_sha256 from ${PRIMARY_HOST}: '${bin_sha}'"

  # 4. Pull built binary to local staging, verify SHA-256, and atomically distribute to peer Sparks.
  local staged_bin="${tmp_dir}/rsi-run"
  echo "[build-distribute] Staging binary from ${PRIMARY_HOST} (sha256=${bin_sha:0:16}...)..."
  scp_from "$PRIMARY_HOST" "${REMOTE_REPO_DIR}/${bin_rel}" "$staged_bin"
  local staged_sha
  staged_sha="$(sha256sum "$staged_bin" | awk '{print $1}')"
  [[ "$staged_sha" == "$bin_sha" ]] || die "Staged binary SHA mismatch (${staged_sha} != ${bin_sha})"

  local bin_dir
  bin_dir="$(dirname "${REMOTE_REPO_DIR}/${bin_rel}")"
  for h in "gb10-node-2" "gb10-node-1"; do
    echo "[build-distribute] Distributing bit-identical binary -> ${h}:${bin_rel}..."
    ssh_run "$h" "mkdir -p '${bin_dir}'"
    local remote_tmp="${REMOTE_REPO_DIR}/${bin_rel}.tmp.$$"
    scp_to "$staged_bin" "$h" "$remote_tmp"
    ssh_run "$h" "chmod +x '${remote_tmp}' && mv -f '${remote_tmp}' '${REMOTE_REPO_DIR}/${bin_rel}'"
  done

  # 5. Re-verify preflight WITH --bin and assert bit-identical binary_sha256 across all 3 Sparks.
  echo "[build-distribute] Re-verifying scripts/spark-preflight.sh --bin ${bin_rel}..."
  local preflight_out
  preflight_out="$(cd "$REPO_ROOT" && bash scripts/spark-preflight.sh --bin "$bin_rel")"
  echo "$preflight_out"

  local matched_count
  matched_count="$(printf '%s\n' "$preflight_out" | grep -c "bin_sha256=${bin_sha}" || true)"
  if [[ "$matched_count" -ne 3 ]]; then
    die "Expected 3/3 Sparks with bin_sha256=${bin_sha}, observed ${matched_count}/3!"
  fi

  echo "[build-distribute] PASS profile=${profile} bin=${bin_rel} head=${head_local:0:12} binary_sha256=${bin_sha} hosts=3/3"
}

cmd_run_stage() {
  [[ $# -ge 4 ]] || usage
  local host="$1"
  local runtime_max_secs="$2"
  local out_json="$3"
  shift 3

  local profile="release-fast"
  local bin_rel=""
  local allow_stage_fail=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --profile)
        [[ $# -ge 2 ]] || die "--profile requires an argument"
        profile="$2"
        shift 2
        ;;
      --bin)
        [[ $# -ge 2 ]] || die "--bin requires an argument"
        bin_rel="$2"
        shift 2
        ;;
      --allow-stage-fail)
        allow_stage_fail=1
        shift
        ;;
      --)
        shift
        break
        ;;
      *)
        die "Unknown run-stage option '$1' (remember '--' before rsi-run subcommand)"
        ;;
    esac
  done

  [[ $# -ge 1 ]] || die "run-stage requires <rsi-run-subcmd-and-args...> after '--'"
  [[ "$runtime_max_secs" =~ ^[0-9]+$ ]] || die "runtime_max_secs must be an integer, got '${runtime_max_secs}'"

  if [[ -z "$bin_rel" ]]; then
    bin_rel="$(bin_rel_for_profile "$profile")"
  fi

  resolve_host "$host"

  # Encode all stage invocation parameters as base64 JSON -> ZERO shell-quoting bugs across SSH!
  local payload_b64
  payload_b64="$(python3 - "$HOST_CANON" "$runtime_max_secs" "$out_json" "$bin_rel" "$allow_stage_fail" "$REMOTE_REPO_DIR" "$@" <<'PY'
import base64, json, sys
payload = {
    "host": sys.argv[1],
    "runtime_max_secs": int(sys.argv[2]),
    "out_json": sys.argv[3],
    "bin_rel": sys.argv[4],
    "allow_stage_fail": bool(int(sys.argv[5])),
    "repo_dir": sys.argv[6],
    "args": sys.argv[7:],
}
print(base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"))
PY
)"

  ssh "${SSH_OPTS[@]}" "$HOST_ADDR" "bash -s -- '${payload_b64}'" <<'EOF'
set -euo pipefail
PAYLOAD_B64="$1"
cd /workspace/git/rwkv-clm
source scripts/spark-env.sh
python3 - "$PAYLOAD_B64" <<'PY'
import base64
import json
import os
import subprocess
import sys

cfg = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
repo_dir = cfg["repo_dir"]
bin_rel = cfg["bin_rel"]
bin_abs = bin_rel if os.path.isabs(bin_rel) else os.path.join(repo_dir, bin_rel)
out_json = cfg["out_json"]
out_abs = out_json if os.path.isabs(out_json) else os.path.join(repo_dir, out_json)

if not (os.path.isfile(bin_abs) and os.access(bin_abs, os.X_OK)):
    print(f"[run-stage] FAIL host={cfg['host']} missing executable {bin_abs}", file=sys.stderr)
    sys.exit(2)

out_parent = os.path.dirname(out_abs)
if out_parent:
    os.makedirs(out_parent, exist_ok=True)

cmd = [
    "systemd-run",
    "--user",
    "--wait",
    "--collect",
    "--pipe",
    f"--working-directory={repo_dir}",
    "-p", "MemoryMax=48G",
    "-p", "MemorySwapMax=0",
    "-p", "PrivateNetwork=yes",
    "-p", f"RuntimeMaxSec={cfg['runtime_max_secs']}",
    f"--setenv=LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}",
    f"--setenv=PATH={os.environ.get('PATH', '')}",
    bin_abs,
    *cfg["args"],
]

proc = subprocess.run(cmd, check=False)
if proc.returncode != 0:
    print(
        f"[run-stage] FAIL host={cfg['host']} subcmd={cfg['args'][0]} exit_code={proc.returncode} out={out_json}",
        file=sys.stderr,
    )
    sys.exit(proc.returncode)

if not os.path.isfile(out_abs):
    print(f"[run-stage] FAIL host={cfg['host']} expected receipt not written: {out_abs}", file=sys.stderr)
    sys.exit(3)

with open(out_abs, "r", encoding="utf-8") as fh:
    doc = json.load(fh)

fmt = doc.get("format", "")
if isinstance(doc.get("receipt"), dict):
    r = doc["receipt"]
    stage = r.get("stage", "unknown")
    passed = bool(r.get("stage_passed", False))
    launch_ok = bool(r.get("within_launch_gate", False))
    gpu_s = float(r.get("stage_active_gpu_secs", 0.0))
    wrk_s = float(r.get("stage_total_worker_secs", 0.0))
    cum_dev = float(r.get("cumulative_dev_worker_secs", 0.0))
    cum_val = float(r.get("cumulative_val_worker_secs", 0.0))
    validity = doc.get("run_validity", doc.get("verdict", {}).get("run_validity", "n/a"))
    decision = doc.get("final_decision", doc.get("status", "n/a"))
    print(
        f"[run-stage] host={cfg['host']} stage={stage} stage_passed={passed} "
        f"launch_gate={launch_ok} gpu={gpu_s:.1f}s worker={wrk_s:.1f}s "
        f"cum_dev={cum_dev:.1f}s cum_val={cum_val:.1f}s validity={validity} "
        f"decision={decision} out={out_json}"
    )
    if not passed and not cfg["allow_stage_fail"]:
        print(f"[run-stage] FAIL host={cfg['host']} stage={stage} stage_passed=False", file=sys.stderr)
        sys.exit(4)
elif fmt.startswith("rwkv-clm-wave-w7-stage2a-shard/"):
    idx = doc.get("shard_idx", "?")
    g0_s = int(doc.get("g0_solved", 0))
    g0_t = int(doc.get("g0_total", 0))
    gpu_s = float(doc.get("active_gpu_secs", 0.0))
    wrk_s = float(doc.get("total_worker_secs", 0.0))
    print(
        f"[run-stage] host={cfg['host']} stage=stage2a-shard{idx} g0={g0_s}/{g0_t} "
        f"gpu={gpu_s:.1f}s worker={wrk_s:.1f}s out={out_json}"
    )
    if g0_t <= 0 or (g0_s == 0 and not cfg["allow_stage_fail"]):
        print(
            f"[run-stage] FAIL host={cfg['host']} shard={idx} suspect zero G0 solves ({g0_s}/{g0_t})",
            file=sys.stderr,
        )
        sys.exit(4)
else:
    print(f"[run-stage] host={cfg['host']} format={fmt} out={out_json}")
PY
EOF
}

cmd_run_w7_chain() {
  [[ $# -ge 2 ]] || usage
  local wave_run_dir="$1"
  local spec_json="$2"
  shift 2

  local profile="release-fast"
  local local_evidence_dir=""
  local skip_build=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --profile)
        [[ $# -ge 2 ]] || die "--profile requires an argument"
        profile="$2"
        shift 2
        ;;
      --local-evidence-dir)
        [[ $# -ge 2 ]] || die "--local-evidence-dir requires an argument"
        local_evidence_dir="$2"
        shift 2
        ;;
      --skip-build)
        skip_build=1
        shift
        ;;
      -h|--help)
        usage
        ;;
      *)
        die "Unknown run-w7-chain argument: $1"
        ;;
    esac
  done

  local wave_run_name
  wave_run_name="$(basename "$wave_run_dir")"
  if [[ -z "$local_evidence_dir" ]]; then
    local_evidence_dir="${REPO_ROOT}/data/evidence/${wave_run_name}"
  fi

  local bin_rel
  bin_rel="$(bin_rel_for_profile "$profile")"

  local spec_local="$spec_json"
  if [[ ! -f "$spec_local" && -f "${REPO_ROOT}/${spec_json}" ]]; then
    spec_local="${REPO_ROOT}/${spec_json}"
  fi
  [[ -f "$spec_local" ]] || die "Spec JSON not found: ${spec_json}"

  local tmp_dir=""
  make_temp_dir run_wave_w7 tmp_dir

  # 0. Build & distribute bit-identical binary across all 3 Sparks.
  if [[ "$skip_build" -eq 0 ]]; then
    cmd_build_distribute --profile "$profile"
  else
    echo "[run-w7-chain] --skip-build set; verifying preflight --bin ${bin_rel}..."
    (cd "$REPO_ROOT" && bash scripts/spark-preflight.sh --bin "$bin_rel")
  fi

  # Ensure remote wave run directory exists on all 3 Sparks.
  for h in "${SPARK_HOSTS[@]}"; do
    ssh_run "$h" "mkdir -p '${wave_run_dir}'"
  done

  # 1. Stage 1a-DEV (CPU hygiene + kill controls on DEV_TRAIN 256)
  echo "[run-w7-chain] === Stage 1a-DEV (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 600 "${wave_run_dir}/stage1a_dev.json" --bin "$bin_rel" -- \
    wave-w7-stage1a-dev --enable-experiment \
    --spec "$spec_json" \
    --out "${wave_run_dir}/stage1a_dev.json"

  # 2. Stage 1b-1 (G0 live smoke <=90s GPU + positive control)
  echo "[run-w7-chain] === Stage 1b-1 (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 300 "${wave_run_dir}/stage1b1.json" --bin "$bin_rel" -- \
    wave-w7-stage1b1 --enable-experiment \
    --spec "$spec_json" \
    --stage1a-dev-receipt "${wave_run_dir}/stage1a_dev.json" \
    --out "${wave_run_dir}/stage1b1.json"

  # 3. Stage 1b-2 (OOF_200 floor + 16-seed canary + 4-step smoke merge + bit-exact 16+8 reload parity)
  echo "[run-w7-chain] === Stage 1b-2 (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 900 "${wave_run_dir}/stage1b2.json" --bin "$bin_rel" -- \
    wave-w7-stage1b2 --enable-experiment \
    --spec "$spec_json" \
    --stage1b1-receipt "${wave_run_dir}/stage1b1.json" \
    --work-dir "${wave_run_dir}/stage1b2_work" \
    --out "${wave_run_dir}/stage1b2.json"

  # 4. Stage 1c (CALIB_64 G0 + 3-round repair + distinctness N=64 + DEV 1.15x launch gate)
  echo "[run-w7-chain] === Stage 1c (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 1800 "${wave_run_dir}/stage1c.json" --bin "$bin_rel" -- \
    wave-w7-stage1c --enable-experiment \
    --spec "$spec_json" \
    --stage1b2-receipt "${wave_run_dir}/stage1b2.json" \
    --out "${wave_run_dir}/stage1c.json"

  # 5. Sync stage1c.json bit-identically from gb10-node-3 -> gb10-node-2 & gb10-node-1.
  echo "[run-w7-chain] === Syncing stage1c.json to all 3 Sparks ==="
  local stage1c_local="${tmp_dir}/stage1c.json"
  scp_from "$PRIMARY_HOST" "${wave_run_dir}/stage1c.json" "$stage1c_local"
  local stage1c_sha
  stage1c_sha="$(sha256sum "$stage1c_local" | awk '{print $1}')"
  for h in "gb10-node-2" "gb10-node-1"; do
    scp_to "$stage1c_local" "$h" "${wave_run_dir}/stage1c.json"
    local peer_sha
    peer_sha="$(remote_sha256 "$h" "${wave_run_dir}/stage1c.json")"
    [[ "$peer_sha" == "$stage1c_sha" ]] || die "stage1c.json SHA mismatch on ${h} (${peer_sha} != ${stage1c_sha})"
  done
  echo "[run-w7-chain] stage1c.json synced (sha256=${stage1c_sha:0:16}...) across 3/3 Sparks."

  # 6. Run Stage 2a Shards 0/1/2 IN PARALLEL across all 3 Sparks!
  echo "[run-w7-chain] === Stage 2a Shards 0/1/2 (PARALLEL across gb10-node-3, gb10-node-2, gb10-node-1) ==="
  cmd_run_stage "gb10-node-3" 3600 "${wave_run_dir}/stage2a_shard0.json" --bin "$bin_rel" -- \
    wave-w7-stage2a --enable-experiment \
    --spec "$spec_json" \
    --stage1c-receipt "${wave_run_dir}/stage1c.json" \
    --shard-idx 0 --num-shards 3 \
    --out "${wave_run_dir}/stage2a_shard0.json" &
  local pid_s0=$!

  cmd_run_stage "gb10-node-2" 3600 "${wave_run_dir}/stage2a_shard1.json" --bin "$bin_rel" -- \
    wave-w7-stage2a --enable-experiment \
    --spec "$spec_json" \
    --stage1c-receipt "${wave_run_dir}/stage1c.json" \
    --shard-idx 1 --num-shards 3 \
    --out "${wave_run_dir}/stage2a_shard1.json" &
  local pid_s1=$!

  cmd_run_stage "gb10-node-1" 3600 "${wave_run_dir}/stage2a_shard2.json" --bin "$bin_rel" -- \
    wave-w7-stage2a --enable-experiment \
    --spec "$spec_json" \
    --stage1c-receipt "${wave_run_dir}/stage1c.json" \
    --shard-idx 2 --num-shards 3 \
    --out "${wave_run_dir}/stage2a_shard2.json" &
  local pid_s2=$!

  local rc0=0 rc1=0 rc2=0
  wait "$pid_s0" || rc0=$?
  wait "$pid_s1" || rc1=$?
  wait "$pid_s2" || rc2=$?
  if [[ "$rc0" -ne 0 || "$rc1" -ne 0 || "$rc2" -ne 0 ]]; then
    die "Stage 2a parallel shard failure (shard0=${rc0}, shard1=${rc1}, shard2=${rc2})"
  fi

  # 7. Pull shard1 & shard2 JSONs to local staging and push to gb10-node-3.
  echo "[run-w7-chain] === Gathering shard1 & shard2 -> ${PRIMARY_HOST} ==="
  for pair in "gb10-node-2:stage2a_shard1.json" "gb10-node-1:stage2a_shard2.json"; do
    local src_host="${pair%%:*}"
    local fname="${pair##*:}"
    scp_from "$src_host" "${wave_run_dir}/${fname}" "${tmp_dir}/${fname}"
    local fsha
    fsha="$(sha256sum "${tmp_dir}/${fname}" | awk '{print $1}')"
    scp_to "${tmp_dir}/${fname}" "$PRIMARY_HOST" "${wave_run_dir}/${fname}"
    local dst_sha
    dst_sha="$(remote_sha256 "$PRIMARY_HOST" "${wave_run_dir}/${fname}")"
    [[ "$dst_sha" == "$fsha" ]] || die "${fname} SHA mismatch on ${PRIMARY_HOST} (${dst_sha} != ${fsha})"
  done

  # 8. Stage 2a-Merge on gb10-node-3.
  echo "[run-w7-chain] === Stage 2a-Merge (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 300 "${wave_run_dir}/stage2a_merged.json" --bin "$bin_rel" -- \
    wave-w7-stage2a-merge --enable-experiment \
    --spec "$spec_json" \
    --stage1c-receipt "${wave_run_dir}/stage1c.json" \
    --shard "${wave_run_dir}/stage2a_shard0.json" \
    --shard "${wave_run_dir}/stage2a_shard1.json" \
    --shard "${wave_run_dir}/stage2a_shard2.json" \
    --out "${wave_run_dir}/stage2a_merged.json"

  # 9. Stage 2b (3-arm BF16 LoRA consolidation + pre-EVAL install & OOF_200 retention gate).
  echo "[run-w7-chain] === Stage 2b (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 3600 "${wave_run_dir}/stage2b.json" --bin "$bin_rel" -- \
    wave-w7-stage2b --enable-experiment \
    --spec "$spec_json" \
    --stage2a-receipt "${wave_run_dir}/stage2a_merged.json" \
    --work-dir "${wave_run_dir}/stage2b_work" \
    --out "${wave_run_dir}/stage2b.json"

  # 10. Post-2b Stage 1a-EVAL (EVAL_FRESH 256 hygiene & kill controls after frozen arm commits).
  echo "[run-w7-chain] === Stage 1a-EVAL (${PRIMARY_HOST}) ==="
  cmd_run_stage "$PRIMARY_HOST" 600 "${wave_run_dir}/stage1a_eval.json" --bin "$bin_rel" -- \
    wave-w7-stage1a-eval --enable-experiment \
    --spec "$spec_json" \
    --stage2b-receipt "${wave_run_dir}/stage2b.json" \
    --out "${wave_run_dir}/stage1a_eval.json"

  # 11. Stage 2c (4-arm fresh-process sealed EVAL_FRESH 256, RuntimeMaxSec=5400).
  # Note: --allow-stage-fail permits clean completion of INCONCLUSIVE / FAIL_CLOSE scientific outcomes.
  echo "[run-w7-chain] === Stage 2c (${PRIMARY_HOST}, RuntimeMaxSec=5400) ==="
  cmd_run_stage "$PRIMARY_HOST" 5400 "${wave_run_dir}/stage2c_eval.json" --bin "$bin_rel" --allow-stage-fail -- \
    wave-w7-stage2c --enable-experiment \
    --spec "$spec_json" \
    --stage2b-receipt "${wave_run_dir}/stage2b.json" \
    --stage1a-eval-receipt "${wave_run_dir}/stage1a_eval.json" \
    --work-dir "${wave_run_dir}/stage2c_work" \
    --out "${wave_run_dir}/stage2c_eval.json"

  # 12. Pull all receipts back to local data/evidence/<wave_run_name>/ (never rsync --delete!).
  echo "[run-w7-chain] === Pulling all receipts -> ${local_evidence_dir}/ ==="
  mkdir -p "$local_evidence_dir"
  local required_files=(
    stage1a_dev.json
    stage1b1.json
    stage1b2.json
    stage1c.json
    stage2a_shard0.json
    stage2a_shard1.json
    stage2a_shard2.json
    stage2a_merged.json
    stage2b.json
    stage1a_eval.json
  )
  for f in "${required_files[@]}"; do
    scp_from "$PRIMARY_HOST" "${wave_run_dir}/${f}" "${local_evidence_dir}/${f}"
  done
  # Pull single-file stage2c_eval.json and/or two-file split (stage2c_summary.json + stage2c_sealed_rows.json).
  local pulled_s2c=0
  for opt in stage2c_eval.json stage2c_summary.json stage2c_sealed_rows.json; do
    if ssh_run "$PRIMARY_HOST" "test -f '${wave_run_dir}/${opt}'"; then
      scp_from "$PRIMARY_HOST" "${wave_run_dir}/${opt}" "${local_evidence_dir}/${opt}"
      if [[ "$opt" == "stage2c_eval.json" || "$opt" == "stage2c_summary.json" ]]; then
        pulled_s2c=1
      fi
    fi
  done
  [[ "$pulled_s2c" -eq 1 ]] || die "Neither stage2c_eval.json nor stage2c_summary.json found on ${PRIMARY_HOST}:${wave_run_dir}"

  # 13. Run automated AGENTS.md §7.6 + 0-mismatch receipt auditor!
  echo "[run-w7-chain] === Running automated auditor scripts/audit-wave.py ==="
  python3 "${SCRIPT_DIR}/audit-wave.py" --spec "$spec_local" --evidence-dir "$local_evidence_dir"
}

main() {
  [[ $# -ge 1 ]] || usage
  local subcmd="$1"
  shift
  case "$subcmd" in
    build-distribute) cmd_build_distribute "$@" ;;
    run-stage)        cmd_run_stage "$@" ;;
    run-w7-chain)     cmd_run_w7_chain "$@" ;;
    -h|--help)        usage ;;
    *)                die "Unknown subcommand '$subcmd'" ;;
  esac
}

main "$@"
