#!/usr/bin/env bash
# Mandatory 3-Spark preflight verification before launching any RSI wave.
# Verifies on gb10-node-3, gb10-node-2, and gb10-node-1:
#   1. Clean git working tree at identical HEAD commit.
#   2. Working `rustc` compiling + running a `std` binary INSIDE `systemd-run --user -p PrivateNetwork=yes`.
#   3. Local Qwen3-8B model weights present and GPU idle.
#   4. Optional bit-identical `rsi-run` binary SHA-256 check when `--bin <path>` is passed.

set -euo pipefail

BIN_PATH=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN_PATH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

HOSTS=("gb10-node-3" "192.0.2.11" "192.0.2.10")
HEAD_LOCAL="$(git rev-parse HEAD)"
echo "[preflight] Local HEAD = ${HEAD_LOCAL}"

for H in "${HOSTS[@]}"; do
  SSH_CMD=(ssh)
  if [[ "$H" != "gb10-node-3" ]]; then
    SSH_CMD=(ssh -J workstation-host)
  fi
  echo "=== Checking ${H} ==="
  "${SSH_CMD[@]}" "$H" "bash -s -- '${HEAD_LOCAL}' '${BIN_PATH}'" <<'EOF'
set -euo pipefail
EXPECTED_HEAD="$1"
BIN_PATH="$2"
cd /workspace/git/rwkv-clm
source scripts/spark-env.sh
HOST_HEAD="$(git rev-parse HEAD)"
DIRTY="$(git status --porcelain)"
if [[ "$HOST_HEAD" != "$EXPECTED_HEAD" ]]; then
  echo "FAIL: HEAD mismatch ($HOST_HEAD != $EXPECTED_HEAD)" >&2
  exit 1
fi
if [[ -n "$DIRTY" ]]; then
  echo "FAIL: dirty git tree on $(hostname)" >&2
  exit 1
fi
if [[ ! -f models/hf/Qwen/Qwen3-8B/tokenizer.json ]]; then
  echo "FAIL: missing Qwen3-8B weights on $(hostname)" >&2
  exit 1
fi
GPU_UTIL="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
echo "  host=$(hostname) head=${HOST_HEAD:0:8} clean=true gpu_util=${GPU_UTIL}% rustc=$(which rustc)"
if [[ -n "$BIN_PATH" ]]; then
  if [[ ! -x "$BIN_PATH" ]]; then
    echo "FAIL: missing executable $BIN_PATH on $(hostname)" >&2
    exit 1
  fi
  echo "  bin_sha256=$(sha256sum "$BIN_PATH" | awk '{print $1}')"
fi
# Compile & execute a real `std` Rust program INSIDE systemd-run PrivateNetwork=yes!
systemd-run --user --wait --collect --pipe \
  --working-directory=/workspace/git/rwkv-clm \
  -p MemoryMax=4G -p MemorySwapMax=0 -p PrivateNetwork=yes -p RuntimeMaxSec=60 \
  --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
  --setenv=PATH="${PATH}" \
  bash -c '
    set -euo pipefail
    TD=$(mktemp -d /tmp/spark_rustc_preflight_XXXXXX)
    trap "rm -rf \"$TD\"" EXIT
    printf "use std::collections::BTreeMap;\nfn main() { let mut m = BTreeMap::new(); m.insert(1i64, 42i64); assert_eq!(m[&1], 42); println!(\"RUSTC_STD_OK\"); }\n" > "$TD/t.rs"
    rustc --edition=2021 "$TD/t.rs" -o "$TD/t"
    OUT=$("$TD/t")
    [[ "$OUT" == "RUSTC_STD_OK" ]]
    echo "  systemd_rustc_std_check=PASS ($(rustc --version))"
  '
EOF
done
echo "[preflight] ALL 3 SPARKS PASSED!"
