#!/usr/bin/env bash
set -euo pipefail
source "/workspace/rsi-spark-20261117/scale-probe-r10/shard-gb10-node-3/inherited-env-gb10-node-3.sh"
export PYTHONPATH="/workspace/rsi-spark-20261117/scale-probe-r10/source/python/src:/workspace/rsi-spark-20261117/scale-probe-r10/source/python/scripts"
export TMPDIR="/workspace/rsi-spark-20261117/scale-probe-r10/tmp"
export HF_HOME="/workspace/rsi-spark-20261117/scale-probe-r10/cache/hf"
export XDG_CACHE_HOME="/workspace/rsi-spark-20261117/scale-probe-r10/cache/xdg"
export TRITON_CACHE_DIR="/workspace/rsi-spark-20261117/scale-probe-r10/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/workspace/rsi-spark-20261117/scale-probe-r10/cache/inductor"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
exec unshare --user --map-root-user --net python "$@"
