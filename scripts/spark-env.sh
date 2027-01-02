#!/usr/bin/env bash
# Standardized DGX Spark GB10 toolchain + CUDA runtime helper (AGENTS.md §5).
# Source on gb10-node-2 / gb10-node-1 / gb10-node-3 before systemd-run --user:
#   source scripts/spark-env.sh

set -euo pipefail

# 1. Prefer user rustup/cargo toolchain when installed (e.g. gb10-node-3).
if [[ -d "${HOME}/.cargo/bin" ]]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

_add_latest_store_bin() {
  local pattern="$1"
  local exclude="${2:-}"
  local root match="" d
  for root in /mantle/store /nix/store; do
    match=""
    for d in "${root}"/*-"${pattern}"*/bin; do
      if [[ -d "$d" ]]; then
        if [[ -n "$exclude" && "$d" == *"$exclude"* ]]; then
          continue
        fi
        match="$d"
      fi
    done
    if [[ -n "$match" ]]; then
      export PATH="${match}:${PATH}"
      return 0
    fi
  done
}

if ! command -v cargo >/dev/null 2>&1; then
  _add_latest_store_bin "cargo-1."
fi
if ! command -v rustc >/dev/null 2>&1; then
  # Prefer full bundled toolchains (rust-stable / rustc-wrapper) over bare bootstrap rustc tarballs!
  _add_latest_store_bin "rust-stable-1." "-man"
fi
if ! command -v rustc >/dev/null 2>&1; then
  _add_latest_store_bin "rustc-wrapper-1." "-man"
fi
if ! command -v rustc >/dev/null 2>&1; then
  _add_latest_store_bin "rustc-1." "-aarch64-unknown-linux-gnu"
fi
if ! command -v cargo-clippy >/dev/null 2>&1; then
  _add_latest_store_bin "clippy-1."
fi
if ! command -v cc >/dev/null 2>&1; then
  _add_latest_store_bin "gcc-wrapper-"
fi

CUDA_LIB_DIR="/mnt/dgx-os/usr/local/cuda-13.0/targets/sbsa-linux/lib"
CUDA_LIB64_DIR="/mnt/dgx-os/usr/local/cuda-13.0/lib64"
STDCPP_DIR=""
if command -v g++ >/dev/null 2>&1; then
  STDCPP_DIR="$(dirname "$(readlink -f "$(g++ -print-file-name=libstdc++.so.6)")" 2>/dev/null || true)"
fi
export LD_LIBRARY_PATH="${STDCPP_DIR:+${STDCPP_DIR}:}${CUDA_LIB64_DIR}:/run/opengl-driver/lib:${CUDA_LIB_DIR}:${LD_LIBRARY_PATH:-}"
if [[ -f "${CUDA_LIB_DIR}/libcublas.so.13" ]]; then
  export CUBLAS_LIB_PATH="${CUDA_LIB_DIR}/libcublas.so.13"
fi
