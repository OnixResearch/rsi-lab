# Neon-to-Nemotron Weight-Bootstrap Parity Arena 3-Spark DAG (`workflows/neon_bootstrap_nemotron_3spark.ncl`)
#
# Clean-room MIT OR Apache-2.0 typed 18-node Lattice Nickel DAG implementing
# `docs/prereg/neon-bootstrap-nemotron-parity-v1.md §4`,
# `docs/prereg/neon-bootstrap-routed-specialists-v2.md`, and
# `docs/prereg/neon-bootstrap-wave2-3spark-parallel.md`:
#   - Supports `RSI_BOOTSTRAP_MODE=cpu_smoke` (end-to-end local real-verifier dry run in <15s)
#     and `RSI_BOOTSTRAP_MODE=spark_gpu` (real 3-Spark DGX GB10 execution).
#   - Zero hardcoded host paths (`$RSI_REMOTE_HOME`, `$HOME`, or dynamically queried remote `$HOME`).
#   - Strict regime separation (`teacher_bootstrap_distillation` with explicit `teacher_calls > 0`;
#     `sleep_consolidation` with `teacher_calls == 0` fail-closed for self-win / Wave 3 runs).
#   - Single 60 GB BF16 model load per wave on Spark 2 (or optional sharded `RSI_TRAIN_SHARDS>1`)
#     training BOTH `B_k` and `placebo_B_k`, supporting multi-epoch hard-domain step overrides
#     (`RSI_STEPS_NSSA`, `RSI_STEPS_TRITON`, `RSI_STEPS_PYFIX`), clean-room `River-1` controls
#     (`RSI_LAST_SIXTH_LR_SCALE`, `RSI_ENGRAM_NGRAMS`), and verified zero-teacher self-wins
#     (`RSI_SELF_WINS_JSONL`).
#   - Pure-Rust `rsi-tools` CLI wiring (`RSI_USE_RUST_TOOLS=1`, auto-detected from `$HOME/.cargo-target`
#     or `PATH`): `noble-gate smoke` in Node 3, `domain-router verify` / `parity-gate dev-hold-split`
#     in Node 5, `parity-gate dev-hold-eval` in Node 7, and optional `ca-memo` in Node 8.
#   - Node 7 hot-swaps `PARENT_ARM`, `CAND_ARM`, and `PLACEBO_ARM` onto BOTH Sparks 1 & 3 with
#     fail-closed `require_prefix_cache_reset=True`, SHA-256 verification, and optional fast-fail
#     `RSI_DEV_HOLD_GATE=1` pre-VAL gate (halting before VAL burn while preserving `Merge(Settled)`).
#   - Node 8 runs true 3-Spark parallel vLLM evaluation (`RSI_PARALLEL_SPARK_EVAL=1` default when
#     `PEER_ENDPOINT` is distinct from `ENDPOINT`): `PARENT_ARM` once (with optional `RSI_IROH_CA_MEMO=1`),
#     then `CAND_ARM` on Spark 1 & `PLACEBO_ARM` on Spark 3 concurrently with fail-closed dual-PID wait.
#   - Unconditional `Merge(Settled)` 3-Spark `vllm_dsv41` custody restoration (respecting
#     `RSI_EXTERNAL_CUSTODY=1`).
#
# Topology (18 nodes, 23 edges, strictly acyclic):
#    0. boot-3spark-fleet           : Boot Sparks 1 & 3 vLLM (--enable-lora, float32 SSM), free Spark 2
#    1. seal-and-verify-b0          : Generate/audit 0% pool overlap + materialize/seal B0_v58_blend SHA-256
#    2. seal-gate                   : Condition (pass -> 3 | fail -> 16)
#    3. g0-live-smoke-gate          : <=90s base-fleet live smoke + Rust `rsi-tools noble-gate smoke` + r=32 probe
#    4. smoke-gate                  : Condition (pass -> 5 | fail -> 16)
#    5. verify-dev-corpus           : Verify DEV_Wk + self-wins + optional DEV_HOLD split + Wave 2 knobs + Rust router verify
#    6. train-bk-and-placebo-spark2 : SCP corpus+trainer -> Single-load (or sharded) BF16 trainer -> verify receipt
#    7. hotswap-adapters-sparks13   : vllm_hot_lora SHA-256 sync (Sparks 1 & 3) + HTTP 200 reset + optional DEV_HOLD gate
#    8. eval-arena-vllm-lane        : Parallel Spark 1 (CAND) + Spark 3 (PLACEBO) vLLM Arena + CA memo + Retention + Anchors
#    9. eval-arena-cuda-lane        : vLLM kernel gen on Spark 3 -> Spark 2 CUDA vs eager & SDPA
#   10. eval-neon-reference         : Score/verify sealed zero-tool Neon receipt bound to VAL_Wk pool_sha256
#   11. join-wave-evals             : Merge(All) ["vllm_done", "cuda_done", "neon_done"]
#   12. emit-parity-scoreboard      : Paired McNemar, trunc<=5%, retention>=B0, parity ratio vs Neon
#   13. wave-promotion-gate         : Condition (promote -> 14 | hold -> 15)
#   14. freeze-bk-champion          : Seal B_k safetensors SHA-256 from 07-hotswap.json + update wave lineage receipt
#   15. write-hold-diagnostics      : Log DEV_DIAG error taxonomy only (zero VAL trajectories)
#   16. settled-custody             : Merge(Settled) ["boot_started","seal_failed","smoke_failed","promoted","held"]
#   17. restore-3spark-custody      : Unconditional tunnels stop + vllm_dsv41 restore + custody receipt

let L = import "./lib/rsi_lattice.ncl" in
let py_init = "PY=\"${RSI_PYTHON:-python3}\"; " in
let ws_init =
  "W=\"${RSI_BOOTSTRAP_WS_DIR:?set RSI_BOOTSTRAP_WS_DIR}\"; "
  ++ "mkdir -p \"$W/logs\" \"$W/pools\" \"$W/evals\" \"$W/b0_v58_blend\"; "
  ++ "MODE=\"${RSI_BOOTSTRAP_MODE:-spark_gpu}\"; "
  ++ "WAVE=\"${RSI_BOOTSTRAP_WAVE:-1}\"; "
  ++ "PREV_WAVE=$((WAVE - 1)); "
  ++ "WAVE_TAG=\"${RSI_WAVE_TAG:-wave_$WAVE}\"; "
  ++ "PREV_WAVE_TAG=\"${RSI_PREV_WAVE_TAG:-wave_$PREV_WAVE}\"; "
  ++ "DEFAULT_PARENT=\"B$PREV_WAVE\"; if [ \"$WAVE\" -eq 1 ]; then DEFAULT_PARENT=\"B0_v58_blend\"; fi; "
  ++ "PARENT_ARM=\"${RSI_PARENT_ARM:-$DEFAULT_PARENT}\"; "
  ++ "CAND_ARM=\"${RSI_CAND_ARM:-B$WAVE}\"; "
  ++ "PLACEBO_ARM=\"${RSI_PLACEBO_ARM:-placebo_B$WAVE}\"; "
  ++ "POOL_ID=\"${RSI_EVAL_POOL_ID:-VAL_W$WAVE}\"; "
  ++ "DEV_POOL_ID=\"${RSI_DEV_POOL_ID:-DEV_W$WAVE}\"; "
  ++ "REGIME=\"${RSI_BOOTSTRAP_REGIME:-teacher_bootstrap_distillation}\"; "
  ++ "BASE_MODEL=\"${RSI_BASE_MODEL_NAME:-nemotron-3.5-lightning-30b-a3b-bf16}\"; "
  ++ "ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
  ++ "PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; "
  ++ "TRAIN_IMG=\"${RSI_TRAINER_IMAGE:-vllm/vllm-openai:v0.27.1}\"; "
  ++ "ROUTED=\"${RSI_ROUTED_SPECIALISTS:-0}\"; "
  ++ "STEPS_NSSA=\"${RSI_STEPS_NSSA:-}\"; "
  ++ "STEPS_TRITON=\"${RSI_STEPS_TRITON:-}\"; "
  ++ "STEPS_PYFIX=\"${RSI_STEPS_PYFIX:-}\"; "
  ++ "LAST_SIXTH_LR_SCALE=\"${RSI_LAST_SIXTH_LR_SCALE:-1.0}\"; "
  ++ "ENGRAM_NGRAMS=\"${RSI_ENGRAM_NGRAMS:-0}\"; "
  ++ "SELF_WINS_JSONL=\"${RSI_SELF_WINS_JSONL:-}\"; "
  ++ "TRAIN_SHARDS=\"${RSI_TRAIN_SHARDS:-1}\"; "
  ++ "DEV_HOLD_GATE=\"${RSI_DEV_HOLD_GATE:-0}\"; "
  ++ "IROH_CA_MEMO=\"${RSI_IROH_CA_MEMO:-0}\"; "
  ++ "RSI_TOOLS_BIN=\"${RSI_TOOLS_BIN:-}\"; "
  ++ "if [ -z \"$RSI_TOOLS_BIN\" ] && [ -x \"$HOME/.cargo-target/release/rsi-tools\" ]; then RSI_TOOLS_BIN=\"$HOME/.cargo-target/release/rsi-tools\"; "
  ++ "elif [ -z \"$RSI_TOOLS_BIN\" ] && [ -x \"$HOME/.cargo-target/debug/rsi-tools\" ]; then RSI_TOOLS_BIN=\"$HOME/.cargo-target/debug/rsi-tools\"; "
  ++ "elif [ -z \"$RSI_TOOLS_BIN\" ]; then RSI_TOOLS_BIN=\"$(command -v rsi-tools 2>/dev/null || true)\"; fi; "
  ++ "USE_RUST_TOOLS=\"${RSI_USE_RUST_TOOLS:-}\"; "
  ++ "if [ -z \"$USE_RUST_TOOLS\" ]; then "
  ++ "  if [ -n \"$RSI_TOOLS_BIN\" ] && [ -x \"$RSI_TOOLS_BIN\" ]; then USE_RUST_TOOLS=1; else USE_RUST_TOOLS=0; fi; "
  ++ "elif [ \"$USE_RUST_TOOLS\" = \"1\" ] && { [ -z \"$RSI_TOOLS_BIN\" ] || [ ! -x \"$RSI_TOOLS_BIN\" ]; }; then "
  ++ "  echo 'E_RSI_TOOLS_NOT_FOUND: RSI_USE_RUST_TOOLS=1 but rsi-tools binary is not executable' >&2; exit 1; "
  ++ "fi; "
  ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
  ++ "export RSI_BOOTSTRAP_MODE=\"$MODE\"; "
in
let resolve_rh =
  "RH=\"${RSI_REMOTE_HOME:-}\"; "
  ++ "if [ \"$MODE\" = \"spark_gpu\" ] && [ -z \"$RH\" ]; then "
  ++ "  _RH_HOST=\"${RSI_FORK_HOST:-}\"; if [ -z \"$_RH_HOST\" ]; then _RH_HOST=\"${RSI_PARENT_HOST:-}\"; fi; "
  ++ "  if [ -n \"$_RH_HOST\" ]; then RH=$(ssh -o BatchMode=yes $JOPT \"$_RH_HOST\" 'printf %s \"$HOME\"'); fi; "
  ++ "fi; "
in
let inject_fail = fun node_name =>
  "if [ \"${RSI_INJECT_FAIL_NODE:-}\" = \"" ++ node_name ++ "\" ]; then "
  ++ "  echo 'INJECTED_FAILURE:" ++ node_name ++ "' >&2; exit 99; "
  ++ "fi; "
in
(
{
  meta = {
    name = "neon-bootstrap-nemotron-3spark",
    description = "18-node Neon-to-Nemotron staged weight-bootstrap & Parity Arena 3-Spark DGX GB10 DAG with 0%-overlap parametric benchmark pools, Spark-2 B0 SVD materialization, base-fleet + pure-Rust rsi-tools noble-gate live smoke, multi-epoch hard-domain & clean-room River-1 single-load/sharded LoRA + placebo training, dual-Spark hot-swap with fail-closed prefix-cache reset & optional DEV_HOLD fast-fail gate, parallel Spark 1 + Spark 3 vLLM evaluation with optional Iroh CA memo, zero-tool Neon reference scoring, paired McNemar/retention promotion gating, and unconditional Merge(Settled) 3-Spark custody restoration.",
    created = "2027-01-01T10:05:00Z",
    modified = "2027-01-02T05:05:00Z",
  },
  nodes = [
    L.shell_node 0 "boot-3spark-fleet" 0 0 1,
    L.shell_node 1 "seal-and-verify-b0" 4 1 1,
    L.condition_node 2 "seal-gate" 8 ["pass", "fail"] 2 1,
    L.shell_node 3 "g0-live-smoke-gate" 11 3 1,
    L.condition_node 4 "smoke-gate" 15 ["pass", "fail"] 4 1,
    L.shell_node 5 "verify-dev-corpus" 18 5 1,
    L.shell_node 6 "train-bk-and-placebo-spark2" 22 6 1,
    L.shell_node 7 "hotswap-adapters-sparks13" 26 7 1,
    L.shell_node 8 "eval-arena-vllm-lane" 30 8 0,
    L.shell_node 9 "eval-arena-cuda-lane" 34 8 1,
    L.shell_node 10 "eval-neon-reference" 38 8 2,
    L.merge_node 11 "join-wave-evals" 42 ["vllm_done", "cuda_done", "neon_done"] 9 1,
    L.shell_node 12 "emit-parity-scoreboard" 46 10 1,
    L.condition_node 13 "wave-promotion-gate" 50 ["promote", "hold"] 11 1,
    L.shell_node 14 "freeze-bk-champion" 53 12 0,
    L.shell_node 15 "write-hold-diagnostics" 57 12 2,
    L.merge_node 16 "settled-custody" 61 ["boot_started", "seal_failed", "smoke_failed", "promoted", "held"] 13 1,
    L.shell_node 17 "restore-3spark-custody" 67 14 1,
  ],
  edges = [
    L.edge 1 4,    # 0:boot-3spark-fleet -> 1:seal-and-verify-b0
    L.edge 1 61,   # 0:boot-3spark-fleet -> 16:settled-custody.boot_started
    L.edge 5 8,    # 1:seal-and-verify-b0 -> 2:seal-gate
    L.edge 9 11,   # 2:seal-gate.pass -> 3:g0-live-smoke-gate
    L.edge 10 62,  # 2:seal-gate.fail -> 16:settled-custody.seal_failed
    L.edge 12 15,  # 3:g0-live-smoke-gate -> 4:smoke-gate
    L.edge 16 18,  # 4:smoke-gate.pass -> 5:verify-dev-corpus
    L.edge 17 63,  # 4:smoke-gate.fail -> 16:settled-custody.smoke_failed
    L.edge 19 22,  # 5:verify-dev-corpus -> 6:train-bk-and-placebo-spark2
    L.edge 23 26,  # 6:train-bk-and-placebo-spark2 -> 7:hotswap-adapters-sparks13
    L.edge 27 30,  # 7:hotswap-adapters-sparks13 -> 8:eval-arena-vllm-lane
    L.edge 27 34,  # 7:hotswap-adapters-sparks13 -> 9:eval-arena-cuda-lane
    L.edge 27 38,  # 7:hotswap-adapters-sparks13 -> 10:eval-neon-reference
    L.edge 31 42,  # 8:eval-arena-vllm-lane -> 11:join-wave-evals.vllm_done
    L.edge 35 43,  # 9:eval-arena-cuda-lane -> 11:join-wave-evals.cuda_done
    L.edge 39 44,  # 10:eval-neon-reference -> 11:join-wave-evals.neon_done
    L.edge 45 46,  # 11:join-wave-evals -> 12:emit-parity-scoreboard
    L.edge 47 50,  # 12:emit-parity-scoreboard -> 13:wave-promotion-gate
    L.edge 51 53,  # 13:wave-promotion-gate.promote -> 14:freeze-bk-champion
    L.edge 52 57,  # 13:wave-promotion-gate.hold -> 15:write-hold-diagnostics
    L.edge 54 64,  # 14:freeze-bk-champion -> 16:settled-custody.promoted
    L.edge 58 65,  # 15:write-hold-diagnostics -> 16:settled-custody.held
    L.edge 66 67,  # 16:settled-custody -> 17:restore-3spark-custody
  ],
  configs = [
    # Node 0: Boot Sparks 1 & 3 vLLM (--enable-lora --max-loras 8 --max-lora-rank 32), free Spark 2
    L.shell 0 1200 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ inject_fail "boot-3spark-fleet"
      ++ "if [ \"$MODE\" != \"spark_gpu\" ] || [ -z \"${RSI_PARENT_HOST:-}\" ] || [ \"${RSI_EXTERNAL_CUSTODY:-0}\" = \"1\" ]; then "
      ++ "  printf 'BOOT_SKIPPED_MODE=%s\\n' \"$MODE\" > \"$W/logs/00-boot.out\"; "
      ++ "  printf '%s' \"$W\"; exit 0; "
      ++ "fi; "
      ++ "H1=\"${RSI_PARENT_HOST}\"; H2=\"${RSI_FORK_HOST:-}\"; H3=\"${RSI_PEER_HOST:-}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-}\"; IMG=\"${RSI_VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}\"; "
      ++ "MDIR=\"${RSI_BASE_MODEL_DIR:-}\"; "
      ++ "SSM_DTYPE=\"${RSI_MAMBA_SSM_CACHE_DTYPE:-float32}\"; "
      ++ "PCACHE=\"${RSI_VLLM_PREFIX_CACHE:-0}\"; "
      ++ "MAX_LORAS=\"${RSI_VLLM_MAX_LORAS:-8}\"; "
      ++ "if [ \"$ROUTED\" = \"1\" ] && [ \"$WAVE\" -gt 1 ] && [ -z \"${RSI_VLLM_MAX_LORAS:-}\" ]; then MAX_LORAS=12; fi; "
      ++ "boot_vllm() { "
      ++ "  _H=\"$1\"; _C=\"$2\"; _P=\"$3\"; _LOG=\"$4\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$_H\" bash -s -- \"$_C\" \"$_P\" \"$IMG\" \"${RH:-_}\" \"${MDIR:-_}\" \"$BASE_MODEL\" \"${SSM_DTYPE:-float32}\" \"${PCACHE:-0}\" \"${MAX_LORAS:-8}\" <<'EOF_BOOT' > \"$_LOG.out\" 2> \"$_LOG.err\"\n"
      ++ "set -eu\n"
      ++ "CNAME=\"$1\"; PORT=\"$2\"; IMG=\"$3\"; RH=\"$4\"; MDIR=\"$5\"; BNAME=\"$6\"; SSM_DTYPE=\"$7\"; PCACHE=\"$8\"; MAX_LORAS=\"$9\"\n"
      ++ "if [ -z \"$RH\" ] || [ \"$RH\" = \"_\" ]; then RH=\"$HOME\"; fi\n"
      ++ "if [ -z \"$MDIR\" ] || [ \"$MDIR\" = \"_\" ]; then MDIR=\"$RH/models/$BNAME\"; fi\n"
      ++ "PC_FLAG=\"--no-enable-prefix-caching\"\n"
      ++ "if [ \"$PCACHE\" = \"1\" ]; then PC_FLAG=\"--enable-prefix-caching\"; fi\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/${CNAME}$)\" ] && curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then\n"
      ++ "  _ARGS=$(docker inspect \"$CNAME\" 2>/dev/null | tr -d '\\n ' || true)\n"
      ++ "  if printf '%s' \"$_ARGS\" | grep -q '\"--max-lora-rank\",\"32\"' && printf '%s' \"$_ARGS\" | grep -q \"\\\"--max-loras\\\",\\\"${MAX_LORAS}\\\"\" && printf '%s' \"$_ARGS\" | grep -q \"\\\"--mamba-ssm-cache-dtype\\\",\\\"${SSM_DTYPE}\\\"\" && printf '%s' \"$_ARGS\" | grep -q \"\\\"${PC_FLAG}\\\"\"; then\n"
      ++ "    echo \"REUSED_HOT $CNAME (rank=32, max_loras=$MAX_LORAS, ssm=$SSM_DTYPE, pcache=$PC_FLAG)\"; exit 0\n"
      ++ "  fi\n"
      ++ "  echo \"REPLACING_STALE_CONTAINER $CNAME (want rank=32, max_loras=$MAX_LORAS, ssm=$SSM_DTYPE, pcache=$PC_FLAG)\"\n"
      ++ "fi\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f \"$CNAME\" 2>/dev/null || true\n"
      ++ "sleep 2\n"
      ++ "docker run -d --name \"$CNAME\" --device nvidia.com/gpu=all --ipc=host --network host "
      ++ "-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USAGE_STATS_DISABLED=1 "
      ++ "-e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True -e VLLM_SERVER_DEV_MODE=1 "
      ++ "-v \"$RH/models:$RH/models:ro\" -v \"$RH/nemotron-rsi-work:$RH/nemotron-rsi-work\" "
      ++ "-v \"$RH/.cache/vllm:/root/.cache/vllm\" -v \"$RH/.cache/flashinfer:/root/.cache/flashinfer\" "
      ++ "\"$IMG\" --model \"$MDIR\" --served-model-name \"$BNAME\" "
      ++ "--host 127.0.0.1 --port \"$PORT\" --dtype bfloat16 --gpu-memory-utilization 0.72 "
      ++ "--max-model-len 16384 --max-num-seqs 16 --mamba-backend flashinfer "
      ++ "--mamba-ssm-cache-dtype \"$SSM_DTYPE\" \"$PC_FLAG\" --reasoning-parser nemotron_v3 "
      ++ "--enable-lora --max-loras \"$MAX_LORAS\" --max-cpu-loras 16 --max-lora-rank 32\n"
      ++ "for i in $(seq 1 300); do\n"
      ++ "  if curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then echo \"READY $CNAME\"; exit 0; fi\n"
      ++ "  if [ -z \"$(docker ps -q --filter name=^/${CNAME}$)\" ]; then\n"
      ++ "    echo \"E_VLLM_CONTAINER_EXITED: $CNAME exited during startup (iter=$i)\" >&2\n"
      ++ "    docker logs --tail 40 \"$CNAME\" >&2 || true\n"
      ++ "    exit 1\n"
      ++ "  fi\n"
      ++ "  sleep 3\n"
      ++ "done\n"
      ++ "echo \"E_VLLM_BOOT_TIMEOUT: $CNAME not ready after 900s\" >&2\n"
      ++ "docker logs --tail 40 \"$CNAME\" >&2 || true\n"
      ++ "exit 1\n"
      ++ "EOF_BOOT\n"
      ++ "}; "
      ++ "boot_vllm \"$H1\" nemotron-parent 8101 \"$W/logs/00-boot-s1\" & P1=$!; "
      ++ "P2=\"\"; if [ -n \"$H2\" ]; then ssh -o BatchMode=yes $JOPT \"$H2\" 'docker stop vllm_dsv41 2>/dev/null || true; docker rm -f nemotron-trainer-daemon 2>/dev/null || true; echo SPARK2_FREED' > \"$W/logs/00-boot-s2.out\" 2> \"$W/logs/00-boot-s2.err\" & P2=$!; fi; "
      ++ "P3=\"\"; if [ -n \"$H3\" ]; then boot_vllm \"$H3\" nemotron-peer 8103 \"$W/logs/00-boot-s3\" & P3=$!; fi; "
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
      ++ "for i in $(seq 1 30); do if curl -sf http://127.0.0.1:18101/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "curl -sf http://127.0.0.1:18101/v1/models > \"$W/logs/00-boot-models.json\"; "
      ++ "if [ -n \"$H3\" ]; then "
      ++ "  for i in $(seq 1 30); do if curl -sf http://127.0.0.1:18103/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "  curl -sf http://127.0.0.1:18103/v1/models >> \"$W/logs/00-boot-models.json\"; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Seal & verify B0_v58_blend (materializing safetensors on Spark 2 in spark_gpu) + 0% split-overlap audit (CB3)
    L.shell 1 300 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ resolve_rh
      ++ inject_fail "seal-and-verify-b0"
      ++ "if [ \"${RSI_INJECT_SEAL_FAIL:-0}\" = \"1\" ]; then "
      ++ "  printf '{\"passed\":false,\"error_code\":\"E_INJECTED_SEAL_FAIL\"}\\n' | tee \"$W/logs/01-seal.out\"; exit 0; "
      ++ "fi; "
      ++ "for P in DEV_W1 DEV_W2 VAL_W0 VAL_W1 VAL_W1B VAL_W2 VAL_W3 LOCKBOX_ARENA; do "
      ++ "  if [ ! -f \"$W/pools/${P}.jsonl\" ]; then "
      ++ "    \"$PY\" \"$RSI/parity_arena_gen.py\" generate-pool --pool \"$P\" --out \"$W/pools\" >> \"$W/logs/01-pools.out\" 2>> \"$W/logs/01-pools.err\"; "
      ++ "  fi; "
      ++ "done; "
      ++ "OV_OK=true; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" check-overlap --pools-dir \"$W/pools\" > \"$W/logs/01-overlap.out\" 2> \"$W/logs/01-overlap.err\" || OV_OK=false; "
      ++ "B0_OK=true; "
      ++ "if [ \"$MODE\" = \"spark_gpu\" ] && { [ \"$PARENT_ARM\" = \"B0_v58_blend\" ] || [ \"$ROUTED\" = \"1\" ]; }; then "
      ++ "  H2=\"${RSI_FORK_HOST:?RSI_FORK_HOST required in spark_gpu mode}\"; "
      ++ "  B0_RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/B0_v58_blend\"; "
      ++ "  ( ssh -o BatchMode=yes $JOPT \"$H2\" \"mkdir -p '$B0_RDIR'\" "
      ++ "    && if ssh -o BatchMode=yes $JOPT \"$H2\" \"test -f '$B0_RDIR/adapter_model.safetensors' && test -f '$B0_RDIR/b0_manifest.json'\"; then "
      ++ "         scp -o BatchMode=yes $JOPT \"$H2:$B0_RDIR/b0_manifest.json\" \"$W/b0_v58_blend/b0_manifest.json\" "
      ++ "         && EXP_SHA=$(\"$PY\" -c \"import json, sys; m=json.load(open(sys.argv[1])); print(((m.get('materialized') or dict()).get('weights_sha256') or ''))\" \"$W/b0_v58_blend/b0_manifest.json\") "
      ++ "         && GOT_SHA=$(ssh -o BatchMode=yes $JOPT \"$H2\" \"sha256sum '$B0_RDIR/adapter_model.safetensors' | awk '{print \\$1}'\") "
      ++ "         && if [ \"${#EXP_SHA}\" -eq 64 ] && [ \"$EXP_SHA\" = \"$GOT_SHA\" ]; then "
      ++ "              echo \"REUSED_VERIFIED_B0_BLEND sha256=$GOT_SHA\"; "
      ++ "            else "
      ++ "              scp -o BatchMode=yes $JOPT \"$RSI/neon_bootstrap_corpus.py\" \"data/evidence/open_ended_rsi_v58/champion_state.json\" \"$H2:$B0_RDIR/\" "
      ++ "              && ssh -o BatchMode=yes $JOPT \"$H2\" \"docker run --rm --network none --entrypoint sh -v '$RH/nemotron-rsi-work:$RH/nemotron-rsi-work' '$TRAIN_IMG' -c \\\"python3 '$B0_RDIR/neon_bootstrap_corpus.py' materialize-b0-blend --champion-state '$B0_RDIR/champion_state.json' --out-dir '$B0_RDIR' --remote-home '$RH' --execute-blend && chmod -R a+rX '$B0_RDIR'\\\"\" "
      ++ "              && scp -o BatchMode=yes $JOPT \"$H2:$B0_RDIR/b0_manifest.json\" \"$W/b0_v58_blend/b0_manifest.json\"; "
      ++ "            fi; "
      ++ "       else "
      ++ "         scp -o BatchMode=yes $JOPT \"$RSI/neon_bootstrap_corpus.py\" \"data/evidence/open_ended_rsi_v58/champion_state.json\" \"$H2:$B0_RDIR/\" "
      ++ "         && ssh -o BatchMode=yes $JOPT \"$H2\" \"docker run --rm --network none --entrypoint sh -v '$RH/nemotron-rsi-work:$RH/nemotron-rsi-work' '$TRAIN_IMG' -c \\\"python3 '$B0_RDIR/neon_bootstrap_corpus.py' materialize-b0-blend --champion-state '$B0_RDIR/champion_state.json' --out-dir '$B0_RDIR' --remote-home '$RH' --execute-blend && chmod -R a+rX '$B0_RDIR'\\\"\" "
      ++ "         && scp -o BatchMode=yes $JOPT \"$H2:$B0_RDIR/b0_manifest.json\" \"$W/b0_v58_blend/b0_manifest.json\"; "
      ++ "       fi "
      ++ "    && \"$PY\" -c \"import json, sys; m=json.load(open(sys.argv[1])); sha=((m.get('materialized') or dict()).get('weights_sha256') or ''); assert len(sha)==64, f'empty weights_sha256: {m}'\" \"$W/b0_v58_blend/b0_manifest.json\" "
      ++ "  ) > \"$W/logs/01-b0.out\" 2> \"$W/logs/01-b0.err\" || B0_OK=false; "
      ++ "else "
      ++ "  \"$PY\" \"$RSI/neon_bootstrap_corpus.py\" materialize-b0-blend --out-dir \"$W/b0_v58_blend\" --remote-home \"$RH\" > \"$W/logs/01-b0.out\" 2> \"$W/logs/01-b0.err\" || B0_OK=false; "
      ++ "fi; "
      ++ "PASSED=false; if [ \"$OV_OK\" = \"true\" ] && [ \"$B0_OK\" = \"true\" ]; then PASSED=true; fi; "
      ++ "printf '{\"passed\":%s,\"overlap_ok\":%s,\"b0_sealed\":%s,\"ws\":\"%s\"}\\n' \"$PASSED\" \"$OV_OK\" \"$B0_OK\" \"$W\" | tee \"$W/logs/01-seal.out\""
    ),
    # Node 2: Fail-closed seal gate
    L.condition 2 L.fail_closed_branches,
    # Node 3: <=90s Base-Fleet G0 live smoke & positive-control gate (vLLM + Spark 2 CUDA + noble check + red-team + r=32 full LoRA probe; CB7/CW4)
    L.shell 3 480 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ resolve_rh
      ++ inject_fail "g0-live-smoke-gate"
      ++ "if [ \"${RSI_INJECT_SMOKE_FAIL:-0}\" = \"1\" ]; then "
      ++ "  printf '{\"passed\":false,\"error_code\":\"E_INJECTED_SMOKE_FAIL\"}\\n' | tee \"$W/g0_smoke_receipt.json\"; exit 0; "
      ++ "fi; "
      ++ "EP_ARG=\"\"; if [ \"$MODE\" = \"spark_gpu\" ]; then EP_ARG=\"--endpoint $ENDPOINT --model ${RSI_SMOKE_MODEL:-$BASE_MODEL}\"; fi; "
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" g0-live-smoke --mode \"$MODE\" $EP_ARG --out \"$W/g0_smoke_receipt.json\" > \"$W/logs/03-smoke.out\" 2> \"$W/logs/03-smoke.err\"; "
      ++ "if [ \"$USE_RUST_TOOLS\" = \"1\" ]; then "
      ++ "  RUST_NOBLE_OK=true; "
      ++ "  \"$RSI_TOOLS_BIN\" noble-gate smoke > \"$W/logs/03-noble-gate-smoke.json\" 2> \"$W/logs/03-noble-gate-smoke.err\" || RUST_NOBLE_OK=false; "
      ++ "  \"$PY\" - \"$W/g0_smoke_receipt.json\" \"$RUST_NOBLE_OK\" \"$W/logs/03-noble-gate-smoke.json\" <<'EOF_RUST_SMOKE'\n"
      ++ "import json, pathlib, sys\n"
      ++ "p, ok_s, rust_p = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])\n"
      ++ "ok = ok_s == 'true'\n"
      ++ "d = json.loads(p.read_text(encoding='utf-8'))\n"
      ++ "rust_obj = None\n"
      ++ "if rust_p.is_file() and rust_p.stat().st_size > 0:\n"
      ++ "    try:\n"
      ++ "        rust_obj = json.loads(rust_p.read_text(encoding='utf-8'))\n"
      ++ "        if rust_obj.get('passed') is not True:\n"
      ++ "            ok = False\n"
      ++ "    except Exception:\n"
      ++ "        ok = False\n"
      ++ "d['rust_noble_gate_smoke_ok'] = ok\n"
      ++ "if isinstance(rust_obj, dict):\n"
      ++ "    d['rust_noble_gate_elapsed_ms'] = rust_obj.get('elapsed_ms')\n"
      ++ "if not ok:\n"
      ++ "    d['passed'] = False\n"
      ++ "    d['error_code'] = 'E_RUST_NOBLE_GATE_SMOKE_FAILED'\n"
      ++ "p.write_text(json.dumps(d, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_RUST_SMOKE\n"
      ++ "fi; "
      ++ "if [ \"$MODE\" = \"spark_gpu\" ] && [ \"$ROUTED\" = \"1\" ]; then "
      ++ "  H1=\"${RSI_PARENT_HOST:?RSI_PARENT_HOST required for r=32 full LoRA smoke}\"; "
      ++ "  H3=\"${RSI_PEER_HOST:-}\"; "
      ++ "  MDIR=\"${RSI_BASE_MODEL_DIR:-$RH/models/$BASE_MODEL}\"; "
      ++ "  P_OK=true; "
      ++ "  probe_r32_host() { "
      ++ "    _PH=\"$1\"; _PC=\"$2\"; _PP=\"$3\"; "
      ++ "    ssh -o BatchMode=yes $JOPT \"$_PH\" docker exec -i \"$_PC\" python3 - \"$MDIR\" \"$RH/nemotron-rsi-work/neon_bootstrap/_probe_r32_full\" \"$_PP\" <<'EOF_R32_PROBE' >> \"$W/logs/03-smoke.out\" 2>> \"$W/logs/03-smoke.err\"\n"
      ++ "import json, pathlib, re, shutil, sys, urllib.request\n"
      ++ "import torch\n"
      ++ "from safetensors import safe_open\n"
      ++ "from safetensors.torch import save_file\n"
      ++ "mdir = pathlib.Path(sys.argv[1])\n"
      ++ "pdir = pathlib.Path(sys.argv[2])\n"
      ++ "port = int(sys.argv[3])\n"
      ++ "idx = json.loads((mdir / 'model.safetensors.index.json').read_text(encoding='utf-8'))\n"
      ++ "wmap = idx['weight_map']\n"
      ++ "re_a = re.compile(r'^(?:backbone|model)\\.layers\\.(\\d+)\\.mixer\\.(q_proj|k_proj|v_proj|o_proj)\\.weight$')\n"
      ++ "re_s = re.compile(r'^(?:backbone|model)\\.layers\\.(\\d+)\\.mixer\\.shared_experts\\.(up_proj|down_proj)\\.weight$')\n"
      ++ "re_m = re.compile(r'^(?:backbone|model)\\.layers\\.(\\d+)\\.mixer\\.(out_proj)\\.weight$')\n"
      ++ "attn_l = {5, 12, 19, 26, 33, 42}\n"
      ++ "sh_l = {1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51}\n"
      ++ "mb_l = {0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50}\n"
      ++ "by_file = {}\n"
      ++ "for k, fname in wmap.items():\n"
      ++ "    ma, ms, mm = re_a.match(k), re_s.match(k), re_m.match(k)\n"
      ++ "    if (ma and int(ma.group(1)) in attn_l) or (ms and int(ms.group(1)) in sh_l) or (mm and int(mm.group(1)) in mb_l):\n"
      ++ "        by_file.setdefault(fname, []).append(k)\n"
      ++ "sd = {}\n"
      ++ "for fname, keys in sorted(by_file.items()):\n"
      ++ "    with safe_open(str(mdir / fname), framework='pt', device='cpu') as f:\n"
      ++ "        for k in keys:\n"
      ++ "            sl = f.get_slice(k)\n"
      ++ "            out_f, in_f = int(sl.get_shape()[0]), int(sl.get_shape()[1])\n"
      ++ "            mod = k[:-len('.weight')]\n"
      ++ "            sd[f'base_model.model.{mod}.lora_A.weight'] = torch.zeros((32, in_f), dtype=torch.bfloat16)\n"
      ++ "            sd[f'base_model.model.{mod}.lora_B.weight'] = torch.zeros((out_f, 32), dtype=torch.bfloat16)\n"
      ++ "assert len(sd) == 186, f'Expected 186 tensors (93 modules), got {len(sd)}'\n"
      ++ "if pdir.exists(): shutil.rmtree(pdir)\n"
      ++ "pdir.mkdir(parents=True, exist_ok=True)\n"
      ++ "save_file(sd, str(pdir / 'adapter_model.safetensors'))\n"
      ++ "(pdir / 'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','task_type':'CAUSAL_LM','r':32,'lora_alpha':64.0,'lora_dropout':0.0,'fan_in_fan_out':False,'bias':'none','target_modules':['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','out_proj']}), encoding='utf-8')\n"
      ++ "def _post(url, body):\n"
      ++ "    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'), headers={'Content-Type':'application/json'}, method='POST')\n"
      ++ "    with urllib.request.urlopen(req, timeout=60) as resp:\n"
      ++ "        return resp.status, resp.read().decode('utf-8')\n"
      ++ "try:\n"
      ++ "    st, txt = _post(f'http://127.0.0.1:{port}/v1/load_lora_adapter', {'lora_name':'_probe_r32_full','lora_path':str(pdir)})\n"
      ++ "    assert st == 200, f'load_lora_adapter failed: {st} {txt}'\n"
      ++ "    st2, txt2 = _post(f'http://127.0.0.1:{port}/v1/chat/completions', {'model':'_probe_r32_full','messages':[{'role':'user','content':'Return ONLY the integer 42.'}],'max_tokens':8,'temperature':0.0})\n"
      ++ "    assert st2 == 200 and 'choices' in json.loads(txt2), f'probe completion failed: {st2} {txt2}'\n"
      ++ "    print(f'R32_FULL_93MOD_LORA_PROBE_OK port={port}')\n"
      ++ "finally:\n"
      ++ "    try: _post(f'http://127.0.0.1:{port}/v1/unload_lora_adapter', {'lora_name':'_probe_r32_full'})\n"
      ++ "    except Exception: pass\n"
      ++ "    shutil.rmtree(pdir, ignore_errors=True)\n"
      ++ "EOF_R32_PROBE\n"
      ++ "  }; "
      ++ "  probe_r32_host \"$H1\" nemotron-parent 8101 || P_OK=false; "
      ++ "  if [ -n \"$H3\" ]; then probe_r32_host \"$H3\" nemotron-peer 8103 || P_OK=false; fi; "
      ++ "  \"$PY\" - \"$W/g0_smoke_receipt.json\" \"$P_OK\" <<'EOF_UPD'\n"
      ++ "import json, pathlib, sys\n"
      ++ "p = pathlib.Path(sys.argv[1])\n"
      ++ "ok = sys.argv[2] == 'true'\n"
      ++ "d = json.loads(p.read_text(encoding='utf-8'))\n"
      ++ "d['r32_full_lora_probe_ok'] = ok\n"
      ++ "if not ok:\n"
      ++ "    d['passed'] = False\n"
      ++ "    d['error_code'] = 'E_VLLM_R32_FULL_LORA_UNSUPPORTED'\n"
      ++ "p.write_text(json.dumps(d, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_UPD\n"
      ++ "fi; "
      ++ "cat \"$W/g0_smoke_receipt.json\""
    ),
    # Node 4: Fail-closed smoke gate
    L.condition 4 L.fail_closed_branches,
    # Node 5: Verify DEV_Wk corpus (AST+pytest+CUDA/CPU+Noble) + optional B0 DEV ORPO harvest + single-load Spark-2 manifest (CB1/CB2/CW1/CW2)
    L.shell 5 2400 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ resolve_rh
      ++ inject_fail "verify-dev-corpus"
      ++ "mkdir -p \"$W/corpus_w$WAVE\"; "
      ++ "DEV_POOL_EFF=\"$W/pools/${DEV_POOL_ID}.jsonl\"; "
      ++ "if [ \"$DEV_HOLD_GATE\" = \"1\" ]; then "
      ++ "  HOLD_N=\"${RSI_HOLD_PER_DOMAIN:-4}\"; SPLIT_SEED=\"${RSI_SPLIT_SEED:-20270101}\"; "
      ++ "  \"$PY\" \"$RSI/dev_hold_gate.py\" split-dev-pool "
      ++ "    --pool-file \"$DEV_POOL_EFF\" --out-dir \"$W/dev_hold_split\" "
      ++ "    --hold-per-domain \"$HOLD_N\" --seed \"$SPLIT_SEED\" "
      ++ "    > \"$W/logs/05-dev-hold-split.out\" 2> \"$W/logs/05-dev-hold-split.err\"; "
      ++ "  if [ \"$USE_RUST_TOOLS\" = \"1\" ]; then "
      ++ "    \"$RSI_TOOLS_BIN\" parity-gate dev-hold-split "
      ++ "      --input \"$DEV_POOL_EFF\" --out-dir \"$W/dev_hold_split_rust\" "
      ++ "      --hold-per-domain \"$HOLD_N\" --seed \"$SPLIT_SEED\" "
      ++ "      > \"$W/logs/05-rust-dev-hold-split.json\" 2> \"$W/logs/05-rust-dev-hold-split.err\"; "
      ++ "  fi; "
      ++ "  DEV_POOL_EFF=\"$W/dev_hold_split/dev_train.jsonl\"; "
      ++ "fi; "
      ++ "CAND_ARG=\"\"; if [ -n \"${RSI_DEV_CANDIDATES_JSONL:-}\" ]; then CAND_ARG=\"--candidates ${RSI_DEV_CANDIDATES_JSONL}\"; fi; "
      ++ "SW_ARG=\"\"; "
      ++ "if [ -n \"$SELF_WINS_JSONL\" ]; then "
      ++ "  if [ ! -f \"$SELF_WINS_JSONL\" ]; then echo \"E_SELF_WINS_MISSING:$SELF_WINS_JSONL\" >&2; exit 1; fi; "
      ++ "  SW_ARG=\"--self-wins-jsonl $SELF_WINS_JSONL\"; "
      ++ "fi; "
      ++ "W2_ARGS=\"--last-sixth-lr-scale $LAST_SIXTH_LR_SCALE\"; "
      ++ "if [ -n \"$STEPS_NSSA\" ]; then W2_ARGS=\"$W2_ARGS --steps-nssa $STEPS_NSSA\"; fi; "
      ++ "if [ -n \"$STEPS_TRITON\" ]; then W2_ARGS=\"$W2_ARGS --steps-triton $STEPS_TRITON\"; fi; "
      ++ "if [ -n \"$STEPS_PYFIX\" ]; then W2_ARGS=\"$W2_ARGS --steps-pyfix $STEPS_PYFIX\"; fi; "
      ++ "if [ \"$ENGRAM_NGRAMS\" = \"1\" ]; then W2_ARGS=\"$W2_ARGS --engram-ngrams\"; fi; "
      ++ "TCALLS=\"${RSI_TEACHER_CALLS:-12}\"; if [ \"$REGIME\" = \"sleep_consolidation\" ]; then TCALLS=0; fi; "
      ++ "REMOTE_ARGS=\"\"; "
      ++ "if [ \"$MODE\" = \"spark_gpu\" ]; then "
      ++ "  RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/$WAVE_TAG\"; "
      ++ "  MDIR=\"${RSI_BASE_MODEL_DIR:-$RH/models/$BASE_MODEL}\"; "
      ++ "  PREV_ADAPTER=\"${RSI_PARENT_ADAPTER_DIR:-$RH/nemotron-rsi-work/neon_bootstrap/B0_v58_blend}\"; "
      ++ "  if [ \"$WAVE\" -gt 1 ] && [ -z \"${RSI_PARENT_ADAPTER_DIR:-}\" ] && [ \"$ROUTED\" != \"1\" ]; then PREV_ADAPTER=\"$RH/nemotron-rsi-work/neon_bootstrap/$PREV_WAVE_TAG/adapters/$PARENT_ARM\"; fi; "
      ++ "  REMOTE_ARGS=\"--remote-work-dir $RDIR --base-model-dir $MDIR --b-prev-adapter $PREV_ADAPTER\"; "
      ++ "fi; "
      ++ "ROUTED_ARGS=\"\"; "
      ++ "if [ \"$ROUTED\" = \"1\" ]; then "
      ++ "  B0_ROLLOUTS=\"$W/corpus_w$WAVE/b0_dev_rollouts.jsonl\"; "
      ++ "  if [ -n \"${RSI_B0_DEV_ROLLOUTS_JSONL:-}\" ] && [ -f \"${RSI_B0_DEV_ROLLOUTS_JSONL}\" ] && [ ! -f \"$B0_ROLLOUTS\" ]; then "
      ++ "    \"$PY\" - \"${RSI_B0_DEV_ROLLOUTS_JSONL}\" <<'EOF_B0_VERIFY' > \"$W/logs/05-b0-harvest.out\" 2> \"$W/logs/05-b0-harvest.err\"\n"
      ++ "import json, pathlib, sys\n"
      ++ "p = pathlib.Path(sys.argv[1])\n"
      ++ "lines = [ln for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]\n"
      ++ "if not lines:\n"
      ++ "    raise SystemExit(f'E_B0_ROLLOUTS_EMPTY: {p}')\n"
      ++ "for idx, ln in enumerate(lines, 1):\n"
      ++ "    obj = json.loads(ln)\n"
      ++ "    if not isinstance(obj, dict):\n"
      ++ "        raise SystemExit(f'E_B0_ROLLOUTS_NOT_OBJECT: {p}:{idx}')\n"
      ++ "print(f'REUSED_VERIFIED_B0_ROLLOUTS rows={len(lines)} src={p}')\n"
      ++ "EOF_B0_VERIFY\n"
      ++ "    cp \"${RSI_B0_DEV_ROLLOUTS_JSONL}\" \"$B0_ROLLOUTS\"; "
      ++ "  fi; "
      ++ "  if [ ! -f \"$B0_ROLLOUTS\" ]; then "
      ++ "    HARVEST_ARM=\"$PARENT_ARM\"; "
      ++ "    if [ \"$WAVE\" -gt 1 ] && [ -z \"${RSI_PARENT_ADAPTER_DIR:-}\" ]; then HARVEST_ARM=\"B0_v58_blend\"; fi; "
      ++ "    if [ \"$MODE\" = \"spark_gpu\" ]; then "
      ++ "      PARENT_RDIR=\"${RSI_PARENT_ADAPTER_DIR:-$RH/nemotron-rsi-work/neon_bootstrap/B0_v58_blend}\"; "
      ++ "      if [ \"$WAVE\" -gt 1 ] && [ -z \"${RSI_PARENT_ADAPTER_DIR:-}\" ] && [ \"$HARVEST_ARM\" != \"B0_v58_blend\" ]; then PARENT_RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/$PREV_WAVE_TAG/adapters/$HARVEST_ARM\"; fi; "
      ++ "      \"$PY\" - \"$RH\" \"$BASE_MODEL\" \"$ENDPOINT\" \"${RSI_FORK_HOST:?RSI_FORK_HOST required}\" \"${RSI_PARENT_HOST:?RSI_PARENT_HOST required}\" \"$HARVEST_ARM\" \"$PARENT_RDIR\" <<'EOF_B0_LOAD' > \"$W/logs/05-b0-load.out\" 2> \"$W/logs/05-b0-load.err\"\n"
      ++ "import sys\n"
      ++ "sys.path.insert(0, 'tools/nemotron-rsi')\n"
      ++ "import vllm_hot_lora as vhl\n"
      ++ "rh, base, ep1, h2, h1, p_arm, p_dir = sys.argv[1:]\n"
      ++ "allowed = f'{rh.rstrip(\"/\")}/nemotron-rsi-work'\n"
      ++ "vhl.sync_and_hot_swap(ep1, {p_arm: p_dir}, base_model_id=base, src_host=h2, dst_host=h1, reset_prefix_cache=True, require_prefix_cache_reset=True, allowed_root=allowed)\n"
      ++ "EOF_B0_LOAD\n"
      ++ "    fi; "
      ++ "    \"$PY\" \"$RSI/parity_arena_gen.py\" harvest-b0-dev-negatives "
      ++ "      --pool-file \"$DEV_POOL_EFF\" --out \"$B0_ROLLOUTS\" "
      ++ "      --ws \"$W\" --endpoint \"$ENDPOINT\" --model \"$HARVEST_ARM\" --mode \"$MODE\" "
      ++ "      > \"$W/logs/05-b0-harvest.out\" 2> \"$W/logs/05-b0-harvest.err\"; "
      ++ "  fi; "
      ++ "  ROUTED_ARGS=\"--routed-specialists --b0-dev-rollouts $B0_ROLLOUTS --orpo-lambda ${RSI_ORPO_LAMBDA:-0.10}\"; "
      ++ "fi; "
      ++ "\"$PY\" \"$RSI/neon_bootstrap_corpus.py\" verify-dev-corpus "
      ++ "--regime \"$REGIME\" --wave \"$WAVE\" --dev-pool \"$DEV_POOL_EFF\" "
      ++ "--exclude-pools-dir \"$W/pools\" --out-dir \"$W/corpus_w$WAVE\" "
      ++ "--b0-manifest \"$W/b0_v58_blend/b0_manifest.json\" --mode \"$MODE\" "
      ++ "--candidate-arm \"$CAND_ARM\" --placebo-arm \"$PLACEBO_ARM\" "
      ++ "--teacher-calls \"$TCALLS\" --max-steps \"${RSI_MAX_STEPS:-68}\" --replay-every-n-steps \"${RSI_REPLAY_EVERY_N_STEPS:-2}\" $CAND_ARG $SW_ARG $W2_ARGS $REMOTE_ARGS $ROUTED_ARGS "
      ++ "> \"$W/logs/05-corpus.out\" 2> \"$W/logs/05-corpus.err\"; "
      ++ "\"$PY\" - \"$W/corpus_w$WAVE\" \"$WAVE\" \"$TRAIN_SHARDS\" <<'EOF_SHARD_META' >> \"$W/logs/05-corpus.out\" 2>> \"$W/logs/05-corpus.err\"\n"
      ++ "import hashlib, json, math, pathlib, sys\n"
      ++ "cdir, wave, train_shards = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])\n"
      ++ "if train_shards < 1:\n"
      ++ "    raise SystemExit(f'E_INVALID_TRAIN_SHARDS: {train_shards}')\n"
      ++ "mp = cdir / f'trainer_manifest_w{wave}.json'\n"
      ++ "rp = cdir / f'dev_corpus_receipt_w{wave}.json'\n"
      ++ "m = json.loads(mp.read_text(encoding='utf-8'))\n"
      ++ "r = json.loads(rp.read_text(encoding='utf-8'))\n"
      ++ "grad_accum = int(m.get('grad_accum', 2))\n"
      ++ "max_ep = float(m.get('max_epochs', 2.5))\n"
      ++ "for j in m.get('jobs') or []:\n"
      ++ "    sft_local = cdir / pathlib.Path(str(j['sft_jsonl'])).name\n"
      ++ "    n_pos = sum(1 for ln in sft_local.read_text(encoding='utf-8').splitlines() if ln.strip()) if sft_local.is_file() else 36\n"
      ++ "    need_ep = math.ceil(((int(j.get('max_steps', 16)) * grad_accum) / max(1.0, float(n_pos))) * 10.0) / 10.0 + 0.5\n"
      ++ "    if need_ep > max_ep:\n"
      ++ "        max_ep = need_ep\n"
      ++ "m['max_epochs'] = round(max_ep, 2)\n"
      ++ "m['train_shards'] = train_shards\n"
      ++ "m['shard_plan'] = [[str(j['adapter_name']) for idx, j in enumerate(m.get('jobs') or []) if idx % train_shards == s] for s in range(train_shards)]\n"
      ++ "mp.write_text(json.dumps(m, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "r['train_shards'] = train_shards\n"
      ++ "r['trainer_manifest_sha256'] = hashlib.sha256(json.dumps(m, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()\n"
      ++ "rp.write_text(json.dumps(r, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_SHARD_META\n"
      ++ "if [ \"$ROUTED\" = \"1\" ] && [ \"$USE_RUST_TOOLS\" = \"1\" ] && [ -f \"$W/corpus_w$WAVE/router_state.json\" ]; then "
      ++ "  if ! \"$RSI_TOOLS_BIN\" domain-router verify --state \"$W/corpus_w$WAVE/router_state.json\" > \"$W/logs/05-router-verify.json\" 2> \"$W/logs/05-router-verify.err\"; then "
      ++ "    cat \"$W/logs/05-router-verify.err\" >&2; exit 1; "
      ++ "  fi; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 6: SCP all corpus jsonls + trainer modules -> Single 60GB BF16 load on Spark 2 -> fail-closed receipt check (CB2)
    L.shell 6 6000 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ resolve_rh
      ++ inject_fail "train-bk-and-placebo-spark2"
      ++ "CDIR=\"$W/corpus_w$WAVE\"; "
      ++ "MANIFEST=\"$CDIR/trainer_manifest_w$WAVE.json\"; "
      ++ "if [ \"$MODE\" = \"cpu_smoke\" ]; then "
      ++ "  \"$PY\" - \"$MANIFEST\" \"$CDIR\" \"$CDIR/trainer_receipt_w$WAVE.json\" <<'EOF_SMOKE_TR'\n"
      ++ "import json, pathlib, sys\n"
      ++ "m = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
      ++ "cdir = pathlib.Path(sys.argv[2])\n"
      ++ "out_p = pathlib.Path(sys.argv[3])\n"
      ++ "jobs_out = []\n"
      ++ "for j in m['jobs']:\n"
      ++ "    an = str(j['adapter_name'])\n"
      ++ "    ad = cdir / 'adapters' / an\n"
      ++ "    ad.mkdir(parents=True, exist_ok=True)\n"
      ++ "    (ad / 'adapter_config.json').write_text(json.dumps({'adapter_name': an, 'mode': 'cpu_smoke', 'single_load_multi_job': True, 'max_steps': int(j.get('max_steps', 0)), 'last_sixth_lr_scale': float(j.get('last_sixth_lr_scale', 1.0)), 'placebo': bool(j.get('placebo_shuffled'))}) + '\\n', encoding='utf-8')\n"
      ++ "    jobs_out.append({'adapter_name': an, 'skipped': False, 'max_steps': int(j.get('max_steps', 0)), 'adapter_dir': str(ad)})\n"
      ++ "out_p.write_text(json.dumps({'status': 'ok', 'mode': 'cpu_smoke', 'manifest': sys.argv[1], 'train_shards': int(m.get('train_shards', 1)), 'last_sixth_lr_scale': float(m.get('last_sixth_lr_scale', 1.0)), 'engram_ngrams': bool(m.get('engram_ngrams', False)), 'jobs': jobs_out}) + '\\n', encoding='utf-8')\n"
      ++ "EOF_SMOKE_TR\n"
      ++ "  printf '%s' \"$W\"; exit 0; "
      ++ "fi; "
      ++ "H2=\"${RSI_FORK_HOST:?RSI_FORK_HOST required in spark_gpu mode}\"; "
      ++ "RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/$WAVE_TAG\"; "
      ++ "REUSED_TR=0; "
      ++ "NEED_ADAPTERS=$(\"$PY\" -c \"import json, sys; m=json.load(open(sys.argv[1])); print(' '.join(str(j['adapter_name']) for j in m['jobs']))\" \"$MANIFEST\"); "
      ++ "ALL_REMOTE_OK=1; "
      ++ "if ssh -o BatchMode=yes $JOPT \"$H2\" \"test -f '$RDIR/trainer_receipt_w$WAVE.json'\"; then "
      ++ "  for _AD in $NEED_ADAPTERS; do "
      ++ "    ssh -o BatchMode=yes $JOPT \"$H2\" \"test -f '$RDIR/adapters/$_AD/adapter_model.safetensors'\" || { ALL_REMOTE_OK=0; break; }; "
      ++ "  done; "
      ++ "else ALL_REMOTE_OK=0; fi; "
      ++ "if [ \"$ALL_REMOTE_OK\" -eq 1 ]; then "
      ++ "  ( scp -o BatchMode=yes $JOPT \"$H2:$RDIR/trainer_receipt_w$WAVE.json\" \"$CDIR/trainer_receipt_w$WAVE.json\" "
      ++ "    && \"$PY\" -c \"import json, sys; m=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); assert r.get('model_arch')==m.get('model_arch') and int(r.get('lora_rank',0))==int(m.get('lora_rank',0)); need={str(j['adapter_name']): int(j.get('max_steps',0)) for j in m['jobs']}; jobs={j.get('adapter_name'): j for j in (r.get('jobs') or []) if not j.get('skipped')}; assert set(need.keys()).issubset(jobs.keys()) and all(len(str(jobs[n].get('weights_sha256') or ''))==64 and (int(jobs[n].get('max_steps', need[n]))==need[n]) for n in need)\" \"$MANIFEST\" \"$CDIR/trainer_receipt_w$WAVE.json\" "
      ++ "    && echo \"REUSED_VERIFIED_TRAINER_RECEIPT wave_tag=$WAVE_TAG\" > \"$W/logs/06-train.out\" "
      ++ "  ) && REUSED_TR=1 || REUSED_TR=0; "
      ++ "fi; "
      ++ "if [ \"$REUSED_TR\" -eq 0 ]; then "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H2\" \"mkdir -p '$RDIR/adapters'\" && "
      ++ "  if [ \"$ROUTED\" = \"1\" ]; then "
      ++ "    DATA_FILES=$(\"$PY\" -c \"import json, os, sys; m=json.load(open(sys.argv[1])); cdir=sys.argv[2]; fs=sorted({os.path.join(cdir, os.path.basename(j[k])) for j in m['jobs'] for k in ('sft_jsonl','replay_jsonl')}); print(' '.join(fs))\" \"$MANIFEST\" \"$CDIR\"); "
      ++ "    scp -o BatchMode=yes $JOPT \"$MANIFEST\" $DATA_FILES "
      ++ "      \"$RSI/routed_skill_trainer.py\" \"$RSI/repair_diff_distill.py\" "
      ++ "      \"$RSI/lora_weight_surgery.py\" \"$RSI/logit_margin_probe.py\" "
      ++ "      \"$H2:$RDIR/\"; "
      ++ "  else "
      ++ "    scp -o BatchMode=yes $JOPT "
      ++ "      \"$MANIFEST\" "
      ++ "      \"$CDIR/sft_b$WAVE.jsonl\" \"$CDIR/replay_b$WAVE.jsonl\" "
      ++ "      \"$CDIR/sft_placebo_b$WAVE.jsonl\" \"$CDIR/replay_placebo_b$WAVE.jsonl\" "
      ++ "      \"$RSI/routed_skill_trainer.py\" \"$RSI/repair_diff_distill.py\" "
      ++ "      \"$RSI/lora_weight_surgery.py\" \"$RSI/logit_margin_probe.py\" "
      ++ "      \"$H2:$RDIR/\"; "
      ++ "  fi && "
      ++ "  if [ \"$TRAIN_SHARDS\" -gt 1 ] && [ -n \"${RSI_TRAIN_SHARD_HOSTS:-}\" ]; then "
      ++ "    \"$PY\" - \"$MANIFEST\" \"$CDIR\" \"$RDIR\" \"$WAVE\" \"$TRAIN_SHARDS\" <<'EOF_SHARD_SPLIT'\n"
      ++ "import json, pathlib, sys\n"
      ++ "mp, cdir, rdir, wave_s, n_s = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])\n"
      ++ "m = json.loads(mp.read_text(encoding='utf-8'))\n"
      ++ "jobs = list(m.get('jobs') or [])\n"
      ++ "for s in range(n_s):\n"
      ++ "    sm = dict(m)\n"
      ++ "    sm['jobs'] = [j for idx, j in enumerate(jobs) if idx % n_s == s]\n"
      ++ "    sm['out_receipt'] = f'{rdir}/trainer_receipt_w{wave_s}_shard_{s}.json'\n"
      ++ "    sm['train_shard_index'] = s\n"
      ++ "    (cdir / f'trainer_manifest_w{wave_s}_shard_{s}.json').write_text(json.dumps(sm, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_SHARD_SPLIT\n"
      ++ "    SHARD_PIDS=\"\"; SHARD_IDX=0; "
      ++ "    for _SH in ${RSI_TRAIN_SHARD_HOSTS}; do "
      ++ "      [ \"$SHARD_IDX\" -lt \"$TRAIN_SHARDS\" ] || break; "
      ++ "      _SM=\"$CDIR/trainer_manifest_w${WAVE}_shard_${SHARD_IDX}.json\"; "
      ++ "      ( ssh -o BatchMode=yes $JOPT \"$_SH\" \"mkdir -p '$RDIR/adapters'\" "
      ++ "        && scp -o BatchMode=yes $JOPT \"$_SM\" \"$RSI/routed_skill_trainer.py\" \"$RSI/repair_diff_distill.py\" \"$RSI/lora_weight_surgery.py\" \"$RSI/logit_margin_probe.py\" \"$_SH:$RDIR/\" "
      ++ "        && if [ \"$_SH\" != \"$H2\" ]; then scp -o BatchMode=yes $JOPT \"$CDIR\"/*.jsonl \"$_SH:$RDIR/\"; fi "
      ++ "        && ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 $JOPT \"$_SH\" \"docker rm -f nemotron-trainer-shard-${SHARD_IDX} 2>/dev/null || true; docker run --rm --name nemotron-trainer-shard-${SHARD_IDX} --device nvidia.com/gpu=all --ipc=host --network none --entrypoint sh -e PYTHONPATH='$RDIR' -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e RSI_STEPS_NSSA='$STEPS_NSSA' -e RSI_STEPS_TRITON='$STEPS_TRITON' -e RSI_STEPS_PYFIX='$STEPS_PYFIX' -e RSI_LAST_SIXTH_LR_SCALE='$LAST_SIXTH_LR_SCALE' -e RSI_ENGRAM_NGRAMS='$ENGRAM_NGRAMS' -e RSI_TRAIN_SHARDS='$TRAIN_SHARDS' -v '$RH/models:$RH/models:ro' -v '$RH/nemotron-rsi-work:$RH/nemotron-rsi-work' '$TRAIN_IMG' -c \\\"python3 -u '$RDIR/routed_skill_trainer.py' --manifest '$RDIR/trainer_manifest_w${WAVE}_shard_${SHARD_IDX}.json' && chmod -R a+rX '$RDIR'\\\"\" "
      ++ "        && scp -o BatchMode=yes $JOPT \"$_SH:$RDIR/trainer_receipt_w${WAVE}_shard_${SHARD_IDX}.json\" \"$CDIR/trainer_receipt_w${WAVE}_shard_${SHARD_IDX}.json\" "
      ++ "        && if [ \"$_SH\" != \"$H2\" ]; then scp -r -o BatchMode=yes $JOPT \"$_SH:$RDIR/adapters/.\" \"$CDIR/adapters_shard_${SHARD_IDX}/\" && scp -r -o BatchMode=yes $JOPT \"$CDIR/adapters_shard_${SHARD_IDX}/.\" \"$H2:$RDIR/adapters/\"; fi "
      ++ "      ) > \"$W/logs/06-train-shard-${SHARD_IDX}.out\" 2> \"$W/logs/06-train-shard-${SHARD_IDX}.err\" & SHARD_PIDS=\"$SHARD_PIDS $!\"; "
      ++ "      SHARD_IDX=$((SHARD_IDX + 1)); "
      ++ "    done; "
      ++ "    SHARD_RC=0; for _SP in $SHARD_PIDS; do wait \"$_SP\" || SHARD_RC=$?; done; "
      ++ "    if [ \"$SHARD_RC\" -ne 0 ]; then exit \"$SHARD_RC\"; fi; "
      ++ "    \"$PY\" - \"$CDIR\" \"$WAVE\" \"$TRAIN_SHARDS\" \"$CDIR/trainer_receipt_w$WAVE.json\" <<'EOF_SHARD_MERGE'\n"
      ++ "import json, pathlib, sys\n"
      ++ "cdir, wave_s, n_s, out_p = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4])\n"
      ++ "merged_jobs = []\n"
      ++ "base = None\n"
      ++ "for s in range(n_s):\n"
      ++ "    sr = json.loads((cdir / f'trainer_receipt_w{wave_s}_shard_{s}.json').read_text(encoding='utf-8'))\n"
      ++ "    if base is None:\n"
      ++ "        base = dict(sr)\n"
      ++ "    merged_jobs.extend(sr.get('jobs') or [])\n"
      ++ "base['jobs'] = merged_jobs\n"
      ++ "base['train_shards'] = n_s\n"
      ++ "out_p.write_text(json.dumps(base, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_SHARD_MERGE\n"
      ++ "    scp -o BatchMode=yes $JOPT \"$CDIR/trainer_receipt_w$WAVE.json\" \"$H2:$RDIR/trainer_receipt_w$WAVE.json\"; "
      ++ "  else "
      ++ "    ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 $JOPT \"$H2\" \"docker rm -f nemotron-trainer-daemon 2>/dev/null || true; docker run --rm --name nemotron-trainer-daemon --device nvidia.com/gpu=all --ipc=host --network none --entrypoint sh -e PYTHONPATH='$RDIR' -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e RSI_STEPS_NSSA='$STEPS_NSSA' -e RSI_STEPS_TRITON='$STEPS_TRITON' -e RSI_STEPS_PYFIX='$STEPS_PYFIX' -e RSI_LAST_SIXTH_LR_SCALE='$LAST_SIXTH_LR_SCALE' -e RSI_ENGRAM_NGRAMS='$ENGRAM_NGRAMS' -e RSI_TRAIN_SHARDS='$TRAIN_SHARDS' -v '$RH/models:$RH/models:ro' -v '$RH/nemotron-rsi-work:$RH/nemotron-rsi-work' '$TRAIN_IMG' -c \\\"python3 -u '$RDIR/routed_skill_trainer.py' --manifest '$RDIR/trainer_manifest_w$WAVE.json' && chmod -R a+rX '$RDIR'\\\"\" "
      ++ "      > \"$W/logs/06-train.out\" 2> \"$W/logs/06-train.err\" && "
      ++ "    scp -o BatchMode=yes $JOPT \"$H2:$RDIR/trainer_receipt_w$WAVE.json\" \"$CDIR/trainer_receipt_w$WAVE.json\"; "
      ++ "  fi; "
      ++ "fi && "
      ++ "\"$PY\" -c \"import json, sys; m=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); jobs=r.get('jobs') or []; exp=len(m['jobs']); assert len(jobs)>=exp, f'expected >={exp} jobs: {r}'; bad=[j for j in jobs if j.get('skipped') or not (j.get('adapter_dir') or j.get('out_adapter_dir'))]; assert not bad, f'skipped/missing adapter jobs: {bad}'\" \"$MANIFEST\" \"$CDIR/trainer_receipt_w$WAVE.json\" && "
      ++ "printf '%s' \"$W\""
    ),
    # Node 7: Hot-swap PARENT_ARM + all trained adapters onto BOTH Sparks 1 & 3 + fail-closed HTTP 200 reset + optional DEV_HOLD fast-fail gate (CB3)
    L.shell 7 1800 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ resolve_rh
      ++ inject_fail "hotswap-adapters-sparks13"
      ++ "MANIFEST=\"$W/corpus_w$WAVE/trainer_manifest_w$WAVE.json\"; "
      ++ "if [ \"$MODE\" = \"cpu_smoke\" ]; then "
      ++ "  \"$PY\" - \"$MANIFEST\" \"$W/corpus_w$WAVE\" \"$PARENT_ARM\" \"$W/07-hotswap.json\" <<'EOF_SMOKE_HS'\n"
      ++ "import hashlib, json, pathlib, sys\n"
      ++ "m = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
      ++ "cdir = pathlib.Path(sys.argv[2])\n"
      ++ "p_arm = sys.argv[3]\n"
      ++ "out_p = pathlib.Path(sys.argv[4])\n"
      ++ "loaded = [p_arm] + [str(j['adapter_name']) for j in m['jobs']]\n"
      ++ "vshas = {}\n"
      ++ "for j in m['jobs']:\n"
      ++ "    an = str(j['adapter_name'])\n"
      ++ "    cfg = cdir / 'adapters' / an / 'adapter_config.json'\n"
      ++ "    if cfg.is_file():\n"
      ++ "        vshas[an] = hashlib.sha256(cfg.read_bytes()).hexdigest()\n"
      ++ "out = {'mode': 'cpu_smoke', 'loaded': loaded, 'prefix_cache_reset': '200', 'verified_adapter_sha256s': vshas}\n"
      ++ "txt = json.dumps(out, sort_keys=True) + '\\n'\n"
      ++ "out_p.write_text(txt, encoding='utf-8')\n"
      ++ "print(txt)\n"
      ++ "EOF_SMOKE_HS\n"
      ++ "  cp \"$W/07-hotswap.json\" \"$W/logs/07-hotswap.json\"; "
      ++ "else "
      ++ "  PARENT_RDIR=\"${RSI_PARENT_ADAPTER_DIR:-$RH/nemotron-rsi-work/neon_bootstrap/B0_v58_blend}\"; "
      ++ "  PREV_ADAPTERS_ROOT=\"${RSI_PARENT_ADAPTERS_DIR:-$RH/nemotron-rsi-work/neon_bootstrap/$PREV_WAVE_TAG/adapters}\"; "
      ++ "  if [ \"$WAVE\" -gt 1 ] && [ -z \"${RSI_PARENT_ADAPTER_DIR:-}\" ] && [ \"$ROUTED\" != \"1\" ]; then PARENT_RDIR=\"$PREV_ADAPTERS_ROOT/$PARENT_ARM\"; fi; "
      ++ "  CAND_RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/$WAVE_TAG/adapters/$CAND_ARM\"; "
      ++ "  PLACEBO_RDIR=\"$RH/nemotron-rsi-work/neon_bootstrap/$WAVE_TAG/adapters/$PLACEBO_ARM\"; "
      ++ "  \"$PY\" - \"$RH\" \"$BASE_MODEL\" \"$ENDPOINT\" \"$PEER_ENDPOINT\" \"${RSI_FORK_HOST:?RSI_FORK_HOST required}\" \"${RSI_PARENT_HOST:?RSI_PARENT_HOST required}\" \"${RSI_PEER_HOST:-}\" \"$PARENT_ARM\" \"$PARENT_RDIR\" \"$CAND_ARM\" \"$CAND_RDIR\" \"$PLACEBO_ARM\" \"$PLACEBO_RDIR\" \"$W/07-hotswap.json\" \"$ROUTED\" \"$MANIFEST\" \"${RSI_PARENT_ROUTER_STATE:-}\" \"$PREV_ADAPTERS_ROOT\" \"$WAVE\" <<'EOF_SWAP' > \"$W/logs/07-hotswap.out\" 2> \"$W/logs/07-hotswap.err\"\n"
      ++ "import json, pathlib, sys\n"
      ++ "sys.path.insert(0, 'tools/nemotron-rsi')\n"
      ++ "import vllm_hot_lora as vhl\n"
      ++ "rh, base, ep1, ep3, h2, h1, h3, p_arm, p_dir, c_arm, c_dir, pl_arm, pl_dir, out_p, routed_flag, manifest_p, p_router_p, prev_ad_root, wave_s = sys.argv[1:]\n"
      ++ "allowed = f'{rh.rstrip(\"/\")}/nemotron-rsi-work'\n"
      ++ "amap = {p_arm: p_dir, c_arm: c_dir, pl_arm: pl_dir}\n"
      ++ "req_promotable = [c_arm]\n"
      ++ "if routed_flag == '1':\n"
      ++ "    m = json.loads(pathlib.Path(manifest_p).read_text(encoding='utf-8'))\n"
      ++ "    b0_dir = f'{rh.rstrip(\"/\")}/nemotron-rsi-work/neon_bootstrap/B0_v58_blend'\n"
      ++ "    amap = {'B0_v58_blend': b0_dir}\n"
      ++ "    if p_router_p and pathlib.Path(p_router_p).is_file():\n"
      ++ "        prs = json.loads(pathlib.Path(p_router_p).read_text(encoding='utf-8'))\n"
      ++ "        for ad in (prs.get('candidate_adapters') or {}).values():\n"
      ++ "            ad_s = str(ad)\n"
      ++ "            if not ad_s or ad_s == 'B0_v58_blend':\n"
      ++ "                continue\n"
      ++ "            amap[ad_s] = f'{prev_ad_root.rstrip(\"/\")}/{ad_s}'\n"
      ++ "    elif int(wave_s) > 1 and p_arm != 'B0_v58_blend' and p_dir == b0_dir:\n"
      ++ "        for slot in ('nssa', 'triton', 'pyfix_sys'):\n"
      ++ "            ad_s = f'{p_arm}_{slot}'\n"
      ++ "            if ad_s != 'B0_v58_blend':\n"
      ++ "                amap[ad_s] = f'{prev_ad_root.rstrip(\"/\")}/{ad_s}'\n"
      ++ "    elif p_arm != 'B0_v58_blend':\n"
      ++ "        amap[p_arm] = p_dir\n"
      ++ "    req_promotable = []\n"
      ++ "    for j in m['jobs']:\n"
      ++ "        an = str(j['adapter_name'])\n"
      ++ "        amap[an] = str(j['out_adapter_dir'])\n"
      ++ "        if bool(j.get('promotable', False)):\n"
      ++ "            req_promotable.append(an)\n"
      ++ "rc1 = vhl.sync_and_hot_swap(ep1, amap, base_model_id=base, src_host=h2, dst_host=h1, reset_prefix_cache=True, require_prefix_cache_reset=True, allowed_root=allowed)\n"
      ++ "rc3 = None\n"
      ++ "if h3:\n"
      ++ "    rc3 = vhl.sync_and_hot_swap(ep3, amap, base_model_id=base, src_host=h2, dst_host=h3, reset_prefix_cache=True, require_prefix_cache_reset=True, allowed_root=allowed)\n"
      ++ "if not bool(rc1.get('sha256_all_verified')):\n"
      ++ "    raise SystemExit('E_HOTSWAP_SHA_UNVERIFIED: spark1 sha256_all_verified is false')\n"
      ++ "vshas = {k: (v.get('adapter_model.safetensors') or '') for k, v in (rc1.get('sync') or {}).get('verified_sha256s', {}).items()}\n"
      ++ "missing = [n for n in req_promotable if len(str(vshas.get(n) or '')) != 64]\n"
      ++ "if missing:\n"
      ++ "    raise SystemExit(f'E_HOTSWAP_SHA_MISSING: missing verified safetensors SHA for {missing}')\n"
      ++ "if rc3 is not None:\n"
      ++ "    if not bool(rc3.get('sha256_all_verified')):\n"
      ++ "        raise SystemExit('E_HOTSWAP_SHA_UNVERIFIED: spark3 sha256_all_verified is false')\n"
      ++ "    vshas3 = {k: (v.get('adapter_model.safetensors') or '') for k, v in (rc3.get('sync') or {}).get('verified_sha256s', {}).items()}\n"
      ++ "    bad3 = [n for n in sorted(amap.keys()) if len(str(vshas3.get(n) or '')) != 64 or vshas3.get(n) != vshas.get(n)]\n"
      ++ "    if bad3:\n"
      ++ "        raise SystemExit(f'E_HOTSWAP_SPARK3_SHA_MISMATCH: spark3 verified safetensors SHA mismatch for {bad3}')\n"
      ++ "out = {'mode': 'spark_gpu', 'routed_specialists': routed_flag == '1', 'allowed_root': allowed, 'loaded': sorted(amap.keys()), 'spark1': rc1, 'spark3': rc3, 'verified_adapter_sha256s': vshas}\n"
      ++ "txt = json.dumps(out, indent=2, sort_keys=True) + '\\n'\n"
      ++ "open(out_p, 'w', encoding='utf-8').write(txt)\n"
      ++ "print(txt)\n"
      ++ "EOF_SWAP\n"
      ++ "  cp \"$W/07-hotswap.json\" \"$W/logs/07-hotswap.json\"; "
      ++ "fi; "
      ++ "if [ \"$DEV_HOLD_GATE\" = \"1\" ]; then "
      ++ "  DH_WS=\"$W/dev_hold_eval\"; mkdir -p \"$DH_WS/evals\" \"$DH_WS/logs\"; "
      ++ "  HFILE=\"$W/dev_hold_split/dev_hold.jsonl\"; "
      ++ "  RSTATE=\"$W/corpus_w$WAVE/router_state.json\"; "
      ++ "  DH_CAND_EP=\"$PEER_ENDPOINT\"; "
      ++ "  if [ \"$MODE\" = \"spark_gpu\" ] && [ -z \"${RSI_PEER_HOST:-}\" ] && [ -z \"${RSI_PEER_ENDPOINT:-}\" ]; then DH_CAND_EP=\"$ENDPOINT\"; fi; "
      ++ "  P_RARGS=\"\"; if [ \"$ROUTED\" = \"1\" ] && [ -n \"${RSI_PARENT_ROUTER_STATE:-}\" ]; then P_RARGS=\"--router-state ${RSI_PARENT_ROUTER_STATE} --router-role candidate\"; fi; "
      ++ "  C_RARGS=\"\"; if [ \"$ROUTED\" = \"1\" ] && [ -f \"$RSTATE\" ]; then C_RARGS=\"--router-state $RSTATE --router-role candidate\"; fi; "
      ++ "  ( \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane --pool-file \"$HFILE\" --ws \"$DH_WS\" --arm \"$PARENT_ARM\" --endpoint \"$ENDPOINT\" --model \"$PARENT_ARM\" --mode \"$MODE\" $P_RARGS "
      ++ "    && \"$PY\" \"$RSI/parity_arena_gen.py\" eval-cuda-lane --pool-file \"$HFILE\" --ws \"$DH_WS\" --arm \"$PARENT_ARM\" --endpoint \"$ENDPOINT\" --model \"$PARENT_ARM\" --mode \"$MODE\" $P_RARGS "
      ++ "  ) > \"$W/logs/07-dev-hold-parent.out\" 2> \"$W/logs/07-dev-hold-parent.err\" & DH_P1=$!; "
      ++ "  ( \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane --pool-file \"$HFILE\" --ws \"$DH_WS\" --arm \"$CAND_ARM\" --endpoint \"$DH_CAND_EP\" --model \"$CAND_ARM\" --mode \"$MODE\" $C_RARGS "
      ++ "    && \"$PY\" \"$RSI/parity_arena_gen.py\" eval-cuda-lane --pool-file \"$HFILE\" --ws \"$DH_WS\" --arm \"$CAND_ARM\" --endpoint \"$DH_CAND_EP\" --model \"$CAND_ARM\" --mode \"$MODE\" $C_RARGS "
      ++ "  ) > \"$W/logs/07-dev-hold-cand.out\" 2> \"$W/logs/07-dev-hold-cand.err\" & DH_P2=$!; "
      ++ "  DH_RC=0; wait \"$DH_P1\" || DH_RC=$?; wait \"$DH_P2\" || DH_RC=$?; "
      ++ "  if [ \"$DH_RC\" -ne 0 ]; then exit \"$DH_RC\"; fi; "
      ++ "  \"$PY\" \"$RSI/dev_hold_gate.py\" evaluate-gate "
      ++ "    --pool-id \"${DEV_POOL_ID}_HOLD\" "
      ++ "    --split-manifest \"$W/dev_hold_split/dev_hold_split_manifest.json\" "
      ++ "    --b0-receipt \"$DH_WS/evals/${PARENT_ARM}_vllm_lane.json\" "
      ++ "    --b0-receipt \"$DH_WS/evals/${PARENT_ARM}_cuda_lane.json\" "
      ++ "    --cand-receipt \"$DH_WS/evals/${CAND_ARM}_vllm_lane.json\" "
      ++ "    --cand-receipt \"$DH_WS/evals/${CAND_ARM}_cuda_lane.json\" "
      ++ "    --min-net-gain \"${RSI_DEV_HOLD_MIN_NET_GAIN:-3}\" "
      ++ "    --min-hard-domain-passes \"${RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES:-1}\" "
      ++ "    --max-trunc-rate \"${RSI_DEV_HOLD_MAX_TRUNC_RATE:-0.07}\" "
      ++ "    --out \"$W/dev_hold_gate_receipt.json\" "
      ++ "    > \"$W/logs/07-dev-hold-gate.out\" 2> \"$W/logs/07-dev-hold-gate.err\"; "
      ++ "  if [ \"$USE_RUST_TOOLS\" = \"1\" ]; then "
      ++ "    \"$PY\" - \"$DH_WS/evals\" \"$PARENT_ARM\" \"$CAND_ARM\" <<'EOF_DH_COMBINE'\n"
      ++ "import json, pathlib, sys\n"
      ++ "ed, pa, ca = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
      ++ "for arm in (pa, ca):\n"
      ++ "    v = json.loads((ed / f'{arm}_vllm_lane.json').read_text(encoding='utf-8'))\n"
      ++ "    c = json.loads((ed / f'{arm}_cuda_lane.json').read_text(encoding='utf-8'))\n"
      ++ "    pt = dict(v.get('per_task') or {})\n"
      ++ "    pt.update(c.get('per_task') or {})\n"
      ++ "    (ed / f'{arm}_combined.json').write_text(json.dumps({'per_task': pt}, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "EOF_DH_COMBINE\n"
      ++ "    \"$RSI_TOOLS_BIN\" parity-gate dev-hold-eval "
      ++ "      --b0 \"$DH_WS/evals/${PARENT_ARM}_combined.json\" "
      ++ "      --cand \"$DH_WS/evals/${CAND_ARM}_combined.json\" "
      ++ "      --pool-id \"${DEV_POOL_ID}_HOLD\" "
      ++ "      --min-net-gain \"${RSI_DEV_HOLD_MIN_NET_GAIN:-3}\" "
      ++ "      --min-hard-domain-passes \"${RSI_DEV_HOLD_MIN_HARD_DOMAIN_PASSES:-1}\" "
      ++ "      --max-trunc-rate \"${RSI_DEV_HOLD_MAX_TRUNC_RATE:-0.07}\" "
      ++ "      --out \"$W/logs/07-rust-dev-hold-eval.json\" "
      ++ "      > \"$W/logs/07-rust-dev-hold-eval.out\" 2> \"$W/logs/07-rust-dev-hold-eval.err\"; "
      ++ "  fi; "
      ++ "  \"$PY\" - \"$W/dev_hold_gate_receipt.json\" \"$W/dev_hold_preflight_verdict.json\" <<'EOF_DH_CHECK'\n"
      ++ "import json, pathlib, sys\n"
      ++ "g = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
      ++ "v = {'schema': 'rsi-lab.dev-hold.preflight-verdict.v1', 'decision': g.get('decision'), 'proceed': bool(g.get('proceed')), 'val_pool_burned': False, 'net_gain': g.get('net_gain'), 'hard_domain_cand_passed': g.get('hard_domain_cand_passed'), 'failure_reasons': g.get('failure_reasons', [])}\n"
      ++ "pathlib.Path(sys.argv[2]).write_text(json.dumps(v, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
      ++ "if g.get('proceed') is not True:\n"
      ++ "    raise SystemExit(f'E_DEV_HOLD_FAST_FAIL: {g.get(\"decision\")} reasons={g.get(\"failure_reasons\")}')\n"
      ++ "EOF_DH_CHECK\n"
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 8: Parallel Fan-out Lane A — True 3-Spark Parallel vLLM Arena (PARENT once/CA-memoized; CAND on Spark 1 & PLACEBO on Spark 3 concurrently; CB5/CB6)
    L.shell 8 3600 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ inject_fail "eval-arena-vllm-lane"
      ++ "PFILE=\"$W/pools/${POOL_ID}.jsonl\"; "
      ++ "RSTATE=\"$W/corpus_w$WAVE/router_state.json\"; "
      ++ "PEER_EP_EFF=\"$PEER_ENDPOINT\"; "
      ++ "if [ \"$MODE\" = \"spark_gpu\" ] && [ -z \"${RSI_PEER_HOST:-}\" ] && [ -z \"${RSI_PEER_ENDPOINT:-}\" ]; then PEER_EP_EFF=\"$ENDPOINT\"; fi; "
      ++ "PARALLEL_EVAL=\"${RSI_PARALLEL_SPARK_EVAL:-}\"; "
      ++ "if [ -z \"$PARALLEL_EVAL\" ]; then "
      ++ "  if [ -n \"$PEER_EP_EFF\" ] && [ \"$PEER_EP_EFF\" != \"$ENDPOINT\" ]; then PARALLEL_EVAL=1; else PARALLEL_EVAL=0; fi; "
      ++ "fi; "
      ++ "P_RARGS=\"\"; "
      ++ "if [ \"$ROUTED\" = \"1\" ] && [ -n \"${RSI_PARENT_ROUTER_STATE:-}\" ]; then P_RARGS=\"--router-state ${RSI_PARENT_ROUTER_STATE} --router-role candidate\"; fi; "
      ++ "C_RARGS=\"\"; PL_RARGS=\"\"; "
      ++ "if [ \"$ROUTED\" = \"1\" ]; then C_RARGS=\"--router-state $RSTATE --router-role candidate\"; PL_RARGS=\"--router-state $RSTATE --router-role placebo\"; fi; "
      ++ "PARENT_MEMO_HIT=0; "
      ++ "MEMO_DIR=\"${RSI_CA_MEMO_DIR:-$W/ca_memo}\"; "
      ++ "MEMO_KEY=\"\"; "
      ++ "if [ \"$IROH_CA_MEMO\" = \"1\" ]; then "
      ++ "  mkdir -p \"$MEMO_DIR\"; "
      ++ "  MEMO_INPUTS=$(\"$PY\" - \"$PFILE\" \"$PARENT_ARM\" \"$MODE\" \"$W/07-hotswap.json\" \"$W/b0_v58_blend/b0_manifest.json\" \"${RSI_PARENT_ROUTER_STATE:-}\" <<'EOF_MEMO_META'\n"
      ++ "import hashlib, json, pathlib, sys\n"
      ++ "pf, arm, mode, hs_p, b0_p, pr_p = sys.argv[1:]\n"
      ++ "pool_sha = hashlib.sha256(pathlib.Path(pf).read_bytes()).hexdigest()\n"
      ++ "ad_sha = ''\n"
      ++ "if pathlib.Path(hs_p).is_file():\n"
      ++ "    ad_sha = str((json.loads(pathlib.Path(hs_p).read_text(encoding='utf-8')).get('verified_adapter_sha256s') or {}).get(arm) or '')\n"
      ++ "if not ad_sha and pathlib.Path(b0_p).is_file():\n"
      ++ "    b0 = json.loads(pathlib.Path(b0_p).read_text(encoding='utf-8'))\n"
      ++ "    ad_sha = str(((b0.get('materialized') or {}).get('weights_sha256')) or b0.get('materialized_sha256') or '')\n"
      ++ "if len(ad_sha) != 64:\n"
      ++ "    ad_sha = hashlib.sha256(f'{arm}:{mode}'.encode('utf-8')).hexdigest()\n"
      ++ "r_sha = 'none'\n"
      ++ "if pr_p and pathlib.Path(pr_p).is_file():\n"
      ++ "    r_sha = str(json.loads(pathlib.Path(pr_p).read_text(encoding='utf-8')).get('router_sha256') or 'none')\n"
      ++ "decode_cfg = json.dumps({'mode': mode, 'temperature': 0.0, 'include_retention': True}, sort_keys=True, separators=(',', ':'))\n"
      ++ "fallback_key = hashlib.sha256(json.dumps({'arm': arm, 'pool_sha256': pool_sha, 'weights_sha256': ad_sha, 'router_sha256': r_sha, 'decode_cfg': decode_cfg}, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()\n"
      ++ "print(f'{pool_sha}\\t{ad_sha}\\t{r_sha}\\t{decode_cfg}\\t{fallback_key}')\n"
      ++ "EOF_MEMO_META\n"
      ++ "  ); "
      ++ "  IFS=$(printf '\\t') read -r M_POOL_SHA M_AD_SHA M_R_SHA M_DEC_CFG M_FB_KEY <<EOF_MREAD\n$MEMO_INPUTS\nEOF_MREAD\n"
      ++ "  if [ \"$USE_RUST_TOOLS\" = \"1\" ] && \"$RSI_TOOLS_BIN\" ca-memo --help >/dev/null 2>&1; then "
      ++ "    MEMO_KEY=$(\"$RSI_TOOLS_BIN\" ca-memo key --arm \"$PARENT_ARM\" --weights-sha \"$M_AD_SHA\" --pool-sha \"$M_POOL_SHA\" --decode-cfg \"$M_DEC_CFG\" --router-sha \"$M_R_SHA\" --verifier vllm_lane --temperature 0 | \"$PY\" -c \"import json, sys; print(json.load(sys.stdin)['key_blake3'])\"); "
      ++ "    GET_RC=0; "
      ++ "    \"$RSI_TOOLS_BIN\" ca-memo get --store-dir \"$MEMO_DIR\" --key \"$MEMO_KEY\" --out \"$W/evals/${PARENT_ARM}_vllm_lane.json\" >> \"$W/logs/08-ca-memo.out\" 2>> \"$W/logs/08-ca-memo.err\" || GET_RC=$?; "
      ++ "    if [ \"$GET_RC\" -eq 0 ]; then "
      ++ "      echo \"CA_MEMO_RUST_HIT arm=$PARENT_ARM key=$MEMO_KEY\" >> \"$W/logs/08-vllm-lane.out\"; "
      ++ "      PARENT_MEMO_HIT=1; "
      ++ "    elif [ \"$GET_RC\" -eq 3 ]; then "
      ++ "      echo \"E_CA_MEMO_TAMPER: tamper detected for $PARENT_ARM key=$MEMO_KEY\" >&2; exit 3; "
      ++ "    elif [ \"$GET_RC\" -ne 2 ]; then "
      ++ "      exit \"$GET_RC\"; "
      ++ "    fi; "
      ++ "  else "
      ++ "    MEMO_KEY=\"$M_FB_KEY\"; "
      ++ "    if [ -f \"$MEMO_DIR/${MEMO_KEY}_vllm_lane.json\" ]; then "
      ++ "      if \"$PY\" -c \"import json, pathlib, sys; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); assert d.get('arm')==sys.argv[2] and d.get('mode')==sys.argv[3]\" \"$MEMO_DIR/${MEMO_KEY}_vllm_lane.json\" \"$PARENT_ARM\" \"$MODE\"; then "
      ++ "        cp \"$MEMO_DIR/${MEMO_KEY}_vllm_lane.json\" \"$W/evals/${PARENT_ARM}_vllm_lane.json\"; "
      ++ "        echo \"CA_MEMO_HIT arm=$PARENT_ARM key=$MEMO_KEY\" >> \"$W/logs/08-vllm-lane.out\"; "
      ++ "        PARENT_MEMO_HIT=1; "
      ++ "      fi; "
      ++ "    fi; "
      ++ "  fi; "
      ++ "fi; "
      ++ "if [ \"$PARENT_MEMO_HIT\" -eq 0 ]; then "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$PARENT_ARM\" "
      ++ "    --endpoint \"$ENDPOINT\" --model \"$PARENT_ARM\" --mode \"$MODE\" --include-retention $P_RARGS "
      ++ "    >> \"$W/logs/08-vllm-lane.out\" 2>> \"$W/logs/08-vllm-lane.err\"; "
      ++ "  if [ \"$IROH_CA_MEMO\" = \"1\" ] && [ -n \"$MEMO_KEY\" ]; then "
      ++ "    if [ \"$USE_RUST_TOOLS\" = \"1\" ] && \"$RSI_TOOLS_BIN\" ca-memo --help >/dev/null 2>&1; then "
      ++ "      \"$RSI_TOOLS_BIN\" ca-memo put --store-dir \"$MEMO_DIR\" --key \"$MEMO_KEY\" --payload \"$W/evals/${PARENT_ARM}_vllm_lane.json\" >> \"$W/logs/08-ca-memo.out\" 2>> \"$W/logs/08-ca-memo.err\"; "
      ++ "    else "
      ++ "      cp \"$W/evals/${PARENT_ARM}_vllm_lane.json\" \"$MEMO_DIR/${MEMO_KEY}_vllm_lane.json\"; "
      ++ "    fi; "
      ++ "  fi; "
      ++ "fi; "
      ++ "if [ \"$PARALLEL_EVAL\" = \"1\" ]; then "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$CAND_ARM\" "
      ++ "    --endpoint \"$ENDPOINT\" --model \"$CAND_ARM\" --mode \"$MODE\" --include-retention $C_RARGS "
      ++ "    > \"$W/logs/08-vllm-cand.out\" 2> \"$W/logs/08-vllm-cand.err\" & PID_CAND=$!; "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$PLACEBO_ARM\" "
      ++ "    --endpoint \"$PEER_EP_EFF\" --model \"$PLACEBO_ARM\" --mode \"$MODE\" --include-retention $PL_RARGS "
      ++ "    > \"$W/logs/08-vllm-placebo.out\" 2> \"$W/logs/08-vllm-placebo.err\" & PID_PL=$!; "
      ++ "  RC_PAR=0; wait \"$PID_CAND\" || RC_PAR=$?; wait \"$PID_PL\" || RC_PAR=$?; "
      ++ "  cat \"$W/logs/08-vllm-cand.out\" \"$W/logs/08-vllm-placebo.out\" >> \"$W/logs/08-vllm-lane.out\" 2>/dev/null || true; "
      ++ "  cat \"$W/logs/08-vllm-cand.err\" \"$W/logs/08-vllm-placebo.err\" >> \"$W/logs/08-vllm-lane.err\" 2>/dev/null || true; "
      ++ "  if [ \"$RC_PAR\" -ne 0 ]; then exit \"$RC_PAR\"; fi; "
      ++ "else "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$CAND_ARM\" "
      ++ "    --endpoint \"$ENDPOINT\" --model \"$CAND_ARM\" --mode \"$MODE\" --include-retention $C_RARGS "
      ++ "    >> \"$W/logs/08-vllm-lane.out\" 2>> \"$W/logs/08-vllm-lane.err\"; "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-vllm-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$PLACEBO_ARM\" "
      ++ "    --endpoint \"$ENDPOINT\" --model \"$PLACEBO_ARM\" --mode \"$MODE\" --include-retention $PL_RARGS "
      ++ "    >> \"$W/logs/08-vllm-lane.out\" 2>> \"$W/logs/08-vllm-lane.err\"; "
      ++ "fi; "
      ++ "printf 'vllm_done'"
    ),
    # Node 9: Parallel Fan-out Lane B — CUDA Arena (routes vLLM gen to Spark 3 PEER_ENDPOINT when configured, falls back to ENDPOINT)
    L.shell 9 3600 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ inject_fail "eval-arena-cuda-lane"
      ++ "PFILE=\"$W/pools/${POOL_ID}.jsonl\"; "
      ++ "RSTATE=\"$W/corpus_w$WAVE/router_state.json\"; "
      ++ "CUDA_EP=\"$ENDPOINT\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ] || [ -n \"${RSI_PEER_ENDPOINT:-}\" ]; then CUDA_EP=\"${PEER_ENDPOINT:-$ENDPOINT}\"; fi; "
      ++ "for ARM in \"$PARENT_ARM\" \"$CAND_ARM\" \"$PLACEBO_ARM\"; do "
      ++ "  RARGS=\"\"; "
      ++ "  if [ \"$ROUTED\" = \"1\" ] && [ \"$ARM\" = \"$PARENT_ARM\" ] && [ -n \"${RSI_PARENT_ROUTER_STATE:-}\" ]; then RARGS=\"--router-state ${RSI_PARENT_ROUTER_STATE} --router-role candidate\"; fi; "
      ++ "  if [ \"$ROUTED\" = \"1\" ] && [ \"$ARM\" = \"$CAND_ARM\" ]; then RARGS=\"--router-state $RSTATE --router-role candidate\"; fi; "
      ++ "  if [ \"$ROUTED\" = \"1\" ] && [ \"$ARM\" = \"$PLACEBO_ARM\" ]; then RARGS=\"--router-state $RSTATE --router-role placebo\"; fi; "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" eval-cuda-lane "
      ++ "    --pool-file \"$PFILE\" --ws \"$W\" --arm \"$ARM\" "
      ++ "    --endpoint \"$CUDA_EP\" --model \"$ARM\" --mode \"$MODE\" $RARGS "
      ++ "    >> \"$W/logs/09-cuda-lane.out\" 2>> \"$W/logs/09-cuda-lane.err\"; "
      ++ "done; "
      ++ "printf 'cuda_done'"
    ),
    # Node 10: Parallel Fan-out Lane C — Zero-tool Neon Reference Receipt bound to exact VAL_Wk pool_sha256
    L.shell 10 1800 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ inject_fail "eval-neon-reference"
      ++ "PFILE=\"$W/pools/${POOL_ID}.jsonl\"; "
      ++ "if [ -n \"${RSI_NEON_RECEIPT:-}\" ] && [ -f \"${RSI_NEON_RECEIPT}\" ]; then "
      ++ "  cp \"${RSI_NEON_RECEIPT}\" \"$W/evals/neon_reference_receipt.json\"; "
      ++ "else "
      ++ "  RESP_ARG=\"\"; if [ -n \"${RSI_NEON_RESPONSES_JSONL:-}\" ]; then RESP_ARG=\"--responses ${RSI_NEON_RESPONSES_JSONL}\"; fi; "
      ++ "  \"$PY\" \"$RSI/parity_arena_gen.py\" score-neon-receipt "
      ++ "    --pool-file \"$PFILE\" $RESP_ARG --out \"$W/evals/neon_reference_receipt.json\" --mode \"$MODE\" "
      ++ "    > \"$W/logs/10-neon-ref.out\" 2> \"$W/logs/10-neon-ref.err\"; "
      ++ "fi; "
      ++ "printf 'neon_done'"
    ),
    # Node 11: Merge(All) fan-in across all 3 evaluation lanes
    L.merge_all 11 ["vllm_done", "cuda_done", "neon_done"],
    # Node 12: Emit parity scoreboard (paired McNemar, trunc<=5%, retention>=B0, parity ratio vs Neon)
    L.shell 12 180 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ inject_fail "emit-parity-scoreboard"
      ++ "\"$PY\" \"$RSI/parity_arena_gen.py\" score-wave "
      ++ "--ws \"$W\" --pool-id \"$POOL_ID\" --wave \"$WAVE\" "
      ++ "--target-parity \"${RSI_TARGET_PARITY:-0.85}\" "
      ++ "--candidate-arm \"$CAND_ARM\" --parent-arm \"$PARENT_ARM\" --placebo-arm \"$PLACEBO_ARM\" "
      ++ "> \"$W/logs/12-scoreboard.out\" 2> \"$W/logs/12-scoreboard.err\"; "
      ++ "cat \"$W/logs/12-scoreboard.out\""
    ),
    # Node 13: Wave promotion Condition gate
    L.condition 13 (L.json_eq_bool_branches "/promote" "promote" "hold"),
    # Node 14: Promote path — read verified adapter_model.safetensors SHA-256 (or routed bundle + frozen B0 + router digest) from 07-hotswap.json (fail-closed if empty; CB3)
    L.shell 14 120 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "SHA=$(\"$PY\" - \"$W/07-hotswap.json\" \"$CAND_ARM\" \"$MODE\" \"$W/corpus_w$WAVE/adapters/$CAND_ARM/adapter_config.json\" \"$ROUTED\" \"$W/corpus_w$WAVE/trainer_manifest_w$WAVE.json\" \"$W/corpus_w$WAVE/router_state.json\" \"$PARENT_ARM\" \"$W/b0_v58_blend/b0_manifest.json\" <<'EOF_SHA'\n"
      ++ "import hashlib, json, pathlib, sys\n"
      ++ "hs_p, cand, mode, local_cfg, routed_flag, manifest_p, router_p, parent_arm, b0_mp = sys.argv[1:]\n"
      ++ "sha = ''\n"
      ++ "p = pathlib.Path(hs_p)\n"
      ++ "if routed_flag == '1':\n"
      ++ "    d = json.loads(p.read_text(encoding='utf-8'))\n"
      ++ "    vshas = d.get('verified_adapter_sha256s') or {}\n"
      ++ "    m = json.loads(pathlib.Path(manifest_p).read_text(encoding='utf-8'))\n"
      ++ "    rs = json.loads(pathlib.Path(router_p).read_text(encoding='utf-8'))\n"
      ++ "    rsha = str(rs.get('router_sha256') or '')\n"
      ++ "    if len(rsha) != 64:\n"
      ++ "        raise SystemExit('E_CHAMPION_SHA_MISSING: router_sha256 missing')\n"
      ++ "    frozen_ad = str(rs.get('frozen_adapter') or 'B0_v58_blend')\n"
      ++ "    p_sha = str(vshas.get(parent_arm) or vshas.get(frozen_ad) or '')\n"
      ++ "    if len(p_sha) != 64 and mode == 'cpu_smoke' and pathlib.Path(b0_mp).is_file():\n"
      ++ "        p_sha = str(json.loads(pathlib.Path(b0_mp).read_text(encoding='utf-8')).get('materialized_sha256') or '')\n"
      ++ "    if len(p_sha) != 64:\n"
      ++ "        raise SystemExit(f'E_CHAMPION_SHA_MISSING: missing verified SHA for frozen parent {parent_arm}')\n"
      ++ "    parts = [('router', rsha), (parent_arm, p_sha)]\n"
      ++ "    for j in m['jobs']:\n"
      ++ "        if not bool(j.get('promotable', False)):\n"
      ++ "            continue\n"
      ++ "        an = str(j['adapter_name'])\n"
      ++ "        s = str(vshas.get(an) or '')\n"
      ++ "        if len(s) != 64:\n"
      ++ "            raise SystemExit(f'E_CHAMPION_SHA_MISSING: missing verified SHA for routed specialist {an}')\n"
      ++ "        parts.append((an, s))\n"
      ++ "    sha = hashlib.sha256(json.dumps(sorted(parts), separators=(',', ':')).encode('utf-8')).hexdigest()\n"
      ++ "else:\n"
      ++ "    if p.is_file():\n"
      ++ "        d = json.loads(p.read_text(encoding='utf-8'))\n"
      ++ "        sha = str((d.get('verified_adapter_sha256s') or {}).get(cand) or '')\n"
      ++ "        if not sha:\n"
      ++ "            sha = str((((d.get('spark1') or {}).get('sync') or {}).get('verified_sha256s') or {}).get(cand, {}).get('adapter_model.safetensors') or '')\n"
      ++ "    if not sha and mode == 'cpu_smoke' and pathlib.Path(local_cfg).is_file():\n"
      ++ "        sha = hashlib.sha256(pathlib.Path(local_cfg).read_bytes()).hexdigest()\n"
      ++ "if len(sha) != 64:\n"
      ++ "    raise SystemExit(f'E_CHAMPION_SHA_MISSING: verified adapter_model.safetensors SHA-256 missing for {cand}')\n"
      ++ "print(sha)\n"
      ++ "EOF_SHA\n"
      ++ "); "
      ++ "printf '{\"schema\":\"rsi-lab.neon-bootstrap.lineage.v1\",\"wave\":%s,\"promoted_arm\":\"%s\",\"parent_arm\":\"%s\",\"pool_id\":\"%s\",\"routed_specialists\":%s,\"adapter_sha256\":\"%s\",\"decision\":\"PROMOTE\"}\\n' "
      ++ "  \"$WAVE\" \"$CAND_ARM\" \"$PARENT_ARM\" \"$POOL_ID\" \"$([ \"$ROUTED\" = \"1\" ] && echo true || echo false)\" \"$SHA\" | tee \"$W/wave_lineage_receipt.json\""
    ),
    # Node 15 (14b): Hold path — log DEV_DIAG aggregate error taxonomy only (ZERO VAL trajectories!)
    L.shell 15 120 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "printf '{\"schema\":\"rsi-lab.neon-bootstrap.hold-diag.v1\",\"wave\":%s,\"candidate_arm\":\"%s\",\"pool_id\":\"%s\",\"val_trajectories_inspected\":false,\"dev_corpus_receipt\":\"%s/corpus_w%s/dev_corpus_receipt_w%s.json\",\"decision\":\"HOLD\"}\\n' "
      ++ "  \"$WAVE\" \"$CAND_ARM\" \"$POOL_ID\" \"$W\" \"$WAVE\" \"$WAVE\" | tee \"$W/hold_diagnostics_w$WAVE.json\""
    ),
    # Node 16 (15): Unconditional Merge(Settled) custody join
    L.merge_settled 16 ["boot_started", "seal_failed", "smoke_failed", "promoted", "held"],
    # Node 17 (16): Unconditional 3-Spark vllm_dsv41 custody restoration + summary receipt
    L.shell 17 300 (
      L.prologue
      ++ py_init
      ++ ws_init
      ++ "CUSTODY=\"skipped_$MODE\"; "
      ++ "if [ \"$MODE\" = \"spark_gpu\" ] && [ -n \"${RSI_PARENT_HOST:-}\" ] && [ \"${RSI_EXTERNAL_CUSTODY:-0}\" != \"1\" ]; then "
      ++ "  systemctl --user stop rsi-spark-tunnel-18101.service rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "  for H in \"${RSI_PARENT_HOST:-}\" \"${RSI_FORK_HOST:-}\" \"${RSI_PEER_HOST:-}\"; do "
      ++ "    [ -n \"$H\" ] || continue; "
      ++ "    for _try in 1 2; do "
      ++ "      ssh -o BatchMode=yes -o ConnectTimeout=20 $JOPT \"$H\" "
      ++ "        'docker rm -f nemotron-parent nemotron-peer nemotron-trainer-daemon 2>/dev/null || true; docker start vllm_dsv41 >/dev/null 2>&1 || true' && break || sleep 2; "
      ++ "    done; "
      ++ "  done; "
      ++ "  CUSTODY=\"restored\"; "
      ++ "fi; "
      ++ "PROMOTED=false; if [ -f \"$W/wave_lineage_receipt.json\" ]; then PROMOTED=true; fi; "
      ++ "HELD=false; if [ -f \"$W/hold_diagnostics_w$WAVE.json\" ]; then HELD=true; fi; "
      ++ "printf '{\"schema\":\"rsi-lab.neon-bootstrap.custody.v1\",\"ws\":\"%s\",\"mode\":\"%s\",\"wave\":%s,\"fleet_custody\":\"%s\",\"promoted\":%s,\"held\":%s}\\n' "
      ++ "  \"$W\" \"$MODE\" \"$WAVE\" \"$CUSTODY\" \"$PROMOTED\" \"$HELD\" | tee \"$W/wave_custody_summary.json\""
    ),
  ],
}
) | L.Workflow
