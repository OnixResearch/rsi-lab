# Full Self-Hosted 3-Spark Parallel Open-Ended Meta-RSI Epoch DAG
# (`(G_t, M_t, K_t[0..3]) -> (G_{t+1}, M_{t+1}, K_{t+1}[0..3])` via Lattice Nickel)
#
# Powered by upstream `OnixResearch/lattice` true parallel branch-frontier (`5decafba`)
# and `Merge("settled")` cleanup custody (`202b72c9`):
#   - Spark 1 (`nemotron-parent:8101` -> tunnel `127.0.0.1:18101`): BF16 Nemotron-3.5 hot-LoRA server
#   - Spark 3 (`nemotron-peer:8103`   -> tunnel `127.0.0.1:18103`): BF16 Nemotron-3.5 hot-LoRA peer
#   - Spark 2 (`nemotron-trainer-daemon`, `--network none`): BF16 surgical LoRA consolidation trainer
#
# True 3-level co-evolving self-hosted Meta-RSI in one DAG:
#   1. Parallel Meta-Code + 4-Kernel Noble Runtime Evolution (5 concurrent sibling nodes -> `Merge("all")`):
#        - `M_t -> M_{t+1}` (including `plan_repair_schedule` + `plan_training_recipe`)
#        - `skill_router_dot` (Gen-1 `37` stmts -> Gen-2 stacked directly from live CA source!)
#        - `paired_gate` (`@ct` statistical promotion gate Gen-0 -> Gen-1)
#        - `q16_gemv_relu` (fixed-point GEMV+ReLU Gen-0 -> Gen-1)
#        - `evidence_tlv_crc` (TLV CRC Gen-0 -> Gen-1)
#   2. Object-Level Open-Ended Weight RSI executed BY `M_{t+1}` across Sparks 1/2/3:
#        - Unified `8192` decode cap (eliminating ep27 `6144` tail truncation on hard Noble kernels)
#        - 2-Spark frontier proposal + Colab Pro Iroh CA gossip pool + `data-lab audit-frontier-novelty`
#        - 2-Spark search executing `M_{t+1}.plan_repair_schedule` + `select_and_weight_sft`
#        - Spark 2 `--network none` consolidation governed by `M_{t+1}.plan_training_recipe`
#        - Phase-2 CA-memoized `eval-epoch` + conditional blind `environment-lab` T3 lockbox
#   3. Unconditional `Merge("settled")` 3-Spark `vllm_dsv41` restoration even on upstream failure!

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "open-ended-meta-rsi-3spark",
    description = "Full Self-Hosted 3-Spark Parallel Open-Ended Meta-RSI DAG: parallel M_t evolution (including training recipe) + parallel 4-kernel Noble runtime evolution (K_t -> K_{t+1}) + 2-Spark frontier/search/eval + Spark 2 offline consolidation + Merge(settled) 3-Spark vllm_dsv41 restore.",
    created = "2026-12-27T21:10:00Z",
    modified = "2026-12-27T21:10:00Z",
  },
  nodes = [
    L.shell_node 0 "boot-3spark-nemotron-fleet" 0 0 0,
    L.shell_node 1 "plan-epoch" 4 1 0,
    # 5-way true parallel self-hosted meta-code + 4 Noble runtime kernels!
    L.shell_node 2 "propose-meta-program" 8 2 0,
    L.shell_node 3 "evolve-kernel-skill-router-dot" 12 2 1,
    L.shell_node 4 "evolve-kernel-paired-gate" 16 2 2,
    L.shell_node 5 "evolve-kernel-q16-gemv-relu" 20 2 3,
    L.shell_node 6 "evolve-kernel-evidence-tlv-crc" 24 2 4,
    L.merge_node 7 "join-meta-parallel" 28 ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"] 3 0,
    L.shell_node 8 "commit-kernels-and-gate-meta" 34 4 0,
    L.shell_node 9 "propose-frontier" 38 5 0,
    L.shell_node 10 "audit-frontier-novelty" 42 6 0,
    L.shell_node 11 "expand-router-and-split" 46 7 0,
    L.shell_node 12 "search-frontier" 50 8 0,
    L.condition_node 13 "search-repair-gate" 54 ["run_train", "stop_dev"] 9 0,
    L.shell_node 14 "lint-noble-sft" 57 10 0,
    L.shell_node 15 "train-epoch" 61 11 0,
    L.shell_node 16 "eval-epoch" 65 12 0,
    L.condition_node 17 "eval-lockbox-gate" 69 ["run_lockbox", "skip_lockbox"] 13 0,
    L.shell_node 18 "seal-and-eval-t3-lockbox" 72 14 0,
    L.shell_node 19 "skip-lockbox-noop" 76 14 1,
    L.merge_node 20 "join-lockbox" 80 ["lockbox_branch", "skip_branch"] 15 0,
    L.shell_node 21 "skip-train-no-repair-gain" 83 12 1,
    L.merge_node 22 "join-train-or-stop" 87 ["train_branch", "stop_dev_branch"] 16 0,
    L.shell_node 23 "finalize-epoch" 90 17 0,
    L.merge_node 24 "merge-settled-restore" 94 ["boot_done", "epoch_done"] 18 0,
    L.shell_node 25 "restore-3spark-vllm-dsv41" 97 19 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 94 }, # boot_done -> merge-settled-restore
    # Fan out plan-epoch -> 5 parallel self-hosted meta/kernel branches!
    { source = 5, target = 8 },
    { source = 5, target = 12 },
    { source = 5, target = 16 },
    { source = 5, target = 20 },
    { source = 5, target = 24 },
    # Join 5 parallel branches via Merge("all")
    { source = 9, target = 28 },
    { source = 13, target = 29 },
    { source = 17, target = 30 },
    { source = 21, target = 31 },
    { source = 25, target = 32 },
    { source = 33, target = 34 },
    # Sequential object-level RSI pipeline (internally 2-Spark parallel + Spark 2 trainer)
    { source = 35, target = 38 },
    { source = 39, target = 42 },
    { source = 43, target = 46 },
    { source = 47, target = 50 },
    # Condition gate after search-frontier: skip train/eval when DEV search yields 0 new repair fixes!
    { source = 51, target = 54 },
    { source = 55, target = 57 }, # run_train -> lint-noble-sft
    { source = 56, target = 83 }, # stop_dev -> skip-train-no-repair-gain
    { source = 58, target = 61 },
    { source = 62, target = 65 },
    { source = 66, target = 69 },
    { source = 70, target = 72 },
    { source = 71, target = 76 },
    { source = 73, target = 80 },
    { source = 77, target = 81 },
    { source = 82, target = 87 }, # train_branch -> join-train-or-stop
    { source = 84, target = 88 }, # stop_dev_branch -> join-train-or-stop
    { source = 89, target = 90 }, # join-train-or-stop -> finalize-epoch
    { source = 91, target = 95 }, # epoch_done -> merge-settled-restore
    { source = 96, target = 97 },
  ],
  configs = [
    # Node 0: Boot Sparks 1 & 3 (hot-LoRA Nemotron-3.5 vLLM) + Spark 2 (offline trainer daemon) in parallel!
    L.shell 0 1200 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "H1=\"${RSI_PARENT_HOST:?set RSI_PARENT_HOST}\"; "
      ++ "H2=\"${RSI_FORK_HOST:?set RSI_FORK_HOST}\"; "
      ++ "H3=\"${RSI_PEER_HOST:-}\"; "
      ++ "RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "IMG1=\"${RSI_VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}\"; "
      ++ "IMG3=\"${RSI_PEER_VLLM_IMAGE:-$IMG1}\"; "
      ++ "MDIR=\"${RSI_BASE_MODEL_DIR:-$RH/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "DDIR=\"${RSI_TRAINER_DAEMON_DIR:-$RH/nemotron-rsi-work/trainer_daemon}\"; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "boot_serve() { "
      ++ "  _H=\"$1\"; _CNAME=\"$2\"; _PORT=\"$3\"; _IMG=\"$4\"; _LOG=\"$5\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$_H\" bash -s -- \"$_CNAME\" \"$_PORT\" \"$_IMG\" \"$RH\" \"$MDIR\" <<'EOF_SERVE' > \"$_LOG.out\" 2> \"$_LOG.err\"\n"
      ++ "set -eu\n"
      ++ "CNAME=\"$1\"; PORT=\"$2\"; IMG=\"$3\"; RH=\"$4\"; MDIR=\"$5\"\n"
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
      ++ "boot_trainer() { "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H2\" bash -s -- \"$RH\" \"$DDIR\" <<'EOF_TR1' > \"$W/logs/00-boot-s2.out\" 2> \"$W/logs/00-boot-s2.err\"\n"
      ++ "set -eu\n"
      ++ "RH=\"$1\"; DDIR=\"$2\"\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/nemotron-trainer-daemon$)\" ] && test -f \"$DDIR/ready.json\"; then\n"
      ++ "  echo 'REUSED_HOT nemotron-trainer-daemon'; exit 0\n"
      ++ "fi\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f nemotron-trainer-daemon nemotron-fork inkling-s2 2>/dev/null || true\n"
      ++ "mkdir -p \"$DDIR/pending\" \"$DDIR/done\" \"$DDIR/failed\" \"$RH/nemotron-rsi-work/trainer_daemon_code\"\n"
      ++ "rm -f \"$DDIR/ready.json\"\n"
      ++ "EOF_TR1\n"
      ++ "  RSYNC_SSH=\"ssh -o BatchMode=yes $JOPT\"; "
      ++ "  rsync -rz --no-owner --no-group --no-perms -e \"$RSYNC_SSH\" \"$RSI/\" \"$H2:$RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi/\" >> \"$W/logs/00-boot-s2.out\" 2>> \"$W/logs/00-boot-s2.err\"; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H2\" bash -s -- \"$RH\" \"$DDIR\" \"$IMG1\" \"$MDIR\" <<'EOF_TR2' >> \"$W/logs/00-boot-s2.out\" 2>> \"$W/logs/00-boot-s2.err\"\n"
      ++ "set -eu\n"
      ++ "RH=\"$1\"; DDIR=\"$2\"; IMG1=\"$3\"; MDIR=\"$4\"\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/nemotron-trainer-daemon$)\" ] && test -f \"$DDIR/ready.json\"; then exit 0; fi\n"
      ++ "docker run -d --name nemotron-trainer-daemon --init --device nvidia.com/gpu=all --ipc=host --network none "
      ++ "-e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
      ++ "-v \"$RH/models:$RH/models:ro\" -v \"$RH/nemotron-rsi-work:$RH/nemotron-rsi-work\" "
      ++ "--entrypoint bash \"$IMG1\" -c \"python3 $RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi/routed_skill_trainer.py --daemon-dir $DDIR --base-model-dir $MDIR\"\n"
      ++ "for i in $(seq 1 240); do\n"
      ++ "  if test -f \"$DDIR/ready.json\"; then echo 'READY nemotron-trainer-daemon'; exit 0; fi\n"
      ++ "  if [ \"$i\" -gt 5 ] && [ -z \"$(docker ps -q --filter name=^/nemotron-trainer-daemon$)\" ]; then\n"
      ++ "    echo 'CONTAINER_EXITED_EARLY nemotron-trainer-daemon' >&2; docker logs --tail 150 nemotron-trainer-daemon >&2 || true; exit 1\n"
      ++ "  fi\n"
      ++ "  sleep 3\n"
      ++ "done\n"
      ++ "docker logs --tail 60 nemotron-trainer-daemon >&2 || true\n"
      ++ "exit 1\n"
      ++ "EOF_TR2\n"
      ++ "}; "
      ++ "boot_serve \"$H1\" nemotron-parent 8101 \"$IMG1\" \"$W/logs/00-boot-s1\" & P1=$!; "
      ++ "boot_trainer & P2=$!; "
      ++ "P3=\"\"; "
      ++ "if [ -n \"$H3\" ]; then boot_serve \"$H3\" nemotron-peer 8103 \"$IMG3\" \"$W/logs/00-boot-s3\" & P3=$!; fi; "
      ++ "RC=0; wait \"$P1\" || RC=$?; wait \"$P2\" || RC=$?; if [ -n \"$P3\" ]; then wait \"$P3\" || RC=$?; fi; "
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
    L.shell 1 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "mkdir -p \"$W/logs\"; rm -f \"$W/epoch_final_verdict.json\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" plan-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/01-plan.out\" 2> \"$W/logs/01-plan.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Parallel Branch 1 (Spark 1): Propose M_t -> M_{t+1} (with plan_repair_schedule + plan_training_recipe)
    L.shell 2 2400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "if [ -s \"$W/meta_mutation_proposal.json\" ] && [ -s \"$W/meta_parent.py\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" propose-meta-mutation --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--attempts \"${RSI_META_ATTEMPTS:-6}\" --meta-candidates \"${RSI_META_CANDIDATES:-3}\" "
      ++ "--meta-screen-tasks \"${RSI_META_SCREEN_TASKS:-6}\" --kernel-repair-turns 0 --target-kernel '' "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-3}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "> \"$W/logs/02-propose-meta.out\" 2> \"$W/logs/02-propose-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Parallel Branch 2 (Spark 3 or 1): Evolve skill_router_dot (Gen-1 37 stmts -> Gen-2!)
    L.shell 3 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PEER_ENDPOINT:-}\"; [ -n \"$EP\" ] || EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel skill_router_dot --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-8}\" "
      ++ "> \"$W/logs/03-kernel-router.out\" 2> \"$W/logs/03-kernel-router.err\"; "
      ++ "printf 'ok'"
    ),
    # Parallel Branch 3 (Spark 1): Evolve paired_gate (@ct statistical promotion gate Gen-0 -> Gen-1!)
    L.shell 4 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel paired_gate --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-8}\" "
      ++ "> \"$W/logs/04-kernel-gate.out\" 2> \"$W/logs/04-kernel-gate.err\"; "
      ++ "printf 'ok'"
    ),
    # Parallel Branch 4 (Spark 3 or 1): Evolve q16_gemv_relu (Gen-0 -> Gen-1!)
    L.shell 5 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PEER_ENDPOINT:-}\"; [ -n \"$EP\" ] || EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel q16_gemv_relu --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-8}\" "
      ++ "> \"$W/logs/05-kernel-gemv.out\" 2> \"$W/logs/05-kernel-gemv.err\"; "
      ++ "printf 'ok'"
    ),
    # Parallel Branch 5 (Spark 1): Evolve evidence_tlv_crc (Gen-0 -> Gen-1!)
    L.shell 6 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel evidence_tlv_crc --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-8}\" "
      ++ "> \"$W/logs/06-kernel-tlv.out\" 2> \"$W/logs/06-kernel-tlv.err\"; "
      ++ "printf 'ok'"
    ),
    L.merge 7 "all" ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"],
    # Node 8: Commit all passing Noble kernels to live CA Store + 2-Spark causal paired meta-gate!
    L.shell 8 3000 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" eval-and-gate-meta --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--peer-endpoint \"${RSI_PEER_ENDPOINT:-}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--meta-val-tasks \"${RSI_META_VAL_TASKS:-20}\" --min-net-gain \"${RSI_META_MIN_NET_GAIN:-2}\" "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-3}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "> \"$W/logs/08-eval-meta.out\" 2> \"$W/logs/08-eval-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 2400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "MD_FLAG=\"\"; if [ \"${RSI_MULTIDOMAIN:-1}\" = \"1\" ]; then MD_FLAG=\"--multidomain\"; fi; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" propose-frontier --ws \"$W\" $MD_FLAG "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--attempts \"${RSI_FRONTIER_ATTEMPTS:-54}\" --min-verified 8 "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/09-propose.out\" 2> \"$W/logs/09-propose.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 10 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "rm -rf \"$W/novelty_audit\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-frontier-novelty "
      ++ "--candidate \"$W/proposed_frontier.jsonl\" "
      ++ "--prior-frontier \"$W/prior_exposed_specs.jsonl\" "
      ++ "--heldout \"$W/heldout_anchor_specs.jsonl\" "
      ++ "--max-prior-cosine-bps 8500 --max-heldout-cosine-bps 8000 "
      ++ "--max-within-cosine-bps 8500 --min-accepted 8 "
      ++ "--out \"$W/novelty_audit\" "
      ++ "> \"$W/logs/10-novelty.out\" 2> \"$W/logs/10-novelty.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 11 300 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" expand-router-and-split --ws \"$W\" "
      ++ "--max-noble-families \"${RSI_MAX_NOBLE_FAMILIES:-0}\" "
      ++ "--dev-per-family \"${RSI_DEV_PER_FAMILY:-3}\" "
      ++ "--eval-per-family \"${RSI_EVAL_PER_FAMILY:-3}\" "
      ++ "--anchor-per-family \"${RSI_ANCHOR_PER_FAMILY:-1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/11-expand.out\" 2> \"$W/logs/11-expand.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 12 3600 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" search-frontier --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$RSI_PARENT_ENDPOINT\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/12-search.out\" 2> \"$W/logs/12-search.err\"; "
      ++ "python3 -c 'import json,os,sys; d=json.load(open(sys.argv[1])); fixes=int(d.get(\"g_next_fix_rows\", (d.get(\"goldilocks\") or {}).get(\"missed_but_solvable\", 0))); sft_n=int(d.get(\"g_next_sft_rows\", 0)); allow=os.environ.get(\"RSI_ALLOW_ZERO_REPAIR_TRAIN\", \"0\") == \"1\"; print(\"RUN_TRAIN\" if ((fixes >= 1 and sft_n >= 2) or allow) else \"STOP_DEV_NO_REPAIR_GAIN\", end=\"\")' \"$W/search_frontier_summary.json\""
    ),
    L.condition 13 [
      { label = "run_train", predicate = "eq:RUN_TRAIN" },
      { label = "stop_dev", predicate = "ne:RUN_TRAIN" },
    ],
    L.shell 14 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/sft_lint\"; "
      ++ "if [ -s \"$W/sft_g_next_noble.jsonl\" ]; then "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" lint-noble-sft "
      ++ "--input \"$W/sft_g_next_noble.jsonl\" --corpus-id \"open-ended-meta-ep-$EP\" "
      ++ "--out \"$W/sft_lint\" "
      ++ "> \"$W/logs/14-sft-lint.out\" 2> \"$W/logs/14-sft-lint.err\"; "
      ++ "else mkdir -p \"$W/sft_lint\"; echo '{\"verdict\":\"PASS_NO_NOBLE_ROWS\"}' > \"$W/logs/14-sft-lint.out\"; fi; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 15 3600 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "export RSI_TRAINER_DAEMON_DIR=\"${RSI_TRAINER_DAEMON_DIR:-$RSI_REMOTE_HOME/nemotron-rsi-work/trainer_daemon}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" train-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$RSI_REMOTE_HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--base-model-dir \"$RSI_BASE_MODEL_DIR\" "
      ++ "> \"$W/logs/15-train.out\" 2> \"$W/logs/15-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 16 5400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$RSI_PARENT_ENDPOINT\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$RSI_REMOTE_HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/16-eval.out\" 2> \"$W/logs/16-eval.err\"; "
      ++ "python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(\"RUN_LOCKBOX\" if bool(d.get(\"ready_for_lockbox\", False)) else \"SKIP_LOCKBOX\", end=\"\")' \"$W/epoch_eval_receipt.json\""
    ),
    L.condition 17 [
      { label = "run_lockbox", predicate = "eq:RUN_LOCKBOX" },
      { label = "skip_lockbox", predicate = "ne:RUN_LOCKBOX" },
    ],
    L.shell 18 3600 (
      L.prologue
      ++ "DEC=$(cat); test \"$DEC\" = \"RUN_LOCKBOX\"; "
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/t3_lockbox\"; mkdir -p \"$W/t3_lockbox\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" seal-noble-nssa-t3-epoch-lockbox "
      ++ "--lockbox-id \"open-ended-meta-ep-$EP\" --epoch \"$EP\" --cohorts \"${RSI_LOCKBOX_COHORTS:-4}\" "
      ++ "--population-dir \"$W/t3_lockbox/population\" --sealed-dir \"$W/t3_lockbox/sealed\" "
      ++ "> \"$W/logs/18-lockbox.out\" 2> \"$W/logs/18-lockbox.err\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" export-noble-nssa-t3-epoch-tasks "
      ++ "--population-dir \"$W/t3_lockbox/population\" --out \"$W/t3_lockbox/public\" "
      ++ ">> \"$W/logs/18-lockbox.out\" 2>> \"$W/logs/18-lockbox.err\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-t3-lockbox --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ ">> \"$W/logs/18-lockbox.out\" 2>> \"$W/logs/18-lockbox.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 19 30 (
      L.prologue
      ++ "printf '%s' \"${RSI_OPEN_ENDED_WS_DIR:-}\""
    ),
    L.merge 20 "first" ["lockbox_branch", "skip_branch"],
    L.shell 21 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" "
      ++ "> \"$W/logs/21-skip-no-repair.out\" 2> \"$W/logs/21-skip-no-repair.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge 22 "first" ["train_branch", "stop_dev_branch"],
    L.shell 23 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" finalize-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/23-finalize.out\" 2> \"$W/logs/23-finalize.err\"; "
      ++ "printf 'meta-epoch-done'"
    ),
    L.merge 24 "settled" ["boot_done", "epoch_done"],
    # Node 25: Unconditionally restore incumbent vllm_dsv41 on all 3 Sparks (unless RSI_KEEP_FLEET_WARM=1 AND epoch succeeded!)
    L.shell 25 300 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:-}\"; "
      ++ "if [ \"${RSI_KEEP_FLEET_WARM:-0}\" = \"1\" ] && [ -n \"$W\" ] && [ -f \"$W/epoch_final_verdict.json\" ]; then "
      ++ "  printf 'fleet-kept-warm-for-next-epoch'; exit 0; "
      ++ "fi; "
      ++ "systemctl --user stop rsi-spark-tunnel-18101.service rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "for H in \"${RSI_PARENT_HOST:-}\" \"${RSI_FORK_HOST:-}\" \"${RSI_PEER_HOST:-}\"; do "
      ++ "  [ -n \"$H\" ] || continue; "
      ++ "  ssh -o BatchMode=yes -o ConnectTimeout=10 $JOPT \"$H\" "
      ++ "    'docker rm -f nemotron-parent nemotron-peer nemotron-trainer-daemon nemotron-fork 2>/dev/null || true; docker start vllm_dsv41 >/dev/null 2>&1 || true; docker ps -q --filter name=^/vllm_dsv41$' || true; "
      ++ "done; "
      ++ "printf '3spark-vllm-dsv41-restored'"
    ),
  ],
}
) | L.Workflow
