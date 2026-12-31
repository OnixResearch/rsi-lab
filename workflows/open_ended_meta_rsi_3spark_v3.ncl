# Full Self-Hosted 3-Spark Shift-Left Overlapped Parallel Open-Ended Meta-RSI v3 DAG
# (`workflows/open_ended_meta_rsi_3spark_v3.ncl` — 100× RSI v3 Shift-Left Edition)
#
# Evolves v2 with Shift-Left DEV & Post-Train Margin Kill Gates so weak/poisoned epochs
# fail fast in seconds instead of burning 55m+ of held-out VAL GPU time:
#   1. Boot Sparks 1 & 3 (hot-LoRA Nemotron-3.5 vLLM) + Spark 2 (`--network none` offline trainer daemon
#      requiring `logit_margin_probe_in_vram`, `weight_surgery_margin_sweep`, `orpo_exact_2pass_fast`,
#      and `orpo_diff_masked` in `ready.json` before reusing a hot container; otherwise syncs & restarts).
#   2. Object-level DEV frontier pipeline executed across Sparks 1 & 3 (`M_t`):
#        plan-epoch -> propose-frontier -> audit-frontier-novelty
#                   -> expand-router-and-goldilocks -> search-frontier
#   3. Condition Gate (`search-repair-gate`): requires `fixes >= ${RSI_MIN_FIX_ROWS_FOR_EVAL:-2}` (or allow)
#      before fanning out simultaneously across all 3 Sparks:
#        - Branch A (Spark 2, `--network none`): `lint-noble-sft` -> `train-epoch` (in-VRAM logit-margin probe + weight-surgery margin sweep)
#        - Branch B (Sparks 1 & 3): 5-way parallel `propose-meta-program` + 4 Noble kernels -> `join-meta-parallel` -> `commit-kernels-and-gate-meta`
#   4. `join-train-and-meta` (`Merge("all")`) strictly completes BOTH training AND meta-eval!
#   5. NEW Shift-Left Post-Train Margin Kill Gate:
#        `check-train-margin-gate` reads `train_epoch_receipt.json`'s `pre_eval_gate_verdict` (defaults `PROCEED_EVAL`)
#        -> `post-train-margin-gate`:
#             - `run_eval`  (`eq:PROCEED_EVAL`) -> `eval-epoch` -> `eval-lockbox-gate` -> `seal-and-eval-t3-lockbox` / `skip-lockbox-noop` -> `join-lockbox`
#             - `kill_eval` (`ne:PROCEED_EVAL`) -> `skip-eval-shift-left-kill` (`--reason STOP_DEV_POISONED_OR_WEAK`)
#        -> `join-eval-or-margin-kill` (`Merge("first")`) -> `join-train-or-stop` (`Merge("first")`)
#        -> `finalize-epoch` -> unconditional `Merge("settled")` `restore-3spark-vllm-dsv41`.

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "open-ended-meta-rsi-3spark-v3",
    description = "100x RSI v3 Shift-Left Overlapped 3-Spark Meta-RSI DAG: v3 trainer capability gate + min-fix-row DEV gate + simultaneous Spark-2 training overlapped with Sparks-1&3 meta-tournament + post-train logit-margin kill gate before B=1 VAL eval + Merge(settled) vllm_dsv41 custody restore.",
    created = "2026-12-31T05:55:00Z",
    modified = "2026-12-31T05:55:00Z",
  },
  nodes = [
    L.shell_node 0 "boot-3spark-nemotron-fleet" 0 0 0,
    L.shell_node 1 "plan-epoch" 4 1 0,
    L.shell_node 2 "propose-frontier" 8 2 0,
    L.shell_node 3 "audit-frontier-novelty" 12 3 0,
    L.shell_node 4 "expand-router-and-goldilocks" 16 4 0,
    L.shell_node 5 "search-frontier" 20 5 0,
    L.condition_node 6 "search-repair-gate" 24 ["run_train", "stop_dev"] 6 0,
    # Parallel Branch A (Spark 2 offline trainer with in-VRAM logit-margin probe + weight-surgery margin sweep)
    L.shell_node 7 "lint-noble-sft" 27 7 0,
    L.shell_node 8 "train-epoch" 31 8 0,
    # Parallel Branch B (Sparks 1 & 3 meta-code + 4 Noble kernels overlapped with Spark 2 training!)
    L.shell_node 9 "propose-meta-program" 35 7 1,
    L.shell_node 10 "evolve-kernel-skill-router-dot" 39 7 2,
    L.shell_node 11 "evolve-kernel-paired-gate" 43 7 3,
    L.shell_node 12 "evolve-kernel-q16-gemv-relu" 47 7 4,
    L.shell_node 13 "evolve-kernel-evidence-tlv-crc" 51 7 5,
    L.merge_node 14 "join-meta-parallel" 55 ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"] 8 2,
    L.shell_node 15 "commit-kernels-and-gate-meta" 61 9 2,
    # Join Spark 2 training + Sparks 1 & 3 meta-eval strictly before post-train shift-left gate!
    L.merge_node 16 "join-train-and-meta" 65 ["train_done", "meta_done"] 10 0,
    # Shift-Left Post-Train Margin Kill Gate
    L.shell_node 17 "check-train-margin-gate" 68 11 0,
    L.condition_node 18 "post-train-margin-gate" 72 ["run_eval", "kill_eval"] 12 0,
    # Eval + conditional T3 blind lockbox path (`run_eval`)
    L.shell_node 19 "eval-epoch" 75 13 0,
    L.condition_node 20 "eval-lockbox-gate" 79 ["run_lockbox", "skip_lockbox"] 14 0,
    L.shell_node 21 "seal-and-eval-t3-lockbox" 82 15 0,
    L.shell_node 22 "skip-lockbox-noop" 86 15 1,
    L.merge_node 23 "join-lockbox" 90 ["lockbox_branch", "skip_branch"] 16 0,
    # Fast shift-left kill path (`kill_eval`) when post-train margin probe fails
    L.shell_node 24 "skip-eval-shift-left-kill" 93 13 2,
    L.merge_node 25 "join-eval-or-margin-kill" 97 ["eval_done", "kill_eval_done"] 17 0,
    # Fast early-stop branch when DEV search yields fewer than min fix rows
    L.shell_node 26 "skip-train-no-repair-gain" 100 13 3,
    L.merge_node 27 "join-train-or-stop" 104 ["train_branch", "stop_dev_branch"] 18 0,
    L.shell_node 28 "finalize-epoch" 107 19 0,
    L.merge_node 29 "merge-settled-restore" 111 ["boot_done", "epoch_done"] 20 0,
    L.shell_node 30 "restore-3spark-vllm-dsv41" 114 21 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 111 },  # boot_done -> merge-settled-restore
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 20 },
    { source = 21, target = 24 },
    # Condition gate on search-frontier: fan out run_train -> Spark 2 train AND Sparks 1 & 3 meta+4 kernels!
    { source = 25, target = 27 },  # run_train -> lint-noble-sft (Spark 2 branch)
    { source = 25, target = 35 },  # run_train -> propose-meta-program (Sparks 1 & 3 branch)
    { source = 25, target = 39 },  # run_train -> evolve-kernel-skill-router-dot
    { source = 25, target = 43 },  # run_train -> evolve-kernel-paired-gate
    { source = 25, target = 47 },  # run_train -> evolve-kernel-q16-gemv-relu
    { source = 25, target = 51 },  # run_train -> evolve-kernel-evidence-tlv-crc
    { source = 26, target = 100 }, # stop_dev  -> skip-train-no-repair-gain
    # Spark 2 training branch
    { source = 28, target = 31 },  # lint-noble-sft -> train-epoch
    { source = 32, target = 65 },  # train-epoch -> join-train-and-meta (train_done)
    # Sparks 1 & 3 meta + 4 kernels branch
    { source = 36, target = 55 },
    { source = 40, target = 56 },
    { source = 44, target = 57 },
    { source = 48, target = 58 },
    { source = 52, target = 59 },
    { source = 60, target = 61 },  # join-meta-parallel -> commit-kernels-and-gate-meta
    { source = 62, target = 66 },  # commit-kernels-and-gate-meta -> join-train-and-meta (meta_done)
    # Post-join Shift-Left Margin Kill Gate
    { source = 67, target = 68 },  # join-train-and-meta -> check-train-margin-gate
    { source = 69, target = 72 },  # check-train-margin-gate -> post-train-margin-gate
    { source = 73, target = 75 },  # run_eval -> eval-epoch
    { source = 74, target = 93 },  # kill_eval -> skip-eval-shift-left-kill
    # Held-out B=1 eval + conditional T3 blind lockbox
    { source = 76, target = 79 },  # eval-epoch -> eval-lockbox-gate
    { source = 80, target = 82 },  # run_lockbox -> seal-and-eval-t3-lockbox
    { source = 81, target = 86 },  # skip_lockbox -> skip-lockbox-noop
    { source = 83, target = 90 },  # seal-and-eval-t3-lockbox -> join-lockbox (lockbox_branch)
    { source = 87, target = 91 },  # skip-lockbox-noop -> join-lockbox (skip_branch)
    { source = 92, target = 97 },  # join-lockbox -> join-eval-or-margin-kill (eval_done)
    { source = 94, target = 98 },  # skip-eval-shift-left-kill -> join-eval-or-margin-kill (kill_eval_done)
    # Final convergence + unconditional custody restore
    { source = 99, target = 104 }, # join-eval-or-margin-kill -> join-train-or-stop (train_branch)
    { source = 101, target = 105 }, # skip-train-no-repair-gain -> join-train-or-stop (stop_dev_branch)
    { source = 106, target = 107 }, # join-train-or-stop -> finalize-epoch
    { source = 108, target = 112 }, # finalize-epoch -> merge-settled-restore (epoch_done)
    { source = 113, target = 114 }, # merge-settled-restore -> restore-3spark-vllm-dsv41
  ],
  configs = [
    # Node 0: Boot Sparks 1 & 3 (hot-LoRA Nemotron-3.5 vLLM) + Spark 2 (offline v3 trainer daemon) in parallel!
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
      ++ "if [ -n \"$(docker ps -q --filter name=^/nemotron-trainer-daemon$)\" ] "
      ++ "&& test -f \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"logit_margin_probe_in_vram\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_margin_sweep\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_exact_2pass_fast\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_diff_masked\"' \"$DDIR/ready.json\"; then\n"
      ++ "  echo 'REUSED_HOT nemotron-trainer-daemon'; exit 0\n"
      ++ "fi\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f nemotron-trainer-daemon nemotron-fork inkling-s2 2>/dev/null || true\n"
      ++ "mkdir -p \"$DDIR/pending\" \"$DDIR/done\" \"$DDIR/failed\" \"$RH/nemotron-rsi-work/trainer_daemon_code\"\n"
      ++ "rm -f \"$DDIR/ready.json\"\n"
      ++ "EOF_TR1\n"
      ++ "  if command -v rsync >/dev/null 2>&1; then "
      ++ "    RSYNC_SSH=\"ssh -o BatchMode=yes $JOPT\"; "
      ++ "    rsync -rz --no-owner --no-group --no-perms -e \"$RSYNC_SSH\" \"$RSI/\" \"$H2:$RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi/\" >> \"$W/logs/00-boot-s2.out\" 2>> \"$W/logs/00-boot-s2.err\"; "
      ++ "  else "
      ++ "    tar czf - -C \"$RSI\" . | ssh -o BatchMode=yes $JOPT \"$H2\" \"mkdir -p $RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi && tar xzf - -C $RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi\" >> \"$W/logs/00-boot-s2.out\" 2>> \"$W/logs/00-boot-s2.err\"; "
      ++ "  fi; "
      ++ "  ssh -o BatchMode=yes $JOPT \"$H2\" bash -s -- \"$RH\" \"$DDIR\" \"$IMG1\" \"$MDIR\" <<'EOF_TR2' >> \"$W/logs/00-boot-s2.out\" 2>> \"$W/logs/00-boot-s2.err\"\n"
      ++ "set -eu\n"
      ++ "RH=\"$1\"; DDIR=\"$2\"; IMG1=\"$3\"; MDIR=\"$4\"\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/nemotron-trainer-daemon$)\" ] "
      ++ "&& test -f \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"logit_margin_probe_in_vram\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_margin_sweep\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_exact_2pass_fast\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_diff_masked\"' \"$DDIR/ready.json\"; then exit 0; fi\n"
      ++ "docker run -d --name nemotron-trainer-daemon --init --device nvidia.com/gpu=all --ipc=host --network none "
      ++ "-e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
      ++ "-v \"$RH/models:$RH/models:ro\" -v \"$RH/nemotron-rsi-work:$RH/nemotron-rsi-work\" "
      ++ "--entrypoint bash \"$IMG1\" -c \"python3 $RH/nemotron-rsi-work/trainer_daemon_code/nemotron-rsi/routed_skill_trainer.py --daemon-dir $DDIR --base-model-dir $MDIR\"\n"
      ++ "for i in $(seq 1 240); do\n"
      ++ "  if test -f \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"logit_margin_probe_in_vram\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_margin_sweep\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_exact_2pass_fast\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"orpo_diff_masked\"' \"$DDIR/ready.json\"; then "
      ++ "echo 'READY nemotron-trainer-daemon'; exit 0; fi\n"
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
    # Node 1: Plan epoch from ChampionState_t
    L.shell 1 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "mkdir -p \"$W/logs\"; rm -f \"$W/epoch_final_verdict.json\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" plan-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/01-plan.out\" 2> \"$W/logs/01-plan.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 2: Dual-Spark frontier proposal
    L.shell 2 2400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "MD_FLAG=\"\"; if [ \"${RSI_MULTIDOMAIN:-1}\" = \"1\" ]; then MD_FLAG=\"--multidomain\"; fi; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" propose-frontier --ws \"$W\" $MD_FLAG "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--attempts \"${RSI_FRONTIER_ATTEMPTS:-36}\" --min-verified 8 "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/02-propose.out\" 2> \"$W/logs/02-propose.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 3: Strict novelty audit via data-lab
    L.shell 3 120 (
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
      ++ "> \"$W/logs/03-novelty.out\" 2> \"$W/logs/03-novelty.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 4: Expand families + DEV-only Goldilocks Turn-0 Pre-Filter
    L.shell 4 900 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" expand-router-and-split --ws \"$W\" "
      ++ "--endpoint \"$RSI_PARENT_ENDPOINT\" "
      ++ "--max-noble-families \"${RSI_MAX_NOBLE_FAMILIES:-3}\" "
      ++ "--dev-per-family \"${RSI_DEV_PER_FAMILY:-8}\" "
      ++ "--eval-per-family \"${RSI_EVAL_PER_FAMILY:-12}\" "
      ++ "--anchor-per-family \"${RSI_ANCHOR_PER_FAMILY:-2}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/04-expand.out\" 2> \"$W/logs/04-expand.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 5: High-concurrency dual-Spark DEV search + v3 shift-left min-fix-row gate (default >= 2)
    L.shell 5 3600 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" search-frontier --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$RSI_PARENT_ENDPOINT\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/05-search.out\" 2> \"$W/logs/05-search.err\"; "
      ++ "MIN_FIX=\"${RSI_MIN_FIX_ROWS_FOR_EVAL:-2}\"; "
      ++ "python3 -c 'import json,os,sys; d=json.load(open(sys.argv[1])); min_fix=int(sys.argv[2]); fixes=int(d.get(\"g_next_fix_rows\", (d.get(\"goldilocks\") or {}).get(\"missed_but_solvable\", 0))); sft_n=int(d.get(\"g_next_sft_rows\", 0)); allow=os.environ.get(\"RSI_ALLOW_ZERO_REPAIR_TRAIN\", \"0\") == \"1\"; print(\"RUN_TRAIN\" if ((fixes >= min_fix and sft_n >= 2) or allow) else \"STOP_DEV_NO_REPAIR_GAIN\", end=\"\")' \"$W/search_frontier_summary.json\" \"$MIN_FIX\""
    ),
    L.condition 6 [
      { label = "run_train", predicate = "eq:RUN_TRAIN" },
      { label = "stop_dev", predicate = "ne:RUN_TRAIN" },
    ],
    # Node 7 (Branch A — Spark 2): Lint Noble SFT
    L.shell 7 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/sft_lint\"; "
      ++ "if [ -s \"$W/sft_g_next_noble.jsonl\" ]; then "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" lint-noble-sft "
      ++ "--input \"$W/sft_g_next_noble.jsonl\" --corpus-id \"open-ended-meta-ep-$EP\" "
      ++ "--out \"$W/sft_lint\" "
      ++ "> \"$W/logs/07-sft-lint.out\" 2> \"$W/logs/07-sft-lint.err\"; "
      ++ "else mkdir -p \"$W/sft_lint\"; echo '{\"verdict\":\"PASS_NO_NOBLE_ROWS\"}' > \"$W/logs/07-sft-lint.out\"; fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 8 (Branch A — Spark 2 offline `--network none` trainer): ORPO + in-VRAM logit-margin probe + weight-surgery margin sweep
    L.shell 8 3600 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "export RSI_TRAINER_DAEMON_DIR=\"${RSI_TRAINER_DAEMON_DIR:-$RSI_REMOTE_HOME/nemotron-rsi-work/trainer_daemon}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" train-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$RSI_REMOTE_HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--base-model-dir \"$RSI_BASE_MODEL_DIR\" "
      ++ "> \"$W/logs/08-train.out\" 2> \"$W/logs/08-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 9 (Branch B — Sparks 1 & 3, overlapped with Spark 2 training!): Failure-targeted M_t -> M_{t+1} proposal & screening
    L.shell 9 2400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "if [ -s \"$W/meta_mutation_proposal.json\" ] && [ -s \"$W/meta_parent.py\" ]; then printf '%s' \"$W\"; exit 0; fi; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then PEER_EP=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else PEER_EP=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" propose-meta-mutation --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--peer-endpoint \"$PEER_EP\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--attempts \"${RSI_META_ATTEMPTS:-6}\" --meta-candidates \"${RSI_META_CANDIDATES:-4}\" "
      ++ "--meta-screen-tasks \"${RSI_META_SCREEN_TASKS:-4}\" --kernel-repair-turns 0 --target-kernel '' "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-6}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "> \"$W/logs/09-propose-meta.out\" 2> \"$W/logs/09-propose-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Nodes 10-13 (Branch B — Sparks 1 & 3): 4 parallel Noble runtime kernels
    L.shell 10 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PEER_ENDPOINT:-}\"; [ -n \"$EP\" ] || EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel skill_router_dot --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-3}\" "
      ++ "> \"$W/logs/10-kernel-router.out\" 2> \"$W/logs/10-kernel-router.err\"; "
      ++ "printf 'ok'"
    ),
    L.shell 11 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel paired_gate --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-3}\" "
      ++ "> \"$W/logs/11-kernel-gate.out\" 2> \"$W/logs/11-kernel-gate.err\"; "
      ++ "printf 'ok'"
    ),
    L.shell 12 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PEER_ENDPOINT:-}\"; [ -n \"$EP\" ] || EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel q16_gemv_relu --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-3}\" "
      ++ "> \"$W/logs/12-kernel-gemv.out\" 2> \"$W/logs/12-kernel-gemv.err\"; "
      ++ "printf 'ok'"
    ),
    L.shell 13 1800 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$EP\" --target-kernel evidence_tlv_crc --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-3}\" "
      ++ "> \"$W/logs/13-kernel-tlv.out\" 2> \"$W/logs/13-kernel-tlv.err\"; "
      ++ "printf 'ok'"
    ),
    L.merge 14 "all" ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"],
    # Node 15 (Branch B — Sparks 1 & 3): Commit kernels + CA-cached DEV hard-miss meta-gate!
    L.shell 15 4200 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then PEER_EP=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else PEER_EP=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" eval-and-gate-meta --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--peer-endpoint \"$PEER_EP\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--meta-val-tasks \"${RSI_META_VAL_TASKS:-24}\" --min-net-gain \"${RSI_META_MIN_NET_GAIN:-2}\" "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-6}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "> \"$W/logs/15-eval-meta.out\" 2> \"$W/logs/15-eval-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 16: Strict barrier joining Spark 2 train-epoch AND Sparks 1 & 3 eval-and-gate-meta before shift-left margin check!
    L.merge 16 "all" ["train_done", "meta_done"],
    # Node 17: Shift-left post-train margin check (reads `pre_eval_gate_verdict`, defaults `PROCEED_EVAL`)
    L.shell 17 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "VERDICT=$(python3 -c 'import json,os,sys; p=sys.argv[1]; d=json.load(open(p)) if os.path.isfile(p) else {}; v=str(d.get(\"pre_eval_gate_verdict\") or \"PROCEED_EVAL\").strip(); print(\"PROCEED_EVAL\" if v == \"PROCEED_EVAL\" else \"STOP_DEV_POISONED_OR_WEAK\", end=\"\")' \"$W/train_epoch_receipt.json\" 2> \"$W/logs/17-margin-gate.err\"); "
      ++ "printf '%s\\n' \"$VERDICT\" > \"$W/logs/17-margin-gate.out\"; "
      ++ "printf '%s' \"$VERDICT\""
    ),
    # Node 18: Shift-Left Post-Train Margin Condition Gate
    L.condition 18 [
      { label = "run_eval", predicate = "eq:PROCEED_EVAL" },
      { label = "kill_eval", predicate = "ne:PROCEED_EVAL" },
    ],
    # Node 19: Bit-exact B=1 held-out EVAL + rolling anchor verification
    L.shell 19 5400 (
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
      ++ "> \"$W/logs/19-eval.out\" 2> \"$W/logs/19-eval.err\"; "
      ++ "python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(\"RUN_LOCKBOX\" if bool(d.get(\"ready_for_lockbox\", False)) else \"SKIP_LOCKBOX\", end=\"\")' \"$W/epoch_eval_receipt.json\""
    ),
    L.condition 20 [
      { label = "run_lockbox", predicate = "eq:RUN_LOCKBOX" },
      { label = "skip_lockbox", predicate = "ne:RUN_LOCKBOX" },
    ],
    L.shell 21 3600 (
      L.prologue
      ++ "DEC=$(cat); test \"$DEC\" = \"RUN_LOCKBOX\"; "
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/t3_lockbox\"; mkdir -p \"$W/t3_lockbox\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" seal-noble-nssa-t3-epoch-lockbox "
      ++ "--lockbox-id \"open-ended-meta-ep-$EP\" --epoch \"$EP\" --cohorts \"${RSI_LOCKBOX_COHORTS:-4}\" "
      ++ "--population-dir \"$W/t3_lockbox/population\" --sealed-dir \"$W/t3_lockbox/sealed\" "
      ++ "> \"$W/logs/21-lockbox.out\" 2> \"$W/logs/21-lockbox.err\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" export-noble-nssa-t3-epoch-tasks "
      ++ "--population-dir \"$W/t3_lockbox/population\" --out \"$W/t3_lockbox/public\" "
      ++ ">> \"$W/logs/21-lockbox.out\" 2>> \"$W/logs/21-lockbox.err\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-t3-lockbox --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ ">> \"$W/logs/21-lockbox.out\" 2>> \"$W/logs/21-lockbox.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 22 30 (
      L.prologue
      ++ "printf '%s' \"${RSI_OPEN_ENDED_WS_DIR:-}\""
    ),
    L.merge 23 "first" ["lockbox_branch", "skip_branch"],
    # Node 24: Fast shift-left kill when post-train margin probe reports poisoned or weak candidate
    L.shell 24 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" --reason STOP_DEV_POISONED_OR_WEAK "
      ++ "> \"$W/logs/24-skip-margin-kill.out\" 2> \"$W/logs/24-skip-margin-kill.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge 25 "first" ["eval_done", "kill_eval_done"],
    # Node 26: Fast early-stop when DEV search yields fewer than RSI_MIN_FIX_ROWS_FOR_EVAL fixes
    L.shell 26 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" "
      ++ "> \"$W/logs/26-skip-no-repair.out\" 2> \"$W/logs/26-skip-no-repair.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge 27 "first" ["train_branch", "stop_dev_branch"],
    L.shell 28 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" finalize-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/28-finalize.out\" 2> \"$W/logs/28-finalize.err\"; "
      ++ "printf 'meta-epoch-v3-done'"
    ),
    L.merge 29 "settled" ["boot_done", "epoch_done"],
    # Node 30: Unconditional 3-Spark vllm_dsv41 custody restoration (unless RSI_KEEP_FLEET_WARM=1 AND epoch succeeded!)
    L.shell 30 300 (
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
