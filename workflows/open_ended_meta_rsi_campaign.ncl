# Open-Ended Meta-RSI Multi-Epoch Campaign DAG (100% Lattice-Native Orchestration)
#
# Replaces ad-hoc shell wrappers with a single typed Lattice Nickel DAG chaining:
#   0:campaign-preflight
#     |---> 1:run-epoch-a (`open-ended-meta-rsi-3spark`)
#     |       -> 2:mneme-audit-a (`mneme-epistemic-audit`, refreshes `epistemic_brief.json` for `M_t`)
#     |       -> 3:epoch-b-gate [json_eq:/run_epoch_b=true | else]
#     |            |--(run_b)---------> 4:run-epoch-b -> 5:mneme-audit-b --\
#     |            |--(stop_after_a)--> 6:skip-epoch-b-noop ---------------> 7:join-campaign [first]
#     |                                                                          |
#     +-----------------------------------------------------------------> 8:merge-settled-custody [settled]
#                                                                                |
#                                                                                v
#                                                                        9:restore-3spark-custody
#
# Unconditional `Merge("settled")` guarantees 3-Spark `vllm_dsv41` restoration + tunnel teardown
# even if any upstream epoch or Mneme audit fails.
#
# Offline CI dry-run: set `RSI_CAMPAIGN_DRY_RUN=1` to verify the full DAG control flow without GPUs.

let L = import "./lib/rsi_lattice_v2.ncl" in
(
{
  meta = {
    name = "open-ended-meta-rsi-campaign",
    description = "100% Lattice-native multi-epoch Open-Ended Meta-RSI + live Mneme Epistemic Audit campaign orchestrator with conditional Epoch-B gating and unconditional Merge(settled) 3-Spark vllm_dsv41 custody restoration.",
    created = "2026-12-30T04:45:00Z",
    modified = "2027-01-01T00:30:00Z",
  },
  nodes = [
    L.shell_node 0 "campaign-preflight" 0 0 1,
    L.shell_node 1 "run-epoch-a" 4 1 1,
    L.shell_node 2 "mneme-audit-a" 8 2 1,
    L.condition_node 3 "epoch-b-gate" 12 ["run_b", "stop_after_a"] 3 1,
    L.shell_node 4 "run-epoch-b" 15 4 0,
    L.shell_node 5 "mneme-audit-b" 19 5 0,
    L.shell_node 6 "skip-epoch-b-noop" 23 4 2,
    L.merge_node 7 "join-campaign" 27 ["epoch_b_done", "single_done"] 6 1,
    L.merge_node 8 "merge-settled-custody" 30 ["preflight_done", "campaign_done"] 7 1,
    L.shell_node 9 "restore-3spark-custody" 33 8 1,
  ],
  edges = [
    L.edge 1 4,
    L.edge 1 30,
    L.edge 5 8,
    L.edge 9 12,
    L.edge 13 15,
    L.edge 14 23,
    L.edge 16 19,
    L.edge 20 27,
    L.edge 24 28,
    L.edge 29 31,
    L.edge 32 33,
  ],
  configs = [
    # Node 0: Preflight champion state, strict-lint child DAGs, and initialize campaign workspace.
    L.shell 0 180 (
      L.prologue
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "W=\"${RSI_CAMPAIGN_WS:-$(mktemp -d /tmp/lattice-meta-rsi-campaign.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
      ++ "EP_A=\"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\"; "
      ++ "EP_B=\"${RSI_CAMPAIGN_EPOCH_B:-}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "WF_NCL=\"open_ended_meta_rsi_3spark.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark\"; "
      ++ "if [ \"${RSI_100X_V6:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v6.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v6\"; "
      ++ "elif [ \"${RSI_100X_V5:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v5.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v5\"; "
      ++ "elif [ \"${RSI_100X_V4:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v4.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v4\"; "
      ++ "elif [ \"${RSI_100X_V3:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v3.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v3\"; "
      ++ "elif [ \"${RSI_100X_V2:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v2.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v2\"; fi; "
      ++ "\"$LATTICE\" lint --strict \"$ROOT/workflows/$WF_NCL\" > \"$W/logs/00-lint-3spark.out\" 2> \"$W/logs/00-lint-3spark.err\"; "
      ++ "\"$LATTICE\" lint --strict \"$ROOT/workflows/mneme-epistemic-audit.ncl\" > \"$W/logs/00-lint-mneme.out\" 2> \"$W/logs/00-lint-mneme.err\"; "
      ++ "if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
      ++ "  \"$LATTICE\" lint --strict \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/00-lint-frontier.out\" 2> \"$W/logs/00-lint-frontier.err\"; "
      ++ "  if [ \"$DRY\" != \"1\" ]; then "
      ++ "    \"$LATTICE\" sim --all-branches \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/00-sim-frontier.out\" 2> \"$W/logs/00-sim-frontier.err\"; "
      ++ "  fi; "
      ++ "fi; "
      ++ "if [ \"$DRY\" != \"1\" ]; then "
      ++ "  RUN_PRE_SIM=0; "
      ++ "  if [ \"${RSI_100X_V4:-0}\" = \"1\" ] || [ \"${RSI_100X_V3:-0}\" = \"1\" ]; then RUN_PRE_SIM=1; fi; "
      ++ "  if [ \"${RSI_100X_V5:-0}\" = \"1\" ]; then RUN_PRE_SIM=1; fi; "
      ++ "  if [ \"${RSI_100X_V6:-0}\" = \"1\" ]; then RUN_PRE_SIM=1; fi; "
      ++ "  if [ \"$RUN_PRE_SIM\" = \"1\" ]; then "
      ++ "    MNEME_CMD=\"${MNEME_BIN:-}\"; "
      ++ "    if [ -z \"$MNEME_CMD\" ]; then MNEME_CMD=\"$(command -v mneme 2>/dev/null || true)\"; fi; "
      ++ "    if [ -z \"$MNEME_CMD\" ] && [ -x \"$HOME/.local/bin/mneme\" ]; then MNEME_CMD=\"$HOME/.local/bin/mneme\"; fi; "
      ++ "    if [ -n \"$MNEME_CMD\" ] && [ -f \"$ROOT/docs/architecture.mneme\" ]; then "
      ++ "      \"$MNEME_CMD\" check \"$ROOT/docs/architecture.mneme\" --strict > \"$W/logs/00-mneme-arch.out\" 2> \"$W/logs/00-mneme-arch.err\"; "
      ++ "    fi; "
      ++ "    \"$LATTICE\" sim --all-branches \"$ROOT/workflows/$WF_NCL\" > \"$W/logs/00-sim-3spark.out\" 2> \"$W/logs/00-sim-3spark.err\"; "
      ++ "  fi; "
      ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" != \"1\" ] || [ \"${RSI_FRONTIER_STANDALONE:-0}\" != \"1\" ]; then "
      ++ "    ST=\"${RSI_CHAMPION_STATE_PATH:-$EV/champion_state.json}\"; "
      ++ "    [ -f \"$ST\" ] || { echo \"E_MISSING_CHAMPION_STATE: $ST\" >&2; exit 2; }; "
      ++ "  fi; "
      ++ "fi; "
      ++ "printf '{\"schema\":\"rsi-lab.meta-rsi-campaign.preflight.v1\",\"campaign_ws\":\"%s\",\"epoch_a\":\"%s\",\"epoch_b\":\"%s\",\"workflow_ncl\":\"%s\",\"workflow_name\":\"%s\",\"dry_run\":%s,\"mode_100x\":%s,\"mode_100x_v3\":%s,\"mode_100x_v4\":%s,\"mode_100x_v5\":%s,\"mode_100x_v6\":%s,\"mode_frontier_l2l3\":%s,\"frontier_standalone\":%s,\"frontier_mode\":\"%s\"}\\n' "
      ++ "  \"$W\" \"$EP_A\" \"$EP_B\" \"$WF_NCL\" \"$WF_NAME\" \"$([ \"$DRY\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_100X_MODE:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_100X_V3:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_100X_V4:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_100X_V5:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_100X_V6:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && echo true || echo false)\" \"$([ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ] && echo true || echo false)\" \"${RSI_FRONTIER_MODE:-spark_gpu}\" > \"$W/preflight.json\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Execute Epoch A via Lattice (`open-ended-meta-rsi-3spark`, plus optional FrontierRSI L2/L3 G1).
    L.shell 1 14400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
      ++ "EP_A=\"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\"; "
      ++ "EP_B=\"${RSI_CAMPAIGN_EPOCH_B:-}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "WS_A=\"$EV/$EP_A\"; "
      ++ "if [ \"$DRY\" = \"1\" ]; then "
      ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
      ++ "    printf '{\"epoch\":\"%s\",\"status\":\"DRY_RUN_SKIPPED\",\"frontier_l2l3\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_A\" > \"$W/epoch_a.json\"; "
      ++ "  else "
      ++ "    printf '{\"epoch\":\"%s\",\"status\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_A\" > \"$W/epoch_a.json\"; "
      ++ "  fi; "
      ++ "else "
      ++ "  mkdir -p \"$WS_A\"; "
      ++ "  KEEP_WARM=0; if [ -n \"$EP_B\" ] || [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then KEEP_WARM=1; fi; "
      ++ "  WF_NCL=\"open_ended_meta_rsi_3spark.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark\"; "
      ++ "  if [ \"${RSI_100X_V6:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v6.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v6\"; "
      ++ "  elif [ \"${RSI_100X_V5:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v5.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v5\"; "
      ++ "  elif [ \"${RSI_100X_V4:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v4.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v4\"; "
      ++ "  elif [ \"${RSI_100X_V3:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v3.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v3\"; "
      ++ "  elif [ \"${RSI_100X_V2:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v2.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v2\"; fi; "
      ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && [ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ]; then "
      ++ "    FWS_A=\"$WS_A/frontier_l2l3\"; mkdir -p \"$FWS_A/lattice_data\" \"$FWS_A/logs\"; "
      ++ "    if [ \"${RSI_FRONTIER_MODE:-spark_gpu}\" = \"spark_gpu\" ] && [ -n \"${RSI_PARENT_HOST:-}\" ]; then "
      ++ "      H1=\"${RSI_PARENT_HOST}\"; H2=\"${RSI_FORK_HOST:-}\"; H3=\"${RSI_PEER_HOST:-}\"; "
      ++ "      RH=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "      IMG=\"${RSI_VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}\"; "
      ++ "      MDIR=\"${RSI_BASE_MODEL_DIR:-$RH/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "      JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
      ++ "      boot_frontier_vllm() { "
      ++ "        ssh -o BatchMode=yes $JOPT \"$1\" bash -s -- \"$2\" \"$3\" \"$IMG\" \"$RH\" \"$MDIR\" <<'EOF_FVLLM' > \"$4.out\" 2> \"$4.err\"\n"
      ++ "set -eu\n"
      ++ "CNAME=\"$1\"; PORT=\"$2\"; IMG=\"$3\"; RH=\"$4\"; MDIR=\"$5\"\n"
      ++ "if [ -n \"$(docker ps -q --filter name=^/${CNAME}$)\" ] && curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then echo \"REUSED_HOT $CNAME\"; exit 0; fi\n"
      ++ "docker stop vllm_dsv41 2>/dev/null || true\n"
      ++ "docker rm -f \"$CNAME\" 2>/dev/null || true\n"
      ++ "sleep 2\n"
      ++ "docker run -d --name \"$CNAME\" --device nvidia.com/gpu=all --ipc=host --network host "
      ++ "-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USAGE_STATS_DISABLED=1 "
      ++ "-v \"$RH/models:$RH/models:ro\" -v \"$RH/.cache/vllm:/root/.cache/vllm\" -v \"$RH/.cache/flashinfer:/root/.cache/flashinfer\" "
      ++ "\"$IMG\" --model \"$MDIR\" --served-model-name nemotron-3.5-lightning-30b-a3b-bf16 "
      ++ "--host 127.0.0.1 --port \"$PORT\" --dtype bfloat16 --gpu-memory-utilization 0.72 --max-model-len 16384 --max-num-seqs 16 --enforce-eager\n"
      ++ "for i in $(seq 1 180); do if curl -sf \"http://127.0.0.1:${PORT}/v1/models\" >/dev/null 2>&1; then echo \"READY $CNAME\"; exit 0; fi; sleep 3; done\n"
      ++ "docker logs --tail 80 \"$CNAME\" >&2 || true; exit 1\n"
      ++ "EOF_FVLLM\n"
      ++ "      }; "
      ++ "      boot_frontier_vllm \"$H1\" nemotron-parent 8101 \"$FWS_A/logs/00-boot-s1\" & P1=$!; "
      ++ "      P2=\"\"; if [ -n \"$H2\" ]; then ssh -o BatchMode=yes $JOPT \"$H2\" 'docker stop vllm_dsv41 2>/dev/null || true; docker rm -f nemotron-trainer-daemon nemotron-fork 2>/dev/null || true' > \"$FWS_A/logs/00-boot-s2.out\" 2> \"$FWS_A/logs/00-boot-s2.err\" & P2=$!; fi; "
      ++ "      P3=\"\"; if [ -n \"$H3\" ]; then boot_frontier_vllm \"$H3\" nemotron-peer 8103 \"$FWS_A/logs/00-boot-s3\" & P3=$!; fi; "
      ++ "      RC=0; wait \"$P1\" || RC=$?; [ -n \"$P2\" ] && { wait \"$P2\" || RC=$?; }; [ -n \"$P3\" ] && { wait \"$P3\" || RC=$?; }; [ \"$RC\" = \"0\" ] || exit \"$RC\"; "
      ++ "      systemctl --user stop rsi-spark-tunnel-18101.service 2>/dev/null || true; systemctl --user reset-failed rsi-spark-tunnel-18101.service 2>/dev/null || true; "
      ++ "      systemd-run --user --unit=rsi-spark-tunnel-18101 --property=Restart=always --property=RestartSec=3s -- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18101:127.0.0.1:8101 \"$H1\"; "
      ++ "      if [ -n \"$H3\" ]; then "
      ++ "        systemctl --user stop rsi-spark-tunnel-18103.service 2>/dev/null || true; systemctl --user reset-failed rsi-spark-tunnel-18103.service 2>/dev/null || true; "
      ++ "        systemd-run --user --unit=rsi-spark-tunnel-18103 --property=Restart=always --property=RestartSec=3s -- ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $JOPT -L 127.0.0.1:18103:127.0.0.1:8103 \"$H3\"; "
      ++ "      fi; "
      ++ "      for i in $(seq 1 20); do if curl -sf http://127.0.0.1:18101/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; "
      ++ "      curl -sf http://127.0.0.1:18101/v1/models > \"$FWS_A/logs/00-boot-models.json\"; "
      ++ "      if [ -n \"$H3\" ]; then for i in $(seq 1 20); do if curl -sf http://127.0.0.1:18103/v1/models >/dev/null 2>&1; then break; fi; sleep 1; done; curl -sf http://127.0.0.1:18103/v1/models >> \"$FWS_A/logs/00-boot-models.json\"; fi; "
      ++ "    fi; "
      ++ "    RSI_FRONTIER_WS_DIR=\"$FWS_A\" RSI_FRONTIER_GEN=\"G1\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
      ++ "      \"$LATTICE\" import --data-dir \"$FWS_A/lattice_data\" \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/01-import-frontier-a.out\" 2> \"$W/logs/01-import-frontier-a.err\"; "
      ++ "    RSI_FRONTIER_WS_DIR=\"$FWS_A\" RSI_FRONTIER_GEN=\"G1\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
      ++ "      \"$LATTICE\" run --allow-local-effects --data-dir \"$FWS_A/lattice_data\" --record-cassette \"$FWS_A\" frontier-rsi-l2-l3-3spark > \"$W/logs/01-run-frontier-a.out\" 2> \"$W/logs/01-run-frontier-a.err\"; "
      ++ "    printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\",\"frontier_l2l3\":\"COMPLETED\",\"frontier_standalone\":true}\\n' \"$EP_A\" > \"$W/epoch_a.json\"; "
      ++ "  else "
      ++ "    RSI_OPEN_ENDED_WS_DIR=\"$WS_A\" RSI_KEEP_FLEET_WARM=\"$KEEP_WARM\" "
      ++ "      \"$LATTICE\" import --data-dir \"$WS_A/lattice_data\" \"$ROOT/workflows/$WF_NCL\" > \"$W/logs/01-import-a.out\" 2> \"$W/logs/01-import-a.err\"; "
      ++ "    RSI_OPEN_ENDED_WS_DIR=\"$WS_A\" RSI_KEEP_FLEET_WARM=\"$KEEP_WARM\" "
      ++ "      \"$LATTICE\" run --allow-local-effects --data-dir \"$WS_A/lattice_data\" --record-cassette \"$WS_A\" \"$WF_NAME\" > \"$W/logs/01-run-a.out\" 2> \"$W/logs/01-run-a.err\"; "
      ++ "    if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
      ++ "      FWS_A=\"$WS_A/frontier_l2l3\"; mkdir -p \"$FWS_A/lattice_data\"; "
      ++ "      RSI_FRONTIER_WS_DIR=\"$FWS_A\" RSI_FRONTIER_GEN=\"G1\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
      ++ "        \"$LATTICE\" import --data-dir \"$FWS_A/lattice_data\" \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/01-import-frontier-a.out\" 2> \"$W/logs/01-import-frontier-a.err\"; "
      ++ "      RSI_FRONTIER_WS_DIR=\"$FWS_A\" RSI_FRONTIER_GEN=\"G1\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
      ++ "        \"$LATTICE\" run --allow-local-effects --data-dir \"$FWS_A/lattice_data\" --record-cassette \"$FWS_A\" frontier-rsi-l2-l3-3spark > \"$W/logs/01-run-frontier-a.out\" 2> \"$W/logs/01-run-frontier-a.err\"; "
      ++ "      \"${RSI_PYTHON:-python3}\" \"$RSI/frontier_rsi_stage.py\" score-existing-epoch --epoch-dir \"$WS_A\" --ws \"$FWS_A\" --out \"$FWS_A/existing_epoch_score.json\" > \"$W/logs/01-score-existing-a.out\" 2> \"$W/logs/01-score-existing-a.err\" || true; "
      ++ "      printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\",\"frontier_l2l3\":\"COMPLETED\",\"frontier_standalone\":false}\\n' \"$EP_A\" > \"$W/epoch_a.json\"; "
      ++ "    else "
      ++ "      printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\"}\\n' \"$EP_A\" > \"$W/epoch_a.json\"; "
      ++ "    fi; "
      ++ "  fi; "
      ++ "fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 2: Inter-epoch live Mneme Epistemic Audit (refreshes `epistemic_brief.json` for `M_t`) + emit Epoch-B gate JSON.
    L.shell 2 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
      ++ "EP_A=\"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\"; "
      ++ "EP_B=\"${RSI_CAMPAIGN_EPOCH_B:-}\"; "
      ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
      ++ "MWS=\"${RSI_MNEME_AUDIT_WS:-$ROOT/.runtime/mneme-epistemic-audit}\"; "
      ++ "HIST=\"${RSI_CAMPAIGN_HISTORY_EPOCHS:-}\"; "
      ++ "EPOCHS_A=$(printf '%s %s' \"$HIST\" \"$EP_A\" | xargs); "
      ++ "AUDIT_A=\"${RSI_CAMPAIGN_AUDIT_A:-$EPOCHS_A}\"; "
      ++ "if [ \"$DRY\" = \"1\" ]; then "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_A\" > \"$W/mneme_a.json\"; "
      ++ "elif [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && [ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ]; then "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"SKIPPED_FRONTIER_STANDALONE\"}\\n' \"$EP_A\" > \"$W/mneme_a.json\"; "
      ++ "else "
      ++ "  CAS_A=\"$MWS/cassette_${EP_A}\"; "
      ++ "  rm -rf \"$MWS/lattice_data\" \"$CAS_A\"; mkdir -p \"$MWS/lattice_data\" \"$CAS_A\"; "
      ++ "  RSI_MNEME_EPOCHS=\"$EPOCHS_A\" RSI_MNEME_AUDIT_EPOCHS=\"$AUDIT_A\" "
      ++ "    \"$LATTICE\" import --data-dir \"$MWS/lattice_data\" \"$ROOT/workflows/mneme-epistemic-audit.ncl\" > \"$W/logs/02-import-mneme-a.out\" 2> \"$W/logs/02-import-mneme-a.err\"; "
      ++ "  RSI_MNEME_EPOCHS=\"$EPOCHS_A\" RSI_MNEME_AUDIT_EPOCHS=\"$AUDIT_A\" "
      ++ "    \"$LATTICE\" run --allow-local-effects --data-dir \"$MWS/lattice_data\" --record-cassette \"$CAS_A\" mneme-epistemic-audit > \"$W/logs/02-run-mneme-a.out\" 2> \"$W/logs/02-run-mneme-a.err\"; "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"COMPLETED\"}\\n' \"$EP_A\" > \"$W/mneme_a.json\"; "
      ++ "fi; "
      ++ "RUN_B=false; "
      ++ "if [ -n \"$EP_B\" ]; then RUN_B=true; fi; "
      ++ "if [ \"${RSI_STOP_ON_PROMOTE:-0}\" = \"1\" ]; then "
      ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && [ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ]; then "
      ++ "    if [ -f \"$EV/$EP_A/frontier_l2l3/generation_decision.json\" ]; then "
      ++ "      if grep -q '\"promote\"[[:space:]]*:[[:space:]]*true' \"$EV/$EP_A/frontier_l2l3/generation_decision.json\"; then RUN_B=false; fi; "
      ++ "    fi; "
      ++ "  elif [ -f \"$EV/$EP_A/epoch_final_verdict.json\" ]; then "
      ++ "    if grep -q '\"verdict\"[[:space:]]*:[[:space:]]*\"PROMOTE\"' \"$EV/$EP_A/epoch_final_verdict.json\"; then RUN_B=false; fi; "
      ++ "  fi; "
      ++ "fi; "
      ++ "printf '{\"campaign_ws\":\"%s\",\"epoch_a\":\"%s\",\"epoch_b\":\"%s\",\"run_epoch_b\":%s}' \"$W\" \"$EP_A\" \"$EP_B\" \"$RUN_B\""
    ),
    # Node 3: Typed fail-closed condition gate for Epoch B.
    L.condition 3 [
      L.branch "run_b" (L.pred_json_eq_bool "/run_epoch_b" true),
      L.else_branch "stop_after_a",
    ],
    # Node 4: Execute Epoch B via Lattice (`open-ended-meta-rsi-3spark`, plus optional FrontierRSI L2/L3 G2 with G1->G2 handoff).
    L.shell_with_env 4 14400
      [ L.env_var "CAMPAIGN_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$CAMPAIGN_WS\"; "
        ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
        ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
        ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
        ++ "EP_A=\"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\"; "
        ++ "EP_B=\"${RSI_CAMPAIGN_EPOCH_B:?set RSI_CAMPAIGN_EPOCH_B}\"; "
        ++ "EV=\"${RSI_EVIDENCE_ROOT:-$ROOT/data/evidence/open_ended_rsi_v58}\"; "
        ++ "WS_B=\"$EV/$EP_B\"; "
        ++ "if [ \"$DRY\" = \"1\" ]; then "
        ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
        ++ "    printf '{\"epoch\":\"%s\",\"status\":\"DRY_RUN_SKIPPED\",\"frontier_l2l3\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_B\" > \"$W/epoch_b.json\"; "
        ++ "  else "
        ++ "    printf '{\"epoch\":\"%s\",\"status\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_B\" > \"$W/epoch_b.json\"; "
        ++ "  fi; "
        ++ "else "
        ++ "  mkdir -p \"$WS_B\"; "
        ++ "  KEEP_WARM_B=0; if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then KEEP_WARM_B=1; fi; "
        ++ "  WF_NCL=\"open_ended_meta_rsi_3spark.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark\"; "
        ++ "  if [ \"${RSI_100X_V6:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v6.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v6\"; "
        ++ "  elif [ \"${RSI_100X_V5:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v5.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v5\"; "
        ++ "  elif [ \"${RSI_100X_V4:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v4.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v4\"; "
        ++ "  elif [ \"${RSI_100X_V3:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v3.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v3\"; "
        ++ "  elif [ \"${RSI_100X_V2:-0}\" = \"1\" ]; then WF_NCL=\"open_ended_meta_rsi_3spark_v2.ncl\"; WF_NAME=\"open-ended-meta-rsi-3spark-v2\"; fi; "
        ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
        ++ "    FWS_A=\"$EV/$EP_A/frontier_l2l3\"; FWS_B=\"$WS_B/frontier_l2l3\"; mkdir -p \"$FWS_B/lattice_data\"; "
        ++ "    F_PARENT_GEN=\"\"; "
        ++ "    if [ -d \"$FWS_A/generations/G1\" ]; then "
        ++ "      rm -rf \"$FWS_B/generations/G1\"; mkdir -p \"$FWS_B/generations\"; "
        ++ "      cp -Rp \"$FWS_A/generations/G1\" \"$FWS_B/generations/G1\"; "
        ++ "      F_PARENT_GEN=\"G1\"; "
        ++ "    fi; "
        ++ "    if [ -f \"$FWS_A/generation_summary_G1.json\" ]; then "
        ++ "      cp -p \"$FWS_A/generation_summary_G1.json\" \"$FWS_B/generation_summary_G1.json\"; "
        ++ "    fi; "
        ++ "  fi; "
        ++ "  if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && [ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ]; then "
        ++ "    RSI_FRONTIER_WS_DIR=\"$FWS_B\" RSI_FRONTIER_GEN=\"G2\" RSI_FRONTIER_PARENT_GEN=\"${RSI_FRONTIER_PARENT_GEN:-$F_PARENT_GEN}\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
        ++ "      \"$LATTICE\" import --data-dir \"$FWS_B/lattice_data\" \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/04-import-frontier-b.out\" 2> \"$W/logs/04-import-frontier-b.err\"; "
        ++ "    RSI_FRONTIER_WS_DIR=\"$FWS_B\" RSI_FRONTIER_GEN=\"G2\" RSI_FRONTIER_PARENT_GEN=\"${RSI_FRONTIER_PARENT_GEN:-$F_PARENT_GEN}\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
        ++ "      \"$LATTICE\" run --allow-local-effects --data-dir \"$FWS_B/lattice_data\" --record-cassette \"$FWS_B\" frontier-rsi-l2-l3-3spark > \"$W/logs/04-run-frontier-b.out\" 2> \"$W/logs/04-run-frontier-b.err\"; "
        ++ "    printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\",\"frontier_l2l3\":\"COMPLETED\",\"frontier_standalone\":true}\\n' \"$EP_B\" > \"$W/epoch_b.json\"; "
        ++ "  else "
        ++ "    RSI_OPEN_ENDED_WS_DIR=\"$WS_B\" RSI_KEEP_FLEET_WARM=\"$KEEP_WARM_B\" "
        ++ "      \"$LATTICE\" import --data-dir \"$WS_B/lattice_data\" \"$ROOT/workflows/$WF_NCL\" > \"$W/logs/04-import-b.out\" 2> \"$W/logs/04-import-b.err\"; "
        ++ "    RSI_OPEN_ENDED_WS_DIR=\"$WS_B\" RSI_KEEP_FLEET_WARM=\"$KEEP_WARM_B\" "
        ++ "      \"$LATTICE\" run --allow-local-effects --data-dir \"$WS_B/lattice_data\" --record-cassette \"$WS_B\" \"$WF_NAME\" > \"$W/logs/04-run-b.out\" 2> \"$W/logs/04-run-b.err\"; "
        ++ "    if [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ]; then "
        ++ "      RSI_FRONTIER_WS_DIR=\"$FWS_B\" RSI_FRONTIER_GEN=\"G2\" RSI_FRONTIER_PARENT_GEN=\"${RSI_FRONTIER_PARENT_GEN:-$F_PARENT_GEN}\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
        ++ "        \"$LATTICE\" import --data-dir \"$FWS_B/lattice_data\" \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" > \"$W/logs/04-import-frontier-b.out\" 2> \"$W/logs/04-import-frontier-b.err\"; "
        ++ "      RSI_FRONTIER_WS_DIR=\"$FWS_B\" RSI_FRONTIER_GEN=\"G2\" RSI_FRONTIER_PARENT_GEN=\"${RSI_FRONTIER_PARENT_GEN:-$F_PARENT_GEN}\" RSI_FRONTIER_MODE=\"${RSI_FRONTIER_MODE:-spark_gpu}\" "
        ++ "        \"$LATTICE\" run --allow-local-effects --data-dir \"$FWS_B/lattice_data\" --record-cassette \"$FWS_B\" frontier-rsi-l2-l3-3spark > \"$W/logs/04-run-frontier-b.out\" 2> \"$W/logs/04-run-frontier-b.err\"; "
        ++ "      \"${RSI_PYTHON:-python3}\" \"$RSI/frontier_rsi_stage.py\" score-existing-epoch --epoch-dir \"$WS_B\" --ws \"$FWS_B\" --out \"$FWS_B/existing_epoch_score.json\" > \"$W/logs/04-score-existing-b.out\" 2> \"$W/logs/04-score-existing-b.err\" || true; "
        ++ "      printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\",\"frontier_l2l3\":\"COMPLETED\",\"frontier_standalone\":false}\\n' \"$EP_B\" > \"$W/epoch_b.json\"; "
        ++ "    else "
        ++ "      printf '{\"epoch\":\"%s\",\"status\":\"COMPLETED\"}\\n' \"$EP_B\" > \"$W/epoch_b.json\"; "
        ++ "    fi; "
        ++ "  fi; "
        ++ "fi; "
        ++ "printf '%s' \"$W\""
      ),
    # Node 5: Post-campaign live Mneme Epistemic Audit including Epoch B.
    L.shell 5 900 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
      ++ "EP_A=\"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\"; "
      ++ "EP_B=\"${RSI_CAMPAIGN_EPOCH_B:?set RSI_CAMPAIGN_EPOCH_B}\"; "
      ++ "MWS=\"${RSI_MNEME_AUDIT_WS:-$ROOT/.runtime/mneme-epistemic-audit}\"; "
      ++ "HIST=\"${RSI_CAMPAIGN_HISTORY_EPOCHS:-}\"; "
      ++ "EPOCHS_B=$(printf '%s %s %s' \"$HIST\" \"$EP_A\" \"$EP_B\" | xargs); "
      ++ "AUDIT_B=\"${RSI_CAMPAIGN_AUDIT_B:-$EPOCHS_B}\"; "
      ++ "if [ \"$DRY\" = \"1\" ]; then "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"DRY_RUN_SKIPPED\"}\\n' \"$EP_B\" > \"$W/mneme_b.json\"; "
      ++ "elif [ \"${RSI_FRONTIER_L2L3:-0}\" = \"1\" ] && [ \"${RSI_FRONTIER_STANDALONE:-0}\" = \"1\" ]; then "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"SKIPPED_FRONTIER_STANDALONE\"}\\n' \"$EP_B\" > \"$W/mneme_b.json\"; "
      ++ "else "
      ++ "  CAS_B=\"$MWS/cassette_${EP_B}\"; "
      ++ "  rm -rf \"$MWS/lattice_data\" \"$CAS_B\"; mkdir -p \"$MWS/lattice_data\" \"$CAS_B\"; "
      ++ "  RSI_MNEME_EPOCHS=\"$EPOCHS_B\" RSI_MNEME_AUDIT_EPOCHS=\"$AUDIT_B\" "
      ++ "    \"$LATTICE\" import --data-dir \"$MWS/lattice_data\" \"$ROOT/workflows/mneme-epistemic-audit.ncl\" > \"$W/logs/05-import-mneme-b.out\" 2> \"$W/logs/05-import-mneme-b.err\"; "
      ++ "  RSI_MNEME_EPOCHS=\"$EPOCHS_B\" RSI_MNEME_AUDIT_EPOCHS=\"$AUDIT_B\" "
      ++ "    \"$LATTICE\" run --allow-local-effects --data-dir \"$MWS/lattice_data\" --record-cassette \"$CAS_B\" mneme-epistemic-audit > \"$W/logs/05-run-mneme-b.out\" 2> \"$W/logs/05-run-mneme-b.err\"; "
      ++ "  printf '{\"epoch\":\"%s\",\"mneme_audit\":\"COMPLETED\"}\\n' \"$EP_B\" > \"$W/mneme_b.json\"; "
      ++ "fi; "
      ++ "printf '{\"status\":\"TWO_EPOCH_COMPLETE\",\"campaign_ws\":\"%s\"}' \"$W\""
    ),
    # Node 6: Clean single-epoch or early-promote completion branch.
    L.shell_with_env 6 60
      [ L.env_var "CAMPAIGN_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$CAMPAIGN_WS\"; "
        ++ "printf '{\"status\":\"SINGLE_EPOCH_COMPLETE\",\"campaign_ws\":\"%s\"}\\n' \"$W\" > \"$W/epoch_b_skipped.json\"; "
        ++ "printf '{\"status\":\"SINGLE_EPOCH_COMPLETE\",\"campaign_ws\":\"%s\"}' \"$W\""
      ),
    L.merge_first 7 ["epoch_b_done", "single_done"],
    L.merge_settled 8 ["preflight_done", "campaign_done"],
    # Node 9: Unconditional 3-Spark vllm_dsv41 custody restoration + campaign summary receipt.
    L.shell_with_env 9 300
      [ L.env_var "CAMPAIGN_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$CAMPAIGN_WS\"; "
        ++ "DRY=\"${RSI_CAMPAIGN_DRY_RUN:-0}\"; "
        ++ "RESTORED=\"skipped_dry_run\"; "
        ++ "if [ \"$DRY\" != \"1\" ]; then "
        ++ "  systemctl --user stop rsi-spark-tunnel-18101.service rsi-spark-tunnel-18103.service 2>/dev/null || true; "
        ++ "  JOPT=\"\"; if [ -n \"${RSI_SSH_PROXY_JUMP:-}\" ]; then JOPT=\"-J ${RSI_SSH_PROXY_JUMP}\"; fi; "
        ++ "  for H in \"${RSI_PARENT_HOST:-}\" \"${RSI_FORK_HOST:-}\" \"${RSI_PEER_HOST:-}\"; do "
        ++ "    [ -n \"$H\" ] || continue; "
        ++ "    ssh -o BatchMode=yes -o ConnectTimeout=10 $JOPT \"$H\" "
        ++ "      \"docker rm -f nemotron-parent nemotron-peer nemotron-trainer-daemon nemotron-fork 2>/dev/null || true; docker start vllm_dsv41 >/dev/null 2>&1 || true\" || true; "
        ++ "  done; "
        ++ "  RESTORED=\"restored\"; "
        ++ "fi; "
        ++ "printf '{\"schema\":\"rsi-lab.meta-rsi-campaign.summary.v1\",\"campaign_ws\":\"%s\",\"fleet_custody\":\"%s\",\"epoch_a\":\"%s\",\"epoch_b\":\"%s\"}\\n' "
        ++ "  \"$W\" \"$RESTORED\" \"${RSI_CAMPAIGN_EPOCH_A:-meta_epoch_dry_a}\" \"${RSI_CAMPAIGN_EPOCH_B:-}\" | tee \"$W/campaign_summary.json\""
      ),
  ],
}
) | L.Workflow
