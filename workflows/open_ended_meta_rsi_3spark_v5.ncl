# Full Self-Hosted 3-Spark Breakthrough Overlapped Parallel Open-Ended Meta-RSI v5 DAG
# (`workflows/open_ended_meta_rsi_3spark_v5.ncl` — 100× RSI + Meta-RSI v5 Breakthrough Edition)
#
# Preserves 100% of v4's 42-node / 55-edge shift-left overlapped DAG topology and upgrades it for
# the six v5 Breakthrough Edition pillars (`B1–B6`, prospective at `meta_epoch_055+`):
#   - B1 (Closed-Loop Tree-Search Meta-RSI): Both `run_train` and `early-stop` decoupled Branch B
#     `propose-meta-mutation` stages default `RSI_META_CANDIDATES:-6`, `RSI_META_ATTEMPTS:-10`,
#     `RSI_META_SCREEN_TASKS:-6` to unlock 7th-hook `select_next_repair_action` branching &
#     `E_META_TRIVIAL_EPSILON_TWEAK` structural diversity while keeping `M_3` bit-exact & CA cache intact.
#   - B2 (Kernel Evolution Bugfix): Parallel 4-kernel Branch B (`skill_router_dot`, `paired_gate`,
#     `q16_gemv_relu`, `evidence_tlv_crc`) runs on 100% of epochs (train + early-stop) with fixed
#     scratch CA store initialization for live `K_t -> K_{t+1}` evolution.
#   - B3 (7x Faster Dual-Spark DEV Slot Preflight + Compute-Cap Margin): `eval-epoch` resolves
#     `RSI_PEER_ENDPOINT` alongside `RSI_PARENT_ENDPOINT` for dual-Spark DEV-only `dev_slot_preflight`
#     (keeping held-out `EVAL` strictly `B=1` + prefix-cache reset), while `train-epoch` defaults
#     `RSI_PROBE_MAX_PAIRS:-3` and `RSI_PROBE_BATCH_SIZE:-1` to keep full-epoch DEV <= 7,200s.
#   - B4 (Full-Density Shadow Donor Lexical Centroids + `RSI_SECOND_MIN_COS:-0.15`): `train-epoch`
#     defaults `RSI_SECOND_MIN_COS:-0.15` to activate 2-parent exact thin-QR SVD blends (`A + B -> AB`).
#   - B5 (High-Yield Pure-Noble `12 -> 3` Funnel & Symmetric Best-So-Far Search): `propose-frontier`
#     defaults `RSI_MULTIDOMAIN:-0`, `RSI_FRONTIER_ATTEMPTS:-48`, `RSI_PROPOSE_MAX_TOKENS:-4096`.
#   - B6 (`scale_1.25` Non-Poisoned Extrapolation Surgery + `RSI_MIN_TRAIN_STEPS:-12`):
#     Node 0 (`EOF_TR1` + `EOF_TR2` pre-check & wait loop) enforces all 7 Spark-2 trainer capabilities
#     (`logit_margin_probe_in_vram`, `weight_surgery_margin_sweep`, `batched_logit_margin_probe`,
#     `antipattern_early_prune_surgery`, `weight_surgery_extrapolation_125`, `orpo_exact_2pass_fast`,
#     `orpo_diff_masked`) with `rsync`/`tar`-over-SSH fallback, and `train-epoch` defaults
#     `RSI_MIN_TRAIN_STEPS:-12` and `RSI_SURGERY_INCLUDE_EXTRAPOLATION:-1`.
#   - Unconditional `Merge("settled")` guarantees `restore-3spark-vllm-dsv41` custody recovery on
#     every success, early-stop, or upstream failure path.

let L = import "./lib/rsi_lattice.ncl" in
let cmd_propose_meta = fun log_stem =>
  L.prologue
  ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
  ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
  ++ "if [ -s \"$W/meta_mutation_proposal.json\" ] && [ -s \"$W/meta_parent.py\" ]; then printf '%s' \"$W\"; exit 0; fi; "
  ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then PEER_EP=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else PEER_EP=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
  ++ "python3 \"$RSI/open_ended_meta_stage.py\" propose-meta-mutation --state-path \"$ST\" --ws \"$W\" "
  ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
  ++ "--peer-endpoint \"$PEER_EP\" "
  ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
  ++ "--attempts \"${RSI_META_ATTEMPTS:-10}\" --meta-candidates \"${RSI_META_CANDIDATES:-6}\" "
  ++ "--meta-screen-tasks \"${RSI_META_SCREEN_TASKS:-6}\" --kernel-repair-turns 0 --target-kernel '' "
  ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-6}\" "
  ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "printf '%s' \"$W\""
in
let cmd_evolve_kernel = fun kernel_name prefer_peer log_stem =>
  L.prologue
  ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
  ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
  ++ (
    if prefer_peer then
      "if [ -n \"${RSI_PEER_HOST:-}\" ]; then EP=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else EP=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "[ -n \"$EP\" ] || EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
    else
      "EP=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
  )
  ++ "python3 \"$RSI/open_ended_meta_stage.py\" evolve-single-kernel --state-path \"$ST\" --ws \"$W\" "
  ++ "--endpoint \"$EP\" --target-kernel " ++ kernel_name ++ " --kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-3}\" "
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "printf 'ok'"
in
let cmd_eval_meta = fun log_stem =>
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
  ++ "> \"$W/logs/" ++ log_stem ++ ".out\" 2> \"$W/logs/" ++ log_stem ++ ".err\"; "
  ++ "printf '%s' \"$W\""
in
(
{
  meta = {
    name = "open-ended-meta-rsi-3spark-v5",
    description = "100x RSI + Meta-RSI v5 (Breakthrough Edition) Overlapped 3-Spark DAG: 7-capability Spark-2 trainer gate with scale_1.25 extrapolation surgery + 48-attempt/4096-tok pure-Noble 12-family funnel + post-triage dead-frontier gate + 100% decoupled Branch B (K=6, 10 attempts, 6 screen tasks + 4 Noble kernels) + 2-parent SVD blend (RSI_SECOND_MIN_COS=0.15) + 12-step/3-pair B=1 probe + dual-Spark DEV slot preflight + post-train margin kill gate + Merge(settled) vllm_dsv41 custody restore.",
    created = "2026-12-31T16:25:00Z",
    modified = "2026-12-31T16:25:00Z",
  },
  nodes = [
    L.shell_node 0 "boot-3spark-nemotron-fleet" 0 0 0,
    L.shell_node 1 "plan-epoch" 4 1 0,
    L.shell_node 2 "propose-frontier" 8 2 0,
    L.shell_node 3 "audit-frontier-novelty" 12 3 0,
    L.shell_node 4 "expand-router-and-goldilocks" 16 4 0,
    # Shift-Left Post-Triage Goldilocks Gate (BEFORE search-frontier!)
    L.shell_node 5 "check-post-triage-goldilocks" 20 5 0,
    L.condition_node 6 "post-triage-goldilocks-gate" 24 ["run_search", "dead_frontier"] 6 0,
    L.shell_node 7 "search-frontier" 27 7 0,
    L.condition_node 8 "search-repair-gate" 31 ["run_train", "stop_dev"] 8 0,
    # Parallel Branch A (Spark 2 offline trainer with v5 5-way extrapolation surgery + B=1 3-pair probe + 12 steps)
    L.shell_node 9 "lint-noble-sft" 34 9 0,
    L.shell_node 10 "train-epoch" 38 10 0,
    # Parallel Branch B on run_train (Sparks 1 & 3 tree-search meta-code + 4 Noble kernels overlapped with Spark 2 training!)
    L.shell_node 11 "propose-meta-program" 42 9 1,
    L.shell_node 12 "evolve-kernel-skill-router-dot" 46 9 2,
    L.shell_node 13 "evolve-kernel-paired-gate" 50 9 3,
    L.shell_node 14 "evolve-kernel-q16-gemv-relu" 54 9 4,
    L.shell_node 15 "evolve-kernel-evidence-tlv-crc" 58 9 5,
    L.merge_node 16 "join-meta-parallel" 62 ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"] 10 2,
    L.shell_node 17 "commit-kernels-and-gate-meta" 68 11 2,
    # Join Spark 2 training + Sparks 1 & 3 meta-eval strictly before post-train shift-left margin kill gate
    L.merge_node 18 "join-train-and-meta" 72 ["train_done", "meta_done"] 12 0,
    # Shift-Left Post-Train Margin Kill Gate
    L.shell_node 19 "check-train-margin-gate" 75 13 0,
    L.condition_node 20 "post-train-margin-gate" 79 ["run_eval", "kill_eval"] 14 0,
    # Eval + conditional T3 blind lockbox path (`run_eval`)
    L.shell_node 21 "eval-epoch" 82 15 0,
    L.condition_node 22 "eval-lockbox-gate" 86 ["run_lockbox", "skip_lockbox"] 16 0,
    L.shell_node 23 "seal-and-eval-t3-lockbox" 89 17 0,
    L.shell_node 24 "skip-lockbox-noop" 93 17 1,
    L.merge_node 25 "join-lockbox" 97 ["lockbox_branch", "skip_branch"] 18 0,
    # Fast shift-left kill path (`kill_eval`) when post-train margin probe fails
    L.shell_node 26 "skip-eval-shift-left-kill" 100 15 2,
    L.merge_node 27 "join-eval-or-margin-kill" 104 ["eval_done", "kill_eval_done"] 19 0,
    # Fast early-stop paths (`dead_frontier` before search OR `stop_dev` after search)
    L.shell_node 28 "skip-search-dead-frontier" 107 7 6,
    L.shell_node 29 "skip-train-no-repair-gain" 111 9 6,
    L.merge_node 30 "join-early-stop" 115 ["dead_frontier_branch", "stop_dev_branch"] 10 6,
    # Decoupled Branch B on early-stop epochs (Sparks 1 & 3 tree-search meta-code + 4 Noble kernels ALWAYS run!)
    L.shell_node 31 "early-stop-propose-meta-program" 118 11 6,
    L.shell_node 32 "early-stop-evolve-kernel-skill-router-dot" 122 11 7,
    L.shell_node 33 "early-stop-evolve-kernel-paired-gate" 126 11 8,
    L.shell_node 34 "early-stop-evolve-kernel-q16-gemv-relu" 130 11 9,
    L.shell_node 35 "early-stop-evolve-kernel-evidence-tlv-crc" 134 11 10,
    L.merge_node 36 "early-stop-join-meta-parallel" 138 ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"] 12 7,
    L.shell_node 37 "early-stop-commit-kernels-and-gate-meta" 144 13 7,
    # Final convergence + unconditional custody restore
    L.merge_node 38 "join-train-or-stop" 148 ["train_branch", "early_stop_meta_branch"] 20 0,
    L.shell_node 39 "finalize-epoch" 151 21 0,
    L.merge_node 40 "merge-settled-restore" 155 ["boot_done", "epoch_done"] 22 0,
    L.shell_node 41 "restore-3spark-vllm-dsv41" 158 23 0,
  ],
  edges = [
    { source = 1, target = 4 },     # boot -> plan-epoch
    { source = 1, target = 155 },   # boot_done -> merge-settled-restore
    { source = 5, target = 8 },     # plan-epoch -> propose-frontier
    { source = 9, target = 12 },    # propose-frontier -> audit-frontier-novelty
    { source = 13, target = 16 },   # audit-frontier-novelty -> expand-router-and-goldilocks
    { source = 17, target = 20 },   # expand-router-and-goldilocks -> check-post-triage-goldilocks
    { source = 21, target = 24 },   # check-post-triage-goldilocks -> post-triage-goldilocks-gate
    # Post-triage gate: run_search -> search-frontier; dead_frontier -> skip-search-dead-frontier
    { source = 25, target = 27 },   # run_search -> search-frontier
    { source = 26, target = 107 },  # dead_frontier -> skip-search-dead-frontier
    { source = 28, target = 31 },   # search-frontier -> search-repair-gate
    # Condition gate on search-frontier: fan out run_train -> Spark 2 train AND Sparks 1 & 3 meta+4 kernels!
    { source = 32, target = 34 },   # run_train -> lint-noble-sft (Spark 2 branch)
    { source = 32, target = 42 },   # run_train -> propose-meta-program (Sparks 1 & 3 branch)
    { source = 32, target = 46 },   # run_train -> evolve-kernel-skill-router-dot
    { source = 32, target = 50 },   # run_train -> evolve-kernel-paired-gate
    { source = 32, target = 54 },   # run_train -> evolve-kernel-q16-gemv-relu
    { source = 32, target = 58 },   # run_train -> evolve-kernel-evidence-tlv-crc
    { source = 33, target = 111 },  # stop_dev  -> skip-train-no-repair-gain
    # Spark 2 training branch
    { source = 35, target = 38 },   # lint-noble-sft -> train-epoch
    { source = 39, target = 72 },   # train-epoch -> join-train-and-meta (train_done)
    # Sparks 1 & 3 meta + 4 kernels branch (overlapped with Spark 2 training)
    { source = 43, target = 62 },
    { source = 47, target = 63 },
    { source = 51, target = 64 },
    { source = 55, target = 65 },
    { source = 59, target = 66 },
    { source = 67, target = 68 },   # join-meta-parallel -> commit-kernels-and-gate-meta
    { source = 69, target = 73 },   # commit-kernels-and-gate-meta -> join-train-and-meta (meta_done)
    # Post-join Shift-Left Margin Kill Gate
    { source = 74, target = 75 },   # join-train-and-meta -> check-train-margin-gate
    { source = 76, target = 79 },   # check-train-margin-gate -> post-train-margin-gate
    { source = 80, target = 82 },   # run_eval -> eval-epoch
    { source = 81, target = 100 },  # kill_eval -> skip-eval-shift-left-kill
    # Held-out B=1 eval + conditional T3 blind lockbox
    { source = 83, target = 86 },   # eval-epoch -> eval-lockbox-gate
    { source = 87, target = 89 },   # run_lockbox -> seal-and-eval-t3-lockbox
    { source = 88, target = 93 },   # skip_lockbox -> skip-lockbox-noop
    { source = 90, target = 97 },   # seal-and-eval-t3-lockbox -> join-lockbox (lockbox_branch)
    { source = 94, target = 98 },   # skip-lockbox-noop -> join-lockbox (skip_branch)
    { source = 99, target = 104 },  # join-lockbox -> join-eval-or-margin-kill (eval_done)
    { source = 101, target = 105 }, # skip-eval-shift-left-kill -> join-eval-or-margin-kill (kill_eval_done)
    { source = 106, target = 148 }, # join-eval-or-margin-kill -> join-train-or-stop (train_branch)
    # Decoupled early-stop convergence -> 5-way parallel meta + 4 Noble kernels -> gate -> finalize
    { source = 108, target = 115 }, # skip-search-dead-frontier -> join-early-stop (dead_frontier_branch)
    { source = 112, target = 116 }, # skip-train-no-repair-gain -> join-early-stop (stop_dev_branch)
    { source = 117, target = 118 }, # join-early-stop -> early-stop-propose-meta-program
    { source = 117, target = 122 }, # join-early-stop -> early-stop-evolve-kernel-skill-router-dot
    { source = 117, target = 126 }, # join-early-stop -> early-stop-evolve-kernel-paired-gate
    { source = 117, target = 130 }, # join-early-stop -> early-stop-evolve-kernel-q16-gemv-relu
    { source = 117, target = 134 }, # join-early-stop -> early-stop-evolve-kernel-evidence-tlv-crc
    { source = 119, target = 138 },
    { source = 123, target = 139 },
    { source = 127, target = 140 },
    { source = 131, target = 141 },
    { source = 135, target = 142 },
    { source = 143, target = 144 }, # early-stop-join-meta-parallel -> early-stop-commit-kernels-and-gate-meta
    { source = 145, target = 149 }, # early-stop-commit-kernels-and-gate-meta -> join-train-or-stop (early_stop_meta_branch)
    # Final convergence + unconditional custody restore
    { source = 150, target = 151 }, # join-train-or-stop -> finalize-epoch
    { source = 152, target = 156 }, # finalize-epoch -> merge-settled-restore (epoch_done)
    { source = 157, target = 158 }, # merge-settled-restore -> restore-3spark-vllm-dsv41
  ],
  configs = [
    # Node 0: Boot Sparks 1 & 3 (hot-LoRA Nemotron-3.5 vLLM) + Spark 2 (offline v5 7-capability trainer daemon) in parallel!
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
      ++ "&& grep -q '\"batched_logit_margin_probe\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"antipattern_early_prune_surgery\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_extrapolation_125\"' \"$DDIR/ready.json\" "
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
      ++ "&& grep -q '\"batched_logit_margin_probe\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"antipattern_early_prune_surgery\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_extrapolation_125\"' \"$DDIR/ready.json\" "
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
      ++ "&& grep -q '\"batched_logit_margin_probe\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"antipattern_early_prune_surgery\"' \"$DDIR/ready.json\" "
      ++ "&& grep -q '\"weight_surgery_extrapolation_125\"' \"$DDIR/ready.json\" "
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
    # Node 2 (B5 High-Yield Pure-Noble 12-Family Funnel): Dual-Spark frontier proposal (`RSI_MULTIDOMAIN:-0`, 48 attempts, 4096 max tokens)
    L.shell 2 2400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "export RSI_PROPOSE_MAX_TOKENS=\"${RSI_PROPOSE_MAX_TOKENS:-4096}\"; "
      ++ "MD_FLAG=\"\"; if [ \"${RSI_MULTIDOMAIN:-0}\" = \"1\" ]; then MD_FLAG=\"--multidomain\"; fi; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" propose-frontier --ws \"$W\" $MD_FLAG "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--attempts \"${RSI_FRONTIER_ATTEMPTS:-48}\" --min-verified 8 "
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
    # Node 5 (Shift-Left Post-Triage Dead-Frontier Check BEFORE search-frontier)
    L.shell 5 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "VERDICT=$(python3 -c 'import json,os,sys; p=sys.argv[1]; allow=os.environ.get(\"RSI_ALLOW_DEAD_FRONTIER_SEARCH\", \"0\") == \"1\"; min_h=int(os.environ.get(\"RSI_DEAD_FRONTIER_MIN_HITS\", \"1\") or \"1\"); min_c=int(os.environ.get(\"RSI_DEAD_FRONTIER_MIN_COMPILE_OK\", \"2\") or \"2\"); d=json.load(open(p)) if os.path.isfile(p) else {}; gp=d.get(\"goldilocks_prefilter\") if isinstance(d, dict) else None; "
      ++ "print(\"RUN_SEARCH\", end=\"\") if (allow or not isinstance(gp, dict) or not bool(gp.get(\"enabled\", False)) or int(gp.get(\"goldilocks_hits_count\") or 0) >= min_h or sum(int(r.get(\"compile_ok_count\") or 0) for r in (gp.get(\"probes\") or []) if isinstance(r, dict)) >= min_c) else print(\"STOP_DEV_DEAD_FRONTIER\", end=\"\")' \"$W/frontier_split_summary.json\" 2> \"$W/logs/05-triage-gate.err\"); "
      ++ "printf '%s\\n' \"$VERDICT\" > \"$W/logs/05-triage-gate.out\"; "
      ++ "printf '%s' \"$VERDICT\""
    ),
    # Node 6 (Shift-Left Post-Triage Goldilocks Condition Gate)
    L.condition 6 [
      { label = "run_search", predicate = "eq:RUN_SEARCH" },
      { label = "dead_frontier", predicate = "ne:RUN_SEARCH" },
    ],
    # Node 7: High-concurrency dual-Spark DEV search (symmetric best-so-far + tree-search M_t) + min-fix-row gate (default >= 2)
    L.shell 7 3600 (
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
      ++ "> \"$W/logs/07-search.out\" 2> \"$W/logs/07-search.err\"; "
      ++ "MIN_FIX=\"${RSI_MIN_FIX_ROWS_FOR_EVAL:-2}\"; "
      ++ "python3 -c 'import json,os,sys; d=json.load(open(sys.argv[1])); min_fix=int(sys.argv[2]); fixes=int(d.get(\"g_next_fix_rows\", (d.get(\"goldilocks\") or {}).get(\"missed_but_solvable\", 0))); sft_n=int(d.get(\"g_next_sft_rows\", 0)); allow=os.environ.get(\"RSI_ALLOW_ZERO_REPAIR_TRAIN\", \"0\") == \"1\"; print(\"RUN_TRAIN\" if ((fixes >= min_fix and sft_n >= 2) or allow) else \"STOP_DEV_NO_REPAIR_GAIN\", end=\"\")' \"$W/search_frontier_summary.json\" \"$MIN_FIX\""
    ),
    L.condition 8 [
      { label = "run_train", predicate = "eq:RUN_TRAIN" },
      { label = "stop_dev", predicate = "ne:RUN_TRAIN" },
    ],
    # Node 9 (Branch A — Spark 2): Lint Noble SFT
    L.shell 9 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/sft_lint\"; "
      ++ "if [ -s \"$W/sft_g_next_noble.jsonl\" ]; then "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" lint-noble-sft "
      ++ "--input \"$W/sft_g_next_noble.jsonl\" --corpus-id \"open-ended-meta-ep-$EP\" "
      ++ "--out \"$W/sft_lint\" "
      ++ "> \"$W/logs/09-sft-lint.out\" 2> \"$W/logs/09-sft-lint.err\"; "
      ++ "else mkdir -p \"$W/sft_lint\"; echo '{\"verdict\":\"PASS_NO_NOBLE_ROWS\"}' > \"$W/logs/09-sft-lint.out\"; fi; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 10 (Branch A — Spark 2 offline `--network none` trainer): B3/B4/B6 ORPO + 2-parent SVD blend + 12 steps + 3-pair B=1 probe + 5-way scale_1.25 extrapolation surgery
    L.shell 10 3600 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "export RSI_TRAINER_DAEMON_DIR=\"${RSI_TRAINER_DAEMON_DIR:-$RSI_REMOTE_HOME/nemotron-rsi-work/trainer_daemon}\"; "
      ++ "export RSI_SECOND_MIN_COS=\"${RSI_SECOND_MIN_COS:-0.15}\"; "
      ++ "export RSI_PROBE_MAX_PAIRS=\"${RSI_PROBE_MAX_PAIRS:-3}\"; "
      ++ "export RSI_PROBE_BATCH_SIZE=\"${RSI_PROBE_BATCH_SIZE:-1}\"; "
      ++ "export RSI_MIN_TRAIN_STEPS=\"${RSI_MIN_TRAIN_STEPS:-12}\"; "
      ++ "export RSI_SURGERY_INCLUDE_EXTRAPOLATION=\"${RSI_SURGERY_INCLUDE_EXTRAPOLATION:-1}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" train-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$RSI_REMOTE_HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--base-model-dir \"$RSI_BASE_MODEL_DIR\" "
      ++ "> \"$W/logs/10-train.out\" 2> \"$W/logs/10-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Nodes 11-17 (Branch B on run_train — Sparks 1 & 3 overlapped with Spark 2 training!)
    L.shell 11 2400 (cmd_propose_meta "11-propose-meta"),
    L.shell 12 1800 (cmd_evolve_kernel "skill_router_dot" true "12-kernel-router"),
    L.shell 13 1800 (cmd_evolve_kernel "paired_gate" false "13-kernel-gate"),
    L.shell 14 1800 (cmd_evolve_kernel "q16_gemv_relu" true "14-kernel-gemv"),
    L.shell 15 1800 (cmd_evolve_kernel "evidence_tlv_crc" false "15-kernel-tlv"),
    L.merge 16 "all" ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"],
    L.shell 17 4200 (cmd_eval_meta "17-eval-meta"),
    # Node 18: Strict barrier joining Spark 2 train-epoch AND Sparks 1 & 3 eval-and-gate-meta before shift-left margin check!
    L.merge 18 "all" ["train_done", "meta_done"],
    # Node 19: Shift-left post-train margin check (reads `pre_eval_gate_verdict`, defaults `PROCEED_EVAL`)
    L.shell 19 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "VERDICT=$(python3 -c 'import json,os,sys; p=sys.argv[1]; d=json.load(open(p)) if os.path.isfile(p) else {}; v=str(d.get(\"pre_eval_gate_verdict\") or \"PROCEED_EVAL\").strip(); print(\"PROCEED_EVAL\" if v == \"PROCEED_EVAL\" else \"STOP_DEV_POISONED_OR_WEAK\", end=\"\")' \"$W/train_epoch_receipt.json\" 2> \"$W/logs/19-margin-gate.err\"); "
      ++ "printf '%s\\n' \"$VERDICT\" > \"$W/logs/19-margin-gate.out\"; "
      ++ "printf '%s' \"$VERDICT\""
    ),
    # Node 20: Shift-Left Post-Train Margin Condition Gate
    L.condition 20 [
      { label = "run_eval", predicate = "eq:PROCEED_EVAL" },
      { label = "kill_eval", predicate = "ne:PROCEED_EVAL" },
    ],
    # Node 21: Dual-Spark DEV slot preflight (B3) + bit-exact B=1 held-out EVAL + rolling anchor verification
    L.shell 21 5400 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "export RSI_REMOTE_HOME=\"${RSI_REMOTE_HOME:-/workspace}\"; "
      ++ "export RSI_PARENT_ENDPOINT=\"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\"; "
      ++ "if [ -n \"${RSI_PEER_HOST:-}\" ]; then export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-http://127.0.0.1:18103/v1}\"; else export RSI_PEER_ENDPOINT=\"${RSI_PEER_ENDPOINT:-}\"; fi; "
      ++ "export RSI_BASE_MODEL_DIR=\"${RSI_BASE_MODEL_DIR:-$RSI_REMOTE_HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"$RSI_PARENT_ENDPOINT\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$RSI_REMOTE_HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/21-eval.out\" 2> \"$W/logs/21-eval.err\"; "
      ++ "python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(\"RUN_LOCKBOX\" if bool(d.get(\"ready_for_lockbox\", False)) else \"SKIP_LOCKBOX\", end=\"\")' \"$W/epoch_eval_receipt.json\""
    ),
    L.condition 22 [
      { label = "run_lockbox", predicate = "eq:RUN_LOCKBOX" },
      { label = "skip_lockbox", predicate = "ne:RUN_LOCKBOX" },
    ],
    L.shell 23 3600 (
      L.prologue
      ++ "DEC=$(cat); test \"$DEC\" = \"RUN_LOCKBOX\"; "
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "EP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"lockbox_epoch\"])' \"$W/epoch_plan.json\"); "
      ++ "rm -rf \"$W/t3_lockbox\"; mkdir -p \"$W/t3_lockbox\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" seal-noble-nssa-t3-epoch-lockbox "
      ++ "--lockbox-id \"open-ended-meta-ep-$EP\" --epoch \"$EP\" --cohorts \"${RSI_LOCKBOX_COHORTS:-4}\" "
      ++ "--population-dir \"$W/t3_lockbox/population\" --sealed-dir \"$W/t3_lockbox/sealed\" "
      ++ "> \"$W/logs/23-lockbox.out\" 2> \"$W/logs/23-lockbox.err\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" export-noble-nssa-t3-epoch-tasks "
      ++ "--population-dir \"$W/t3_lockbox/population\" --out \"$W/t3_lockbox/public\" "
      ++ ">> \"$W/logs/23-lockbox.out\" 2>> \"$W/logs/23-lockbox.err\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-t3-lockbox --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ ">> \"$W/logs/23-lockbox.out\" 2>> \"$W/logs/23-lockbox.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 24 30 (
      L.prologue
      ++ "printf '%s' \"${RSI_OPEN_ENDED_WS_DIR:-}\""
    ),
    L.merge 25 "first" ["lockbox_branch", "skip_branch"],
    # Node 26: Fast shift-left kill when post-train margin probe reports poisoned or weak candidate
    L.shell 26 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" --reason STOP_DEV_POISONED_OR_WEAK "
      ++ "> \"$W/logs/26-skip-margin-kill.out\" 2> \"$W/logs/26-skip-margin-kill.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge 27 "first" ["eval_done", "kill_eval_done"],
    # Node 28: Fast shift-left skip BEFORE search-frontier on dead frontiers (`STOP_DEV_DEAD_FRONTIER`)
    L.shell 28 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" --reason STOP_DEV_DEAD_FRONTIER "
      ++ "> \"$W/logs/28-skip-dead-frontier.out\" 2> \"$W/logs/28-skip-dead-frontier.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 29: Fast early-stop when DEV search yields fewer than RSI_MIN_FIX_ROWS_FOR_EVAL fixes
    L.shell 29 60 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" skip-train-no-repair-gain --ws \"$W\" "
      ++ "> \"$W/logs/29-skip-no-repair.out\" 2> \"$W/logs/29-skip-no-repair.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 30: Converge both early-stop paths before running decoupled Branch B (`M_t -> M_{t+1}` + 4 Noble kernels)
    L.merge 30 "first" ["dead_frontier_branch", "stop_dev_branch"],
    # Nodes 31-37 (Decoupled Branch B on early-stop epochs — Sparks 1 & 3 tree-search meta + 4 Noble kernels!)
    L.shell 31 2400 (cmd_propose_meta "31-early-stop-propose-meta"),
    L.shell 32 1800 (cmd_evolve_kernel "skill_router_dot" true "32-early-stop-kernel-router"),
    L.shell 33 1800 (cmd_evolve_kernel "paired_gate" false "33-early-stop-kernel-gate"),
    L.shell 34 1800 (cmd_evolve_kernel "q16_gemv_relu" true "34-early-stop-kernel-gemv"),
    L.shell 35 1800 (cmd_evolve_kernel "evidence_tlv_crc" false "35-early-stop-kernel-tlv"),
    L.merge 36 "all" ["meta_prog", "k_router", "k_gate", "k_gemv", "k_tlv"],
    L.shell 37 4200 (cmd_eval_meta "37-early-stop-eval-meta"),
    # Node 38: Converge full train/eval/margin-kill path and early-stop meta-eval path
    L.merge 38 "first" ["train_branch", "early_stop_meta_branch"],
    L.shell 39 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:?set RSI_OPEN_ENDED_WS_DIR}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:?set RSI_CHAMPION_STATE_PATH}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" finalize-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/39-finalize.out\" 2> \"$W/logs/39-finalize.err\"; "
      ++ "printf 'meta-epoch-v5-done'"
    ),
    L.merge 40 "settled" ["boot_done", "epoch_done"],
    # Node 41: Unconditional 3-Spark vllm_dsv41 custody restoration (unless RSI_KEEP_FLEET_WARM=1 AND epoch succeeded!)
    L.shell 41 300 (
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
