# Real Code-Level Open-Ended Meta-RSI Epoch DAG (`(G_t, M_t) -> (G_{t+1}, M_{t+1})` via Lattice Nickel)
#
# True 2-level co-evolving self-improvement:
#   1. Meta-Evolution (`M_t -> M_{t+1}`): `G_t` inspects DEV-only diagnostics, mutates its own
#      AST-sandboxed executable `MetaImproverProgram` AND proposes optimized Noble loop kernels,
#      causally proves `M_{t+1}` beats `M_t` on matched-compute DEV-Meta tasks + `rsi-noble-ca evolve-kernel`
#      (16/16 CPU parity + strict Pareto), and hot-swaps winning artifacts into Noble Mantle CA Store + Bao.
#   2. Object-Level Open-Ended Weight RSI (`G_t -> G_{t+1}` executed BY `M_{t+1}`): autonomous Noble v3
#      frontier proposal -> `data-lab audit-frontier-novelty` -> growable SkillBank expansion ->
#      meta-guided multi-turn search & SFT curation -> `data-lab lint-noble-sft` -> warm-started
#      consolidation -> certified CA-stored `rsi_paired_gate` eval -> conditional blind external
#      `environment-lab noble-nssa-t3-epoch` lockbox -> Hard Ratchet + Noble Mantle CA Store bridge snapshot!

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "open-ended-meta-rsi-epoch",
    description = "Real Code-Level Open-Ended Meta-RSI Epoch DAG ((G_t, M_t) -> (G_{t+1}, M_{t+1})): AST-sandboxed MetaImproverProgram evolution + Noble loop kernel Pareto evolution + Noble Mantle CA Store + data-lab novelty/lint + environment-lab Tier-3 epoch blind lockbox.",
    created = "2026-12-25T00:46:00Z",
    modified = "2026-12-29T06:56:00Z",
  },
  nodes = [
    L.shell_node 0 "plan-epoch" 0 0 0,
    L.shell_node 1 "propose-meta-mutation" 4 1 0,
    L.shell_node 2 "eval-and-gate-meta" 8 2 0,
    L.shell_node 3 "propose-frontier" 12 3 0,
    L.shell_node 4 "audit-frontier-novelty" 16 4 0,
    L.shell_node 5 "expand-router-and-split" 20 5 0,
    L.shell_node 6 "search-frontier" 24 6 0,
    L.shell_node 7 "lint-noble-sft" 28 7 0,
    L.shell_node 8 "train-epoch" 32 8 0,
    L.shell_node 9 "eval-epoch" 36 9 0,
    L.condition_node 10 "eval-lockbox-gate" 40 ["run_lockbox", "skip_lockbox"] 10 0,
    L.shell_node 11 "seal-t3-epoch-lockbox" 43 11 0,
    L.shell_node 12 "eval-t3-lockbox" 47 12 0,
    L.shell_node 13 "skip-lockbox-noop" 51 11 1,
    L.merge_node 14 "join-lockbox" 55 ["lockbox_branch", "skip_branch"] 13 0,
    L.shell_node 15 "finalize-epoch" 58 14 0,
    L.merge_node 16 "merge-settled-cleanup" 62 ["plan_done", "epoch_done"] 15 0,
    L.shell_node 17 "cleanup-epoch-custody" 65 16 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 62 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 20 },
    { source = 21, target = 24 },
    { source = 25, target = 28 },
    { source = 29, target = 32 },
    { source = 33, target = 36 },
    { source = 37, target = 40 },
    { source = 41, target = 43 },
    { source = 44, target = 47 },
    { source = 42, target = 51 },
    { source = 48, target = 55 },
    { source = 52, target = 56 },
    { source = 57, target = 58 },
    { source = 59, target = 63 },
    { source = 64, target = 65 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:-$PWD/data/evidence/open_ended_rsi/meta_epoch_cur}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" plan-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/00-plan.out\" 2> \"$W/logs/00-plan.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" propose-meta-mutation --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--attempts \"${RSI_META_ATTEMPTS:-6}\" --meta-candidates \"${RSI_META_CANDIDATES:-3}\" "
      ++ "--meta-screen-tasks \"${RSI_META_SCREEN_TASKS:-6}\" "
      ++ "--kernel-repair-turns \"${RSI_META_KERNEL_REPAIR_TURNS:-8}\" "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-3}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "--target-kernel \"${RSI_META_TARGET_KERNEL:-skill_router_dot}\" "
      ++ "> \"$W/logs/01-propose-meta.out\" 2> \"$W/logs/01-propose-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 3000 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_meta_stage.py\" eval-and-gate-meta --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "--meta-val-tasks \"${RSI_META_VAL_TASKS:-20}\" --min-net-gain \"${RSI_META_MIN_NET_GAIN:-2}\" "
      ++ "--budget-calls \"${RSI_META_BUDGET_CALLS:-3}\" "
      ++ "--turn1-temp \"${RSI_META_TURN1_TEMP:-0.0}\" --turn2-temp \"${RSI_META_TURN2_TEMP:-0.35}\" "
      ++ "> \"$W/logs/02-eval-meta.out\" 2> \"$W/logs/02-eval-meta.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "MD_FLAG=\"\"; if [ \"${RSI_MULTIDOMAIN:-1}\" = \"1\" ]; then MD_FLAG=\"--multidomain\"; fi; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" propose-frontier --ws \"$W\" $MD_FLAG "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--attempts \"${RSI_FRONTIER_ATTEMPTS:-54}\" --min-verified 8 "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/03-propose.out\" 2> \"$W/logs/03-propose.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/novelty_audit\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" audit-frontier-novelty "
      ++ "--candidate \"$W/proposed_frontier.jsonl\" "
      ++ "--prior-frontier \"$W/prior_exposed_specs.jsonl\" "
      ++ "--heldout \"$W/heldout_anchor_specs.jsonl\" "
      ++ "--max-prior-cosine-bps 8500 --max-heldout-cosine-bps 8000 "
      ++ "--max-within-cosine-bps 8500 --min-accepted 8 "
      ++ "--out \"$W/novelty_audit\" "
      ++ "> \"$W/logs/04-novelty.out\" 2> \"$W/logs/04-novelty.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" expand-router-and-split --ws \"$W\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/05-expand.out\" 2> \"$W/logs/05-expand.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" search-frontier --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/06-search.out\" 2> \"$W/logs/06-search.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/sft_lint\"; "
      ++ "if [ -s \"$W/sft_g_next_noble.jsonl\" ]; then "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" lint-noble-sft "
      ++ "--input \"$W/sft_g_next_noble.jsonl\" --corpus-id \"open-ended-meta-ep-${RSI_LOCKBOX_EPOCH:-0}\" "
      ++ "--out \"$W/sft_lint\" "
      ++ "> \"$W/logs/07-sft-lint.out\" 2> \"$W/logs/07-sft-lint.err\"; "
      ++ "else mkdir -p \"$W/sft_lint\"; echo '{\"verdict\":\"PASS_NO_NOBLE_ROWS\"}' > \"$W/logs/07-sft-lint.out\"; fi; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" train-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--base-model-dir \"${RSI_BASE_MODEL_DIR:-$HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "> \"$W/logs/08-train.out\" 2> \"$W/logs/08-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 4200 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/09-eval.out\" 2> \"$W/logs/09-eval.err\"; "
      ++ "python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); c=d.get(\"contrasts\",{}); ok=bool(d.get(\"new_adapters\")) and c.get(\"vs_parent\",{}).get(\"wins\",0)>c.get(\"vs_parent\",{}).get(\"losses\",0) and c.get(\"vs_frozen\",{}).get(\"wins\",0)>c.get(\"vs_frozen\",{}).get(\"losses\",0); print(\"RUN_LOCKBOX\" if ok else \"SKIP_LOCKBOX\", end=\"\")' \"$W/epoch_eval_receipt.json\""
    ),
    L.condition 10 (L.eq_else_branches "RUN_LOCKBOX" "run_lockbox" "skip_lockbox"),
    L.shell_with_env 11 120 [L.env_var "RSI_EPOCH_WS" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "DEC=$(cat); test \"$DEC\" = \"RUN_LOCKBOX\"; "
      ++ "W=\"${RSI_EPOCH_WS:?missing RSI_EPOCH_WS}\"; "
      ++ "EP=\"${RSI_LOCKBOX_EPOCH:-0}\"; "
      ++ "rm -rf \"$W/t3_lockbox\"; mkdir -p \"$W/t3_lockbox\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" seal-noble-nssa-t3-epoch-lockbox "
      ++ "--lockbox-id \"open-ended-meta-ep-$EP\" --epoch \"$EP\" --cohorts \"${RSI_LOCKBOX_COHORTS:-4}\" "
      ++ "--population-dir \"$W/t3_lockbox/population\" --sealed-dir \"$W/t3_lockbox/sealed\" "
      ++ "> \"$W/logs/11-seal-lb.out\" 2> \"$W/logs/11-seal-lb.err\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" export-noble-nssa-t3-epoch-tasks "
      ++ "--population-dir \"$W/t3_lockbox/population\" --out \"$W/t3_lockbox/public\" "
      ++ ">> \"$W/logs/11-seal-lb.out\" 2>> \"$W/logs/11-seal-lb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 12 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-t3-lockbox --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "> \"$W/logs/12-eval-lb.out\" 2> \"$W/logs/12-eval-lb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell_with_env 13 30 [L.env_var "RSI_EPOCH_WS" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_EPOCH_WS:?missing RSI_EPOCH_WS}\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.merge_first 14 ["lockbox_branch", "skip_branch"],
    L.shell_with_env 15 120 [L.env_var "RSI_EPOCH_WS" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_EPOCH_WS:?missing RSI_EPOCH_WS}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" finalize-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/15-finalize.out\" 2> \"$W/logs/15-finalize.err\"; "
      ++ "printf 'meta-epoch-done'"
    ),
    L.merge_settled 16 ["plan_done", "epoch_done"],
    L.shell_with_env 17 60 [L.env_var "RSI_EPOCH_WS" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${RSI_EPOCH_WS:-}\"; if [ -z \"$W\" ]; then W=\"${RSI_OPEN_ENDED_WS_DIR:-}\"; fi; "
      ++ "if [ -n \"$W\" ] && [ -d \"$W\" ]; then "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "rm -f \"$W\"/*.tmp \"$W\"/*.lock 2>/dev/null || true; "
      ++ "FIN=\"false\"; if [ -f \"$W/epoch_final_verdict.json\" ]; then FIN=\"true\"; fi; "
      ++ "printf '{\"schema\":\"open-ended-meta-rsi-epoch.custody.v1\",\"settled\":true,\"finalized\":%s}\\n' \"$FIN\" > \"$W/logs/17-settled.json\"; "
      ++ "fi; "
      ++ "printf 'meta-epoch-custody-settled'"
    ),
  ],
}
) | L.Workflow
