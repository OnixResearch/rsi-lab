# Open-Ended Cross-Run RSI Epoch DAG (`G_t -> G_{t+1}` via Lattice Nickel)
#
# Never resets to G_0: loads content-addressed `ChampionState_t`, proposes & compiler-verifies
# a novel Noble v3 frontier via `noble-rust-to-nssa`, enforces cross-epoch novelty & zero
# held-out overlap via upstream `data-lab audit-frontier-novelty`, expands the unsupervised
# SkillBank router (`K_t -> K_t + K_new`), runs live multi-turn search (`G_t` vs `frozen_G0`),
# lints verified SFT corpora via `data-lab lint-noble-sft`, consolidates `G_{t+1}` + controls
# on `nemotron-trainer-daemon`, seals & grades a fresh single-use blind external
# `environment-lab` `noble-nssa-t3-epoch` lockbox, and applies the Hard Ratchet + bounded
# `PolicyGenome` evolution!

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "open-ended-rsi-epoch",
    description = "Open-Ended Cross-Run RSI Epoch DAG (G_t -> G_{t+1}): persistent ChampionState, autonomous Noble v3 frontier discovery, data-lab novelty & SFT hygiene gates, growable SkillBank router, trainer-daemon consolidation, environment-lab Tier-3 epoch blind lockbox, and Hard Ratchet + PolicyGenome evolution.",
    created = "2026-12-23T20:20:00Z",
    modified = "2026-12-23T20:20:00Z",
  },
  nodes = [
    L.shell_node 0 "plan-epoch" 0 0 0,
    L.shell_node 1 "propose-frontier" 4 1 0,
    L.shell_node 2 "audit-frontier-novelty" 8 2 0,
    L.shell_node 3 "expand-router-and-split" 12 3 0,
    L.shell_node 4 "search-frontier" 16 4 0,
    L.shell_node 5 "lint-noble-sft" 20 5 0,
    L.shell_node 6 "train-epoch" 24 6 0,
    L.shell_node 7 "eval-epoch" 28 7 0,
    L.shell_node 8 "seal-t3-epoch-lockbox" 32 8 0,
    L.shell_node 9 "eval-t3-lockbox" 36 9 0,
    L.shell_node 10 "finalize-epoch" 40 10 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
    { source = 17, target = 20 },
    { source = 21, target = 24 },
    { source = 25, target = 28 },
    { source = 29, target = 32 },
    { source = 33, target = 36 },
    { source = 37, target = 40 },
  ],
  configs = [
    L.shell 0 120 (
      L.prologue
      ++ "W=\"${RSI_OPEN_ENDED_WS_DIR:-$PWD/data/evidence/open_ended_rsi/epoch_cur}\"; "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" plan-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/00-plan.out\" 2> \"$W/logs/00-plan.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" propose-frontier --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--attempts \"${RSI_FRONTIER_ATTEMPTS:-32}\" --min-verified 8 "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/01-propose.out\" 2> \"$W/logs/01-propose.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 120 (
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
      ++ "> \"$W/logs/02-novelty.out\" 2> \"$W/logs/02-novelty.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" expand-router-and-split --ws \"$W\" "
      ++ "> \"$W/logs/03-expand.out\" 2> \"$W/logs/03-expand.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" search-frontier --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/04-search.out\" 2> \"$W/logs/04-search.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 5 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "rm -rf \"$W/sft_lint\"; "
      ++ "\"${DATA_LAB_BIN:-$HOME/.local/bin/data-lab}\" lint-noble-sft "
      ++ "--input \"$W/sft_g_next.jsonl\" --corpus-id \"open-ended-ep-${RSI_LOCKBOX_EPOCH:-0}\" "
      ++ "--out \"$W/sft_lint\" "
      ++ "> \"$W/logs/05-sft-lint.out\" 2> \"$W/logs/05-sft-lint.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 6 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" train-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--base-model-dir \"${RSI_BASE_MODEL_DIR:-$HOME/models/nemotron-3.5-lightning-30b-a3b-bf16}\" "
      ++ "> \"$W/logs/06-train.out\" 2> \"$W/logs/06-train.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 7 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--remote-adapters-base \"${RSI_REMOTE_ADAPTERS_BASE:-$HOME/nemotron-rsi-work/open_ended_adapters}\" "
      ++ "--noble-bin \"${RSI_NOBLE_NSSA_BIN:-$HOME/.local/bin/noble-rust-to-nssa}\" "
      ++ "> \"$W/logs/07-eval.out\" 2> \"$W/logs/07-eval.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 8 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "EP=\"${RSI_LOCKBOX_EPOCH:-0}\"; "
      ++ "rm -rf \"$W/t3_lockbox\"; mkdir -p \"$W/t3_lockbox\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" seal-noble-nssa-t3-epoch-lockbox "
      ++ "--lockbox-id \"open-ended-ep-$EP\" --epoch \"$EP\" --cohorts \"${RSI_LOCKBOX_COHORTS:-4}\" "
      ++ "--population-dir \"$W/t3_lockbox/pop\" --sealed-dir \"$W/t3_lockbox/sealed\" "
      ++ "> \"$W/logs/08-seal-lb.out\" 2> \"$W/logs/08-seal-lb.err\"; "
      ++ "\"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" export-noble-nssa-t3-epoch-tasks "
      ++ "--population-dir \"$W/t3_lockbox/pop\" --out \"$W/t3_lockbox/public\" "
      ++ ">> \"$W/logs/08-seal-lb.out\" 2>> \"$W/logs/08-seal-lb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 9 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" eval-t3-lockbox --ws \"$W\" "
      ++ "--endpoint \"${RSI_PARENT_ENDPOINT:-http://127.0.0.1:18101/v1}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-$HOME/.local/bin/environment-lab}\" "
      ++ "> \"$W/logs/09-eval-lb.out\" 2> \"$W/logs/09-eval-lb.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 10 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ST=\"${RSI_CHAMPION_STATE_PATH:-$PWD/data/evidence/open_ended_rsi/champion_state.json}\"; "
      ++ "python3 \"$RSI/open_ended_rsi_stage.py\" finalize-epoch --state-path \"$ST\" --ws \"$W\" "
      ++ "> \"$W/logs/10-finalize.out\" 2> \"$W/logs/10-finalize.err\"; "
      ++ "printf 'epoch-done'"
    ),
  ],
}
) | L.Workflow
