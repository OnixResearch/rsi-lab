# Wave K4-CompilerLib-RSI — Counterexample-Guided Verified Multi-Generation
# `noble-ssa/0` Rewrite-Library RSI DAG (Lattice Nickel)
#
# 5 atomic Lattice nodes:
#   [0: stage1a-cpu-probe]
#     -> [1: stage1b-gpu-smoke]
#     -> [2: run-multiseed-eval (S=6 seeds, 7 arms, 100% equal-budget counterexample loop)]
#     -> [3: lockbox-replicate (blind single-use Rust environment-lab lockbox)]
#     -> [4: seal-verdict]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "wave-k4-compilerlib-rsi",
    description = "Wave K4-CompilerLib-RSI: Counterexample-guided multi-generation verified noble-ssa/0 rewrite-library RSI via Nemotron-3.5-30B + compiled Rust compiler-lab Cranelift JIT -O3 + blind single-use environment-lab lockbox",
    created = "2026-12-05T17:50:00Z",
    modified = "2026-12-05T17:50:00Z",
  },
  nodes = [
    L.shell_node 0 "stage1a-cpu-probe" 0 0 0,
    L.shell_node 1 "stage1b-gpu-smoke" 4 1 0,
    L.shell_node 2 "run-multiseed-eval" 8 2 0,
    L.shell_node 3 "lockbox-replicate" 12 3 0,
    L.shell_node 4 "seal-verdict" 16 4 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
    { source = 13, target = 16 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/wave_k4_compilerlib_rsi}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/wave_k4_compilerlib_rsi.py\" stage1a "
      ++ "--ws-dir \"$W\" --dev-per-family \"${K4_DEV_PER_FAMILY:-2}\" "
      ++ "> \"$W/logs/00-stage1a.out\" 2> \"$W/logs/00-stage1a.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k4_compilerlib_rsi.py\" stage1b "
      ++ "--ws-dir \"$W\" --dev-per-family \"${K4_DEV_PER_FAMILY:-2}\" "
      ++ "> \"$W/logs/01-stage1b.out\" 2> \"$W/logs/01-stage1b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 3600 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k4_compilerlib_rsi.py\" run-multiseed "
      ++ "--ws-dir \"$W\" --seeds \"${K4_SEEDS:-6}\" "
      ++ "--dev-per-family \"${K4_DEV_PER_FAMILY:-2}\" "
      ++ "--samples-per-task \"${K4_SAMPLES:-1}\" "
      ++ "--max-repair-turns \"${K4_REPAIR_TURNS:-1}\" "
      ++ "> \"$W/logs/02-multiseed.out\" 2> \"$W/logs/02-multiseed.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "PENDING_FLAG=\"\"; "
      ++ "if [ \"${K4_LOCKBOX_ALLOW_PENDING:-0}\" = \"1\" ]; then PENDING_FLAG=\"--allow-pending\"; fi; "
      ++ "python3 \"$RSI/wave_k4_compilerlib_rsi.py\" lockbox-replicate "
      ++ "--ws-dir \"$W\" "
      ++ "--lockbox-id \"${K4_LOCKBOX_ID:-envlab-k4-compilerlib-v1}\" "
      ++ "--lockbox-kind \"${K4_LOCKBOX_KIND:-k4-compilerlib}\" "
      ++ "--envlab-bin \"${ENVLAB_BIN:-/workspace/.cargo-target/release/environment-lab}\" "
      ++ "$PENDING_FLAG "
      ++ "> \"$W/logs/03-lockbox.out\" 2> \"$W/logs/03-lockbox.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 4 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k4_compilerlib_rsi.py\" seal-verdict "
      ++ "--ws-dir \"$W\" --gpu-cap-s \"${K4_GPU_CAP_S:-1800}\" "
      ++ "> \"$W/logs/04-seal.out\" 2> \"$W/logs/04-seal.err\"; "
      ++ "printf 'k4-done'"
    ),
  ],
}
) | L.Workflow
